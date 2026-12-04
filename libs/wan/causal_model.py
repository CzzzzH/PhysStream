# Adapted from Wan2.2 (https://github.com/Wan-Video/Wan2.2) and Causal-Forcing
# (https://github.com/thu-ml/Causal-Forcing), Apache-2.0.
import math

import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from .attention import attention

flex_attention = torch.compile(flex_attention, dynamic=False, mode="default")


def sinusoidal_embedding_1d(dim, position):
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def rope_params(max_seq_len, dim, theta=10000):
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    return torch.polar(torch.ones_like(freqs), freqs)


def rope_apply(x, grid_sizes, freqs, start_frame=0):
    """3D RoPE on x: [B, L, N, D]. ``start_frame`` offsets the temporal positions (KV-cache inference)."""
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(seq_len, 1, -1)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        output.append(torch.cat([x_i, x[i, seq_len:]]))
    return torch.stack(output).type_as(x)


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_float = x.float()
        return (x_float * torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        return super().forward(x).type_as(x)


class CausalWanSelfAttention(nn.Module):

    def __init__(self, dim, num_heads, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps)
        self.norm_k = WanRMSNorm(dim, eps=eps)

    def forward(self, x, grid_sizes, freqs, block_mask, kv_cache=None, current_start=0):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)

        if kv_cache is None:
            # Teacher forcing: x = [clean tokens | noisy tokens]; both halves share the same RoPE positions
            # and the block mask lets noisy frame t see clean frames < t plus itself.
            roped_q = torch.cat([rope_apply(u, grid_sizes, freqs).type_as(v) for u in q.chunk(2, dim=1)], dim=1)
            roped_k = torch.cat([rope_apply(u, grid_sizes, freqs).type_as(v) for u in k.chunk(2, dim=1)], dim=1)
            padded_length = math.ceil(s / 128) * 128 - s

            def pad(u):
                return torch.cat([u, u.new_zeros(b, padded_length, n, d)], dim=1).transpose(2, 1)

            x = flex_attention(query=pad(roped_q), key=pad(roped_k), value=pad(v),
                               block_mask=block_mask)[:, :, :-padded_length].transpose(2, 1)
        else:
            # Autoregressive inference: write this frame's keys / values into the cache, attend to all cached frames.
            frame_seqlen = math.prod(grid_sizes[0][1:]).item()
            roped_q = rope_apply(q, grid_sizes, freqs, start_frame=current_start // frame_seqlen).type_as(v)
            roped_k = rope_apply(k, grid_sizes, freqs, start_frame=current_start // frame_seqlen).type_as(v)
            current_end = current_start + s
            kv_cache["k"][:, current_start:current_end] = roped_k
            kv_cache["v"][:, current_start:current_end] = v
            x = attention(roped_q, kv_cache["k"][:, :current_end], kv_cache["v"][:, :current_end])

        return self.o(x.flatten(2))


class WanCrossAttention(nn.Module):

    def __init__(self, dim, num_heads, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps)
        self.norm_k = WanRMSNorm(dim, eps=eps)

    def forward(self, x, context):
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        return self.o(attention(q, k, v).flatten(2))


class CausalWanAttentionBlock(nn.Module):

    def __init__(self, dim, ffn_dim, num_heads, eps=1e-6):
        super().__init__()
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(dim, num_heads, eps)
        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True)
        self.cross_attn = WanCrossAttention(dim, num_heads, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(self, x, e, grid_sizes, freqs, context, block_mask, kv_cache=None, current_start=0):
        """x: [B, L, C] tokens, e: [B, F, 6, C] per-frame modulation."""
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)

        def per_frame(u):
            return u.unflatten(dim=1, sizes=(num_frames, frame_seqlen))

        y = self.self_attn((per_frame(self.norm1(x)) * (1 + e[1]) + e[0]).flatten(1, 2),
                           grid_sizes, freqs, block_mask, kv_cache, current_start)
        x = x + (per_frame(y) * e[2]).flatten(1, 2)
        x = x + self.cross_attn(self.norm3(x), context)
        y = self.ffn((per_frame(self.norm2(x)) * (1 + e[4]) + e[3]).flatten(1, 2))
        return x + (per_frame(y) * e[5]).flatten(1, 2)


class CausalHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        """x: [B, L, C], e: [B, F, 1, C]."""
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        return self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0])


class CausalWanModel(nn.Module):
    """Frame-wise causal Wan2.2-TI2V-5B DiT with the PhysStream condition branches.

    ``patch_embedding`` embeds the 48 noisy-latent channels. ``patch_embedding_cond`` (velocity increment),
    ``patch_embedding_cond2`` (positional map) and ``patch_embedding_cond3`` (tracking map) each embed
    48 latent + 1 indicator channels of ``y``; all four embeddings are summed.
    """

    def __init__(self, dim=3072, ffn_dim=14336, num_heads=24, num_layers=30, latent_dim=48, cond_dims=(49, 49, 49),
                 text_dim=4096, freq_dim=256, eps=1e-6, patch_size=(1, 2, 2)):
        super().__init__()
        self.dim = dim
        self.freq_dim = freq_dim
        self.out_dim = latent_dim
        self.patch_size = patch_size
        self.cond_dim, self.cond2_dim, self.cond3_dim = cond_dims

        self.patch_embedding = nn.Conv3d(latent_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.patch_embedding_cond = nn.Conv3d(self.cond_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.patch_embedding_cond2 = nn.Conv3d(self.cond2_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.patch_embedding_cond3 = nn.Conv3d(self.cond3_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([CausalWanAttentionBlock(dim, ffn_dim, num_heads, eps) for _ in range(num_layers)])
        self.head = CausalHead(dim, latent_dim, patch_size, eps)

        # Not a buffer, so that .to(dtype) does not cast the complex RoPE table.
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ], dim=1)
        self.gradient_checkpointing = False
        self.block_mask = None

    @staticmethod
    def _prepare_teacher_forcing_mask(device, num_frames, frame_seqlen):
        """Mask over [clean frames | noisy frames]: clean frame t sees clean frames <= t,
        noisy frame t sees clean frames < t and itself."""
        total_length = num_frames * frame_seqlen * 2
        padded_length = math.ceil(total_length / 128) * 128 - total_length
        clean_ends = num_frames * frame_seqlen
        context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        for start in range(0, clean_ends, frame_seqlen):
            context_ends[start:start + frame_seqlen] = start + frame_seqlen
        for index, start in enumerate(range(clean_ends, total_length, frame_seqlen)):
            noise_noise_starts[start:start + frame_seqlen] = start
            noise_noise_ends[start:start + frame_seqlen] = start + frame_seqlen
            noise_context_ends[start:start + frame_seqlen] = index * frame_seqlen

        def attention_mask(b, h, q_idx, kv_idx):
            clean_mask = (q_idx < clean_ends) & (kv_idx < context_ends[q_idx])
            noise_mask = (q_idx >= clean_ends) & (
                ((kv_idx < noise_noise_ends[q_idx]) & (kv_idx >= noise_noise_starts[q_idx])) |
                (kv_idx < noise_context_ends[q_idx]))
            return (q_idx == kv_idx) | clean_mask | noise_mask

        return create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                 KV_LEN=total_length + padded_length, _compile=False, device=device)

    def _tokenize(self, x, y):
        """x: [B, 48, F, H, W] latents, y: [B, 147, F, H, W] conditions -> tokens [B, L, C] and grid sizes [B, 3]."""
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        start2, start3 = self.cond_dim, self.cond_dim + self.cond2_dim
        x = [u + self.patch_embedding_cond(v[:start2].unsqueeze(0)) for u, v in zip(x, y)]
        x = [u + self.patch_embedding_cond2(v[start2:start3].unsqueeze(0)) for u, v in zip(x, y)]
        x = [u + self.patch_embedding_cond3(v[start3:start3 + self.cond3_dim].unsqueeze(0)) for u, v in zip(x, y)]
        grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        return torch.cat([u.flatten(2).transpose(1, 2) for u in x]), grid_sizes

    def _time_modulation(self, t, dtype):
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t.flatten()).to(dtype))
        return e, self.time_projection(e).unflatten(1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)

    def forward(self, x, t, context, y, clean_x=None, kv_cache=None, current_start=0):
        """
        x: noisy latents [B, 48, F, H, W]; t: per-frame timesteps [B, F]; context: text embeddings [B, 512, 4096];
        y: conditions [B, 147, F, H, W].
        Training (teacher forcing): pass the clean latents ``clean_x``; all frames are denoised in one pass.
        Inference: pass a per-block ``kv_cache`` and the token offset ``current_start`` of the current frame.
        """
        if self.freqs.device != x.device:
            self.freqs = self.freqs.to(x.device)
        x, grid_sizes = self._tokenize(x, y)
        e, e0 = self._time_modulation(t, x.dtype)
        context = self.text_embedding(context)

        if clean_x is not None:
            if self.block_mask is None:
                num_frames = grid_sizes[0][0].item()
                self.block_mask = self._prepare_teacher_forcing_mask(x.device, num_frames, x.shape[1] // num_frames)
            clean_x, _ = self._tokenize(clean_x, y)
            x = torch.cat([clean_x, x], dim=1)
            e0 = torch.cat([self._time_modulation(torch.zeros_like(t), x.dtype)[1], e0], dim=1)

        for block_index, block in enumerate(self.blocks):
            kwargs = dict(e=e0, grid_sizes=grid_sizes, freqs=self.freqs, context=context, block_mask=self.block_mask,
                          kv_cache=None if kv_cache is None else kv_cache[block_index], current_start=current_start)
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(block, x, **kwargs, use_reentrant=False)
            else:
                x = block(x, **kwargs)

        if clean_x is not None:
            x = x[:, x.shape[1] // 2:]
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))
        return torch.stack(self.unpatchify(x, grid_sizes))

    def unpatchify(self, x, grid_sizes):
        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            out.append(u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)]))
        return out
