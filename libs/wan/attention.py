# Adapted from Wan2.2 (https://github.com/Wan-Video/Wan2.2), Apache-2.0.
import torch

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = torch.cuda.is_available() and any(
        name in torch.cuda.get_device_name(0).lower() for name in ("h100", "hopper"))
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

# FlashAttention-2 is much slower than PyTorch SDPA on Blackwell (sm_120+), so fall back to SDPA there.
PREFER_SDPA = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 12


def attention(q, k, v):
    """Dense attention. q: [B, Lq, N, D], k / v: [B, Lk, N, D] -> [B, Lq, N, D]."""
    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype
    if FLASH_ATTN_3_AVAILABLE or (FLASH_ATTN_2_AVAILABLE and not PREFER_SDPA):
        cu_seqlens_q = torch.arange(0, (b + 1) * lq, lq, dtype=torch.int32, device=q.device)
        cu_seqlens_k = torch.arange(0, (b + 1) * lk, lk, dtype=torch.int32, device=k.device)
        q, k, v = (x.flatten(0, 1).to(torch.bfloat16) for x in (q, k, v))
        if FLASH_ATTN_3_AVAILABLE:
            x = flash_attn_interface.flash_attn_varlen_func(
                q=q, k=k, v=v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=lq, max_seqlen_k=lk)[0]
        else:
            x = flash_attn.flash_attn_varlen_func(
                q=q, k=k, v=v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=lq, max_seqlen_k=lk)
        return x.unflatten(0, (b, lq)).type(out_dtype)
    q, k, v = (x.transpose(1, 2).to(torch.bfloat16) for x in (q, k, v))
    x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return x.transpose(1, 2).contiguous().type(out_dtype)
