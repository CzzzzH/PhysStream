# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio), Apache-2.0.
import torch


class FlowMatchScheduler:
    """Training-time flow-matching schedule of Wan.

    1000 shifted timesteps; every latent frame gets its own timestep, and the loss is weighted with a Gaussian
    in the timestep ("bsmntw" weighting of DiffSynth-Studio).
    """

    def __init__(self, shift=5.0, num_train_timesteps=1000, device="cpu"):
        self.num_train_timesteps = num_train_timesteps
        sigmas = torch.linspace(1.0, 0.0, num_train_timesteps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        y = torch.exp(-2 * ((timesteps - num_train_timesteps / 2) / num_train_timesteps) ** 2)
        y_shifted = y - y.min()
        weights = y_shifted * (num_train_timesteps / y_shifted.sum())
        self.sigmas, self.timesteps, self.weights = sigmas.to(device), timesteps.to(device), weights.to(device)

    def add_noise(self, original_samples, noise, timestep):
        """original_samples / noise: [N, C, H, W], timestep: [N]."""
        timestep_id = torch.argmin((self.timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma = self.sigmas[timestep_id].reshape(-1, 1, 1, 1)
        return ((1 - sigma) * original_samples + sigma * noise).type_as(noise)

    def training_weight(self, timestep):
        """timestep: [B, F] -> loss weights [B * F]."""
        timestep_id = torch.argmin((self.timesteps.unsqueeze(1) - timestep.flatten().unsqueeze(0)).abs(), dim=0)
        return self.weights[timestep_id]
