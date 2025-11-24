# app/diffusion_model.py
import torch
import torch.nn as nn


class SimpleUNet(nn.Module):
    """
    Very small UNet-like network for CIFAR-10 diffusion.
    Input: x_t with noise, shape (B, 3, 32, 32), and time t embedding.
    """

    def __init__(self, time_emb_dim: int = 128):
        super().__init__()

        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, 3, padding=1)
        self.deconv1 = nn.ConvTranspose2d(128, 64, 3, padding=1)
        self.deconv2 = nn.ConvTranspose2d(64, 3, 3, padding=1)

        self.act = nn.SiLU()
        self.norm64 = nn.GroupNorm(8, 64)
        self.norm128 = nn.GroupNorm(8, 128)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) -> (B,1) -> time embedding
        t = t.view(-1, 1)
        t_emb = self.time_mlp(t)  # (B, time_emb_dim)

        # broadcast time embedding to spatial
        t_map = t_emb[:, :, None, None]

        h1 = self.act(self.norm64(self.conv1(x)))
        h2 = self.act(self.norm128(self.conv2(h1)))
        h3 = self.act(self.norm128(self.conv3(h2 + t_map)))

        u1 = self.act(self.norm64(self.deconv1(h3)))
        u2 = self.deconv2(u1 + h1)
        return u2  # predicted noise

