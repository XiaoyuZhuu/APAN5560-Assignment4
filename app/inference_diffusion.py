# app/inference_diffusion.py
from io import BytesIO
from pathlib import Path
import torch
from torchvision.utils import make_grid, save_image

from .diffusion_model import SimpleUNet


class DiffusionSampler:
    """
    DDPM-style sampler for CIFAR-10.
    If checkpoint is missing, uses random initialized network.
    """

    def __init__(self, ckpt_path: str = "models/diffusion_cifar10.pt"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SimpleUNet().to(self.device)
        self.model.eval()

        path = Path(ckpt_path)
        if path.exists():
            print(f"Loading diffusion model from {ckpt_path}")
            ckpt = torch.load(path, map_location=self.device)
            self.model.load_state_dict(ckpt["model"])
            self.T = ckpt["T"]
            self.betas = ckpt["betas"].to(self.device)
        else:
            print(f"[Warning] Diffusion checkpoint {ckpt_path} not found. "
                  f"Using random initialized model.")
            self.T = 1000
            self.betas = torch.linspace(1e-4, 0.02, self.T).to(self.device)

        self.alphas = 1.0 - self.betas
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)

    @torch.no_grad()
    def sample_bytes(self, n: int = 16, nrow: int = 4) -> bytes:
        x = torch.randn(n, 3, 32, 32, device=self.device)
        T = self.T

        for t in reversed(range(T)):
            t_tensor = torch.full((n,), t, device=self.device, dtype=torch.long)
            a_t = self.alphas[t]
            a_bar_t = self.alphas_bar[t]

            pred_noise = self.model(x, t_tensor.float() / T)

            x = (1.0 / torch.sqrt(a_t)) * (
                x - (1 - a_t) / torch.sqrt(1.0 - a_bar_t) * pred_noise
            )

            if t > 0:
                z = torch.randn_like(x)
                beta_t = self.betas[t]
                x = x + torch.sqrt(beta_t) * z

        x = x.clamp(-1.0, 1.0).cpu()
        grid = make_grid(x, nrow=nrow, normalize=True, value_range=(-1, 1))
        buf = BytesIO()
        save_image(grid, buf, format="PNG")
        return buf.getvalue()
