# app/inference_energy.py
from io import BytesIO
from pathlib import Path
import torch
from torchvision.utils import make_grid, save_image

from .energy_model import EnergyModel


class EnergySampler:
    """
    Wrapper around the energy model to sample images.
    If weights are missing, it falls back to a randomly initialized model.
    """

    def __init__(self, ckpt_path: str = "models/energy_cifar10.pt"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = EnergyModel().to(self.device)
        self.model.eval()
        path = Path(ckpt_path)

        if path.exists():
            print(f"Loading energy model from {ckpt_path}")
            state = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state)
        else:
            print(
                f"[Warning] Energy model checkpoint {ckpt_path} not found. "
                f"Using random initialized model."
            )

    def sample_bytes(
        self,
        n: int = 16,
        steps: int = 30,
        step_size: float = 0.1,
        noise_scale: float = 0.01,
        nrow: int = 4,
    ) -> bytes:

        # ENABLE GRAD inside this block
        with torch.enable_grad():

            # start from Gaussian noise
            x = torch.randn(n, 3, 32, 32, device=self.device).clamp(-1.0, 1.0)
            x.requires_grad_(True)

            for _ in range(steps):
                energy = self.model(x).sum()
                energy.backward()

                with torch.no_grad():
                    x -= step_size * x.grad
                    x += noise_scale * torch.randn_like(x)
                    x.clamp_(-1.0, 1.0)

                x.grad.zero_()

        x = x.detach().cpu()
        grid = make_grid(x, nrow=nrow, normalize=True, value_range=(-1, 1))
        buf = BytesIO()
        save_image(grid, buf, format="PNG")
        return buf.getvalue()
