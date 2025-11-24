# app/train_energy.py
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

from .energy_model import EnergyModel


def get_cifar10_loader(batch_size=128, num_workers=2):
    transform = transforms.Compose([
        transforms.Resize(32),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5)),  # to [-1, 1]
    ])
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    train_dataset = datasets.CIFAR10(root=str(data_dir),
                                     train=True,
                                     download=True,
                                     transform=transform)
    loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )
    return loader


def langevin_sampling(model: EnergyModel,
                      x_init: torch.Tensor,
                      steps: int = 30,
                      step_size: float = 0.1,
                      noise_scale: float = 0.01) -> torch.Tensor:
    """
    Perform gradient-based Langevin sampling on input images.
    x_init requires grad and will be updated to lower energy.
    """
    x = x_init.clone().detach()
    x.requires_grad_(True)

    for _ in range(steps):
        energy = model(x).sum()
        energy.backward()
        with torch.no_grad():
            # gradient descent on x to lower energy
            x -= step_size * x.grad
            # add small noise
            x += noise_scale * torch.randn_like(x)
            # clamp back to [-1, 1]
            x.clamp_(-1.0, 1.0)
        x.grad.zero_()

    return x.detach()


def train_energy(
    epochs: int = 5,
    batch_size: int = 128,
    langevin_steps: int = 30,
    device: str | None = None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    loader = get_cifar10_loader(batch_size=batch_size)
    model = EnergyModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    for epoch in range(1, epochs + 1):
        for i, (x_data, _) in enumerate(loader, start=1):
            x_data = x_data.to(device)

            # sample negative images from noise
            x_noise = torch.randn_like(x_data)
            x_noise = x_noise.to(device).clamp(-1.0, 1.0)

            with torch.no_grad():
                x_neg_init = x_noise

            x_neg = langevin_sampling(model, x_neg_init, steps=langevin_steps)

            # compute energies
            e_data = model(x_data)
            e_neg = model(x_neg)

            # loss: lower energy on data, higher on negative samples
            loss = e_data.mean() - e_neg.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if i % 100 == 0:
                print(f"[Epoch {epoch} Step {i}] loss={loss.item():.4f}")

        # save checkpoint each epoch
        ckpt_path = models_dir / "energy_cifar10.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"[Epoch {epoch}] saved {ckpt_path}")

    print("Training finished.")


if __name__ == "__main__":
    train_energy()
