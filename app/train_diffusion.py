# app/train_diffusion.py  (FAST VERSION)

from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

from .diffusion_model import SimpleUNet


def get_cifar10_loader(batch_size=32):
    transform = transforms.Compose([
        transforms.Resize(32),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5)),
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
        num_workers=0,
        drop_last=True,
    )
    return loader


def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, T)


def train_diffusion(
    epochs: int = 1,   # only 1 epoch
    T: int = 100,      # drastically reduce timesteps from 1000 → 100
    max_steps: int = 20,  # only run 20 batches total
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    loader = get_cifar10_loader(batch_size=32)
    model = SimpleUNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    mse = nn.MSELoss()

    betas = linear_beta_schedule(T).to(device)
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    step_counter = 0

    for epoch in range(1, epochs + 1):
        for i, (x0, _) in enumerate(loader, start=1):
            if step_counter >= max_steps:
                break

            x0 = x0.to(device)
            bsz = x0.size(0)
            t = torch.randint(0, T, (bsz,), device=device, dtype=torch.long)

            noise = torch.randn_like(x0)
            a_bar_t = alphas_bar[t].view(-1, 1, 1, 1)
            xt = torch.sqrt(a_bar_t) * x0 + torch.sqrt(1.0 - a_bar_t) * noise

            pred_noise = model(xt, t.float() / T)
            loss = mse(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step_counter += 1
            print(f"[Step {step_counter}/{max_steps}] loss={loss.item():.4f}")

        print("Stopping early after max_steps.")
        break

    ckpt_path = models_dir / "diffusion_cifar10.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "T": T,
            "betas": betas.cpu(),
        },
        ckpt_path,
    )
    print(f"Saved diffusion model to {ckpt_path}")


if __name__ == "__main__":
    train_diffusion()
