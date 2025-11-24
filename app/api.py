# app/api.py
from fastapi import FastAPI, Query
from fastapi.responses import Response

from .inference_energy import EnergySampler
from .inference_diffusion import DiffusionSampler

app = FastAPI(title="Assignment 4 - Advanced Image Generation (CIFAR-10)")

_energy_sampler: EnergySampler | None = None
_diffusion_sampler: DiffusionSampler | None = None


def get_energy_sampler() -> EnergySampler:
    global _energy_sampler
    if _energy_sampler is None:
        _energy_sampler = EnergySampler("models/energy_cifar10.pt")
    return _energy_sampler


def get_diffusion_sampler() -> DiffusionSampler:
    global _diffusion_sampler
    if _diffusion_sampler is None:
        _diffusion_sampler = DiffusionSampler("models/diffusion_cifar10.pt")
    return _diffusion_sampler


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/energy/generate.png")
def energy_generate(
    n: int = Query(16, ge=1, le=64),
    steps: int = Query(30, ge=1, le=200),
    nrow: int = 4,
):
    sampler = get_energy_sampler()
    png_bytes = sampler.sample_bytes(n=n, steps=steps, nrow=nrow)
    return Response(content=png_bytes, media_type="image/png")


@app.get("/diffusion/generate.png")
def diffusion_generate(
    n: int = Query(16, ge=1, le=64),
    nrow: int = 4,
):
    sampler = get_diffusion_sampler()
    png_bytes = sampler.sample_bytes(n=n, nrow=nrow)
    return Response(content=png_bytes, media_type="image/png")
