# Assignment 4

# Install dependencies

```bash
uv sync

# Train Energy-Based Model

uv run python -m app.train_energy

# Train Diffusion Model

uv run python -m app.train_diffusion

# Run the API

uv run uvicorn app.api:app --reload


Then open:

Health check: http://127.0.0.1:8000/health

Docs: http://127.0.0.1:8000/docs

Energy samples: http://127.0.0.1:8000/energy/generate.png

Diffusion samples: http://127.0.0.1:8000/diffusion/generate.png