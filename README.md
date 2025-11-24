# Assignment 4

1. Build and Start the Server

docker compose up --build -d


2. Generate Images

Once the container is running:

Energy-Based Model
http://localhost:8000/energy/generate.png


Diffusion Model
http://localhost:8000/diffusion/generate.png


3. (Optional) Retraining Models

If needed, training can be done inside the container:

docker exec -it assignment4-cifar10 bash
python -m app.train_energy
python -m app.train_diffusion
