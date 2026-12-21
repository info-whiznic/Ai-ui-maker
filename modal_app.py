"""Run the facade maker on Modal (pay-per-second GPU, free monthly credit on Modal's free plan).

    pip install modal && modal setup          # once, logs you in
    modal secret create facade-secrets ACCOUNTS=1 SESSION_SECRET=<long random> CORS_ORIGINS=https://<your-vercel-app>.vercel.app
    modal deploy modal_app.py                 # prints https://<workspace>--facade-maker-web.modal.run

Put that URL in static/config.js (apiBase) for the Vercel front end — see DEPLOY.md.
The GPU only runs while a request is being served; it sleeps after SCALEDOWN seconds.
Models and results live on Modal Volumes so they survive restarts.

Not run against a real Modal account from the build environment: first deploy may need small fixes.
"""
import os
import modal

GPU = os.getenv("MODAL_GPU", "L4")            # L4 is the cheapest card that fits SDXL; "T4" works for SD1.5
SCALEDOWN = int(os.getenv("MODAL_SCALEDOWN", "300"))  # seconds idle before the GPU is released

app = modal.App("facade-maker")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libglib2.0-0", "fonts-dejavu-core", "ffmpeg")
    .pip_install_from_requirements("requirements.txt")
    .env({"HF_HOME": "/data/hf", "OUTPUT_DIR": "/data/outputs", "DEFAULT_ENGINE": "sd15",
          "PYTHONUNBUFFERED": "1"})
    .add_local_dir(".", remote_path="/app", ignore=["outputs", ".git", "tests", "**/__pycache__", "*.ipynb"])
)

models = modal.Volume.from_name("facade-models", create_if_missing=True)
results = modal.Volume.from_name("facade-outputs", create_if_missing=True)

try:
    secrets = [modal.Secret.from_name("facade-secrets")]
except Exception:  # secret optional for a first try
    secrets = []


@app.function(
    image=image, gpu=GPU, secrets=secrets,
    volumes={"/data/hf": models, "/data/outputs": results},
    scaledown_window=SCALEDOWN, timeout=3600,
    max_containers=int(os.getenv("MODAL_MAX_GPUS", "1")),   # keep 1: job state is kept in memory per container, so a 2nd container would not know the 1st one's jobs
)
@modal.concurrent(max_inputs=16)   # many people can browse / poll while one job renders
@modal.asgi_app()
def web():
    import sys
    sys.path.insert(0, "/app")
    os.chdir("/app")
    from app.main import app as fastapi_app
    return fastapi_app
