# GPU image: docker build -t facade-maker . && docker run --gpus all -p 8000:8000 -v hf:/data/hf -v out:/data/outputs facade-maker
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 fonts-dejavu-core ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV HF_HOME=/data/hf OUTPUT_DIR=/data/outputs DEFAULT_ENGINE=sd15 PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1
VOLUME ["/data/outputs", "/data/hf"]
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
