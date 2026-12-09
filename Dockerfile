FROM runpod/pytorch:2.2.1-py3.10-cuda12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/hf_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    ffmpeg \
    git \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN git clone --depth 1 https://github.com/bytedance/LatentSync.git /app/LatentSync

WORKDIR /app/LatentSync

RUN sed -i '/^gradio/d; s/mediapipe==0\.10\.11/mediapipe==0.10.21/' requirements.txt && \
    pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir cython numpy==1.26.4 && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir runpod requests

RUN huggingface-cli download ByteDance/LatentSync-1.6 whisper/tiny.pt --local-dir checkpoints && \
    huggingface-cli download ByteDance/LatentSync-1.6 latentsync_unet.pt --local-dir checkpoints

COPY handler.py /app/LatentSync/handler.py

CMD ["python", "-u", "/app/LatentSync/handler.py"]
