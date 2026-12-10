FROM runpod/pytorch:2.0.1-py3.10-cuda11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/hf_cache \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    ffmpeg \
    git \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git /app/MuseTalk

WORKDIR /app/MuseTalk

# Drop Gradio/TensorFlow bloat, keep PyTorch 2.0.1+cu118 ABI intact for prebuilt mmcv 2.0.1 wheel
RUN sed -i '/^gradio/d; /^tensorflow/d; /^tensorboard/d' requirements.txt && \
    pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir cython numpy==1.23.5 && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir runpod requests pyyaml "huggingface_hub[cli]" gdown

# OpenMMLab packages using prebuilt mmcv==2.0.1 cu118/torch2.0 wheel (no slow CUDA compile)
RUN pip install --no-cache-dir -U openmim && \
    pip install --no-cache-dir --no-build-isolation chumpy==0.70 && \
    mim install mmengine && \
    pip install --no-cache-dir mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html && \
    mim install "mmdet==3.1.0" && \
    mim install "mmpose==1.1.0"

# Download all MuseTalk 1.5 weights into /app/MuseTalk/models
RUN mkdir -p models/musetalkV15 models/sd-vae models/whisper models/dwpose models/face-parse-bisent /root/.cache/torch/hub/checkpoints && \
    huggingface-cli download TMElyralab/MuseTalk \
      --local-dir models \
      --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth" && \
    huggingface-cli download stabilityai/sd-vae-ft-mse \
      --local-dir models/sd-vae \
      --include "config.json" "diffusion_pytorch_model.bin" && \
    huggingface-cli download openai/whisper-tiny \
      --local-dir models/whisper \
      --include "config.json" "pytorch_model.bin" "preprocessor_config.json" && \
    huggingface-cli download yzd-v/DWPose \
      --local-dir models/dwpose \
      --include "dw-ll_ucoco_384.pth" && \
    (curl -fSL https://huggingface.co/ManyOtherFunctions/face-parse-bisent/resolve/main/79999_iter.pth \
      -o models/face-parse-bisent/79999_iter.pth || \
      gdown --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O models/face-parse-bisent/79999_iter.pth) && \
    curl -fSL https://download.pytorch.org/models/resnet18-5c106cde.pth \
      -o models/face-parse-bisent/resnet18-5c106cde.pth && \
    (curl -fSL https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth \
      -o /root/.cache/torch/hub/checkpoints/s3fd-619a316812.pth || true)

COPY handler.py /app/MuseTalk/handler.py

CMD ["python", "-u", "/app/MuseTalk/handler.py"]
