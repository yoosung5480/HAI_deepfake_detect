# =========================
# Base Image (Python 3.12)
# =========================
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# =========================
# System packages
# =========================
RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# =========================
# Workdir
# =========================
WORKDIR /app

# =========================
# Python dependencies
# =========================
COPY env/requirements.txt ./requirements.txt
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# =========================
# Project source
# =========================
COPY src/ src/
COPY inference.py .
COPY train.py .
COPY models/ models/
COPY weights/ weights/
COPY config/ config/

# =========================
# Data (필수 제출)
# =========================
COPY train_data/ train_data/
COPY test_data/ test_data/

# =========================
# Output directories
# =========================
RUN mkdir -p submissions runs test_data/config

# =========================
# Default command (inference)
# =========================
CMD ["python", "inference.py", "models/best/checkpoints/best.pt"]
