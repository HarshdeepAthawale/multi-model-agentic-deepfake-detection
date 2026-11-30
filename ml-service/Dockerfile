FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage cache
COPY requirements.txt .

# Upgrade pip and install with increased timeout/retries for large packages
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --timeout 300 --retries 5 -r requirements.txt

# Copy application code
COPY . .

# Create checkpoints directory for model fine-tuning
RUN mkdir -p /app/checkpoints

# EfficientNet-B0 model mounted as volume at /app/model (best_deepfake_model.pth)
# SigLIP + wav2vec2 download from hub on first run if not cached

# Expose port
EXPOSE 5000

# Run the application
CMD ["python", "app.py"]
