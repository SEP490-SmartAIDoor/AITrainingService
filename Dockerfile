# Use a more lightweight base image suitable for cloud deployment
FROM python:3.9-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PIP_TIMEOUT=300
ENV PORT=8000
ENV AzureWebJobsScriptRoot=/app
ENV DEBIAN_FRONTEND=noninteractive

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and install build tools
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python packages with retry mechanism for cloud reliability
RUN pip install --no-cache-dir -r requirements.txt || \
    (sleep 5 && pip install --no-cache-dir -r requirements.txt) || \
    (sleep 10 && pip install --no-cache-dir -r requirements.txt)

# Download YOLOv8 face detection model with retry mechanism
RUN pip install --no-cache-dir ultralytics && \
    (python -c "from ultralytics import YOLO; YOLO('yolov8n-face.pt')" || \
    (sleep 5 && python -c "from ultralytics import YOLO; YOLO('yolov8n-face.pt')"))

# Copy the application code and configuration
COPY main_fastapi.py .
COPY config.py .
COPY models/ models/

# Create necessary directories
RUN mkdir -p dataset/enroll dataset/test

# Health check for container orchestration
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Expose the port that matches the environment variable
EXPOSE ${PORT}

# Command to run the application
CMD ["sh", "-c", "uvicorn main_fastapi:app --host 0.0.0.0 --port ${PORT}"]