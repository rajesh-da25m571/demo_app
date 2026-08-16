# Official Python image
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=1000 -r requirements.txt

# Copy application files
COPY . .

# Expose Flask port
EXPOSE 5002

# Environment variables matching your app paths
ENV PORT=5002 \
    FLASK_RUN_PORT=5002 \
    DATA_PATH="/app/data/pima-indians-diabetes.csv" \
    MODEL_PATH="/app/model/model.joblib" \
    METRICS_JSON_PATH="/app/model/metrics.json"

# Run training and launch Flask via Python
CMD ["/bin/bash", "-c", "python train.py --data-path $DATA_PATH --model-path $MODEL_PATH && python app.py"]