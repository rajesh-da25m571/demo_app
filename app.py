"""
app.py
======
Flask REST API serving the trained diabetes classifier.

Endpoints:
    GET  /health   -> liveness/readiness check, reports whether the model is loaded
    POST /predict  -> accepts the 8 Pima feature values as JSON, returns the
                      predicted class and the probability of a positive outcome
    GET  /metrics  -> exposes Prometheus metrics for scraping

Configuration is read entirely from environment variables so the same image
can run unmodified across environments (local, Docker, Kubernetes):
    MODEL_PATH  - path to the joblib-serialized pipeline (default: model/model.joblib)
    LOG_LEVEL   - Python logging level name (default: INFO)
    API_KEY     - if set, POST /predict requires a matching 'X-API-Key' header
"""

import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

MODEL_PATH = os.environ.get("MODEL_PATH", "model/model.joblib")
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
API_KEY = os.environ.get("API_KEY")  # optional; auth is skipped if unset
METRICS_JSON_PATH = os.environ.get("METRICS_JSON_PATH", "/app/shared_artifacts/metrics.json")

# Order matters: must match the columns the model was trained on in train.py.
FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Prometheus Metrics Definitions
HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total number of HTTP requests processed by endpoint and status",
    ["endpoint", "status_code"],
)

INFERENCE_LATENCY_SECONDS = Histogram(
    "model_inference_latency_seconds",
    "Time spent performing mathematical prediction operations",
)

MODEL_PREDICTIONS_TOTAL = Counter(
    "model_predictions_total",
    "Distribution tracking of model outcome predictions",
    ["outcome"],
)

TRAIN_ACCURACY = Gauge("mlflow_model_accuracy_ratio", "Model accuracy extracted from metrics.json")
TRAIN_F1_SCORE = Gauge("mlflow_model_f1_ratio", "Model F1 score extracted from metrics.json")

model = None


def load_model():
    global model
    logger.info("Loading model from %s", MODEL_PATH)
    try:
        model = joblib.load(MODEL_PATH)
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error("Failed to load model from %s: %s", MODEL_PATH, e)

    metrics_file = Path(METRICS_JSON_PATH)
    if metrics_file.exists():
        try:
            with open(metrics_file, "r") as f:
                data = json.load(f)
            TRAIN_ACCURACY.set(data.get("accuracy", 0.0))
            TRAIN_F1_SCORE.set(data.get("f1_score", 0.0))
            logger.info("Successfully read metrics.json. Prometheus gauges populated.")
        except Exception as e:
            logger.error("Failed to parse metrics.json file data contents: %s", e)
    else:
        logger.warning("metrics.json not found at %s. Gauges default to 0.", METRICS_JSON_PATH)


def validate_payload(payload: dict):
    """Return (cleaned_values, error_message). error_message is None on success."""
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object."

    missing = [f for f in FEATURE_NAMES if f not in payload]
    if missing:
        return None, f"Missing required field(s): {', '.join(missing)}"

    values = {}
    for name in FEATURE_NAMES:
        raw_value = payload[name]
        try:
            values[name] = float(raw_value)
        except (TypeError, ValueError):
            return None, f"Field '{name}' must be numeric, got: {raw_value!r}"

    return values, None


@app.after_request
def track_http_requests(response):
    """Middleware to track HTTP request counts and status codes globally."""
    endpoint = request.endpoint or "unknown"
    HTTP_REQUESTS_TOTAL.labels(endpoint=endpoint, status_code=response.status_code).inc()
    return response


@app.route("/metrics", methods=["GET"])
def metrics():
    """Exposes Prometheus metrics endpoint."""
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


@app.route("/health", methods=["GET"])
def health():
    """Used by Kubernetes liveness/readiness probes."""
    is_ready = model is not None
    status_code = 200 if is_ready else 503
    return (
        jsonify(
            {
                "status": "healthy" if is_ready else "unhealthy",
                "model_loaded": is_ready,
            }
        ),
        status_code,
    )

@app.route('/alert-webhook', methods=['POST'])
def alert_webhook():
    
    alert_data = request.get_json()
    print("\n--- NEW ALERT RECEIVED ---")
    print(json.dumps(alert_data, indent=4))
    print("-------------------------\n")
    
    # Respond back to Alertmanager with a 200 OK status
    return jsonify({"status": "success", "message": "Alert received"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    if API_KEY:
        provided_key = request.headers.get("X-API-Key")
        if provided_key != API_KEY:
            logger.warning("Rejected request with invalid or missing API key.")
            return jsonify({"error": "Unauthorized: invalid or missing X-API-Key header."}), 401

    if model is None:
        return jsonify({"error": "Model is not loaded yet. Try again shortly."}), 503

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    values, error = validate_payload(payload)
    if error:
        return jsonify({"error": error}), 400

    try:
        features = pd.DataFrame([[values[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)
        
        # Time inference execution specifically
        with INFERENCE_LATENCY_SECONDS.time():
            prediction = int(model.predict(features)[0])
            probability = float(model.predict_proba(features)[0][1])

        outcome_str = "diabetic" if prediction == 1 else "non-diabetic"
        MODEL_PREDICTIONS_TOTAL.labels(outcome=outcome_str).inc()  #prometheus

    except Exception:
        logger.exception("Inference failed.")
        return jsonify({"error": "Internal error during inference."}), 500

    return jsonify(
        {
            "prediction": prediction,
            "outcome": outcome_str,
            "probability": round(probability, 4),
        }
    )


load_model()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    host = os.environ.get("HOST", "0.0.0.0")
    app.run(host=host, port=port, use_reloader=False)