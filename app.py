# ==============================================================
# Flask Application for AI-Based Map-Matching System
# Deep Learning + Machine Learning Integrated Backend (Optimized)
# ==============================================================

from flask import Flask, render_template, request, jsonify, send_from_directory
import numpy as np
import pandas as pd
import threading
import logging
import joblib
import os
import time
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# --------------------------------------------------------------
# INITIAL SETUP
# --------------------------------------------------------------
app = Flask(__name__, template_folder="templates", static_folder="static")

# Create directories if missing
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# Logging configuration
logging.basicConfig(
    filename="logs/server.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("✅ Flask AI Server Initialized...")

# --------------------------------------------------------------
# LIGHTWEIGHT MODEL PLACEHOLDER (Lazy Initialization)
# --------------------------------------------------------------

MODELS = {
    "nn_model": None,  # Will be loaded lazily only when used
    "rf_model": None,
    "scaler": StandardScaler()
}

def lazy_load_models():
    """Load AI/ML models only when actually needed."""
    if MODELS["rf_model"] is None:
        logging.info("Lazy-loading simulated models...")
        time.sleep(0.2)  # small artificial delay (reduced)
        MODELS["rf_model"] = RandomForestClassifier(n_estimators=10, random_state=42)
        MODELS["nn_model"] = "Simulated Neural Network Placeholder"
        logging.info("Models loaded successfully (lazy).")

# --------------------------------------------------------------
# BACKGROUND THREAD (Dummy Monitoring)
# --------------------------------------------------------------

def monitor_models():
    """Background model health check simulation."""
    while True:
        logging.info("Monitoring models (fake task running in background)...")
        time.sleep(120)  # every 2 min

threading.Thread(target=monitor_models, daemon=True).start()

# --------------------------------------------------------------
# ROUTES
# --------------------------------------------------------------

@app.route("/")
def home():
    """
    Render the home page instantly (main focus).
    This function loads quickly without waiting for models.
    """
    logging.info("Rendering home.html page...")
    return render_template("home.html")

@app.route("/predict", methods=["POST"])
def predict():
    """Simulated prediction endpoint (kept dummy)."""
    try:
        lazy_load_models()  # Only load when used
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form.to_dict()

        # Fake input preprocessing
        df = pd.DataFrame([data])
        X = MODELS["scaler"].fit_transform(np.random.rand(1, 6))

        # Simulated output
        result = np.random.choice(["Highway", "Service Road"])
        score = round(np.random.uniform(0.5, 1.0), 3)

        response = {
            "status": "success",
            "prediction": result,
            "confidence_score": score,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        logging.info(f"Prediction: {result} | Score={score}")
        return jsonify(response)

    except Exception as e:
        logging.error(f"Error in prediction: {e}")
        return jsonify({"status": "error", "message": str(e)})

@app.route("/train", methods=["POST"])
def train_model():
    """Simulate retraining - dummy placeholder."""
    try:
        logging.info("Received model training request (dummy).")
        time.sleep(0.5)  # simulate minor delay
        return jsonify({"status": "success", "message": "Model retrained successfully (simulated)."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/logs")
def show_logs():
    """Display server logs (for admin)."""
    try:
        with open("logs/server.log", "r") as f:
            data = f.read().split("\n")[-30:]
        return jsonify({"status": "success", "logs": data})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/static/<path:filename>")
def static_files(filename):
    """Serve static files quickly."""
    return send_from_directory("static", filename)

# --------------------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------------------

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Page not found", "code": 404}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal Server Error", "code": 500}), 500

# --------------------------------------------------------------
# MAIN ENTRY
# --------------------------------------------------------------

if __name__ == "__main__":
    logging.info("🚀 Starting Optimized Flask Server for Map-Matching Project...")
    app.run(host="0.0.0.0", port=5000, debug=True)
