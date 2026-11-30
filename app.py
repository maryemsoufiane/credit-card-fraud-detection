"""Flask web app that serves the credit card fraud detection model."""
import json
import math
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

MODEL_DIR = Path(__file__).parent / "model"
MODEL_PATH = MODEL_DIR / "fraud_model.joblib"
META_PATH = MODEL_DIR / "metadata.json"

if not MODEL_PATH.exists() or not META_PATH.exists():
    raise SystemExit(
        "Model not found. Train it first:\n    python train_model.py --data path/to/creditcard.csv"
    )

model = joblib.load(MODEL_PATH)
meta = json.loads(META_PATH.read_text())
FEATURES = meta["features"]
THRESHOLD = meta["threshold"]

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html", n_features=len(FEATURES), features=FEATURES)


@app.route("/samples")
def samples():
    return jsonify(meta["samples"])


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    data = payload.get("data")

    if not isinstance(data, list) or len(data) != len(FEATURES):
        return jsonify({"error": f"Expected a list of {len(FEATURES)} numbers ({', '.join(FEATURES)})."}), 400
    try:
        values = [float(v) for v in data]
    except (TypeError, ValueError):
        return jsonify({"error": "All values must be numbers."}), 400
    if not all(math.isfinite(v) for v in values):
        return jsonify({"error": "Values must be finite numbers."}), 400

    row = pd.DataFrame([values], columns=FEATURES)
    probability = float(model.predict_proba(row)[0, 1])
    return jsonify({
        "prediction": int(probability >= THRESHOLD),
        "fraud_probability": round(probability, 4),
        "threshold": round(THRESHOLD, 4),
    })


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
