"""Flask API serving the best regression and classification models.

Routes
------
GET  /health              -> service status and which models are loaded
POST /predict/price       -> best regression model, predicts the price in SAR
POST /predict/class       -> best classification model (Gear_Type: Automatic / Manual)

Both POST routes accept one JSON object or a list of objects with raw feature values.
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # makes the custom transformer importable for joblib
import carprice  # noqa: E402,F401

MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models"))

logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
log = logging.getLogger("car-api")

META = json.loads((MODEL_DIR / "model_metadata.json").read_text())
REGRESSOR = joblib.load(MODEL_DIR / META["regression"]["file"])
CLASSIFIER = joblib.load(MODEL_DIR / META["classification"]["file"])
CLS_TARGET = META["classification"]["target"]
REG_FEATURES = META["regression"]["features"]
CLS_FEATURES = META["classification"]["features"]
NUMERIC = {"Year", "Engine_Size", "Mileage", "Price", "Negotiable"}
log.info("Loaded regressor=%s, classifier=%s (target %s)", META["regression"]["model"],
         META["classification"]["model"], CLS_TARGET)

app = Flask(__name__)


def to_frame(payload, features, required):
    """Turn the JSON body into a DataFrame with the columns the pipeline expects."""
    records = payload if isinstance(payload, list) else [payload]
    if not records or not all(isinstance(r, dict) for r in records):
        raise ValueError("Body must be a JSON object or a list of JSON objects.")
    for i, r in enumerate(records):
        missing = [f for f in required if r.get(f) in (None, "")]
        if missing:
            raise ValueError(f"Record {i}: missing required field(s) {missing}")
    df = pd.DataFrame(records).reindex(columns=features)
    for c in features:
        if c in NUMERIC:
            if c == "Negotiable":
                df[c] = df[c].map(lambda v: 1 if str(v).lower() in ("1", "true", "yes") else 0)
            else:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df, isinstance(payload, list)


@app.get("/health")
def health():
    return jsonify(status="ok",
                   regression_model=META["regression"]["model"],
                   classification_model=META["classification"]["model"],
                   classification_target=META["classification"]["target"])


@app.post("/predict/price")
def predict_price():
    t0 = time.time()
    try:
        X, many = to_frame(request.get_json(force=True), REG_FEATURES, ["Make", "Type", "Year", "Mileage"])
        preds = [round(float(p), -2) for p in REGRESSOR.predict(X)]
    except Exception as exc:  # bad input -> 400 with a readable message
        log.warning("price request rejected: %s", exc)
        return jsonify(error=str(exc)), 400
    out = [{"predicted_price_SAR": p} for p in preds]
    log.info("POST /predict/price n=%d -> %s (%.1f ms)", len(out), preds[:3], 1000 * (time.time() - t0))
    return jsonify(model=META["regression"]["model"], predictions=out if many else out[0])


@app.post("/predict/class")
def predict_class():
    t0 = time.time()
    try:
        X, many = to_frame(request.get_json(force=True), CLS_FEATURES, ["Make", "Type", "Year"])
        labels = CLASSIFIER.predict(X)
        probs = CLASSIFIER.predict_proba(X) if hasattr(CLASSIFIER, "predict_proba") else None
    except Exception as exc:
        log.warning("class request rejected: %s", exc)
        return jsonify(error=str(exc)), 400
    out = []
    for i, lab in enumerate(labels):
        item = {f"predicted_{CLS_TARGET}": str(lab)}
        if probs is not None:
            item["probabilities"] = {str(c): round(float(p), 3) for c, p in zip(CLASSIFIER.classes_, probs[i])}
        out.append(item)
    log.info("POST /predict/class n=%d -> %s (%.1f ms)", len(out), [str(x) for x in labels[:3]],
             1000 * (time.time() - t0))
    return jsonify(model=META["classification"]["model"], target=CLS_TARGET, predictions=out if many else out[0])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
