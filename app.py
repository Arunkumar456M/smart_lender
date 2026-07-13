"""
app.py
=======
Smart Lender - Flask web application (Epic 5: Application Building)

  Story 2: Flask application integrating the trained ML model
  Story 3: Endpoints to run / test / validate predictions

Loads the pre-trained XGBoost pipeline (model + scaler + encoders) produced
by train_model.py and serves a professional web UI for real-time loan
approval predictions.
"""

import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load model artifacts once at startup
# ---------------------------------------------------------------------------
model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
label_encoders = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
target_encoder = joblib.load(os.path.join(MODELS_DIR, "target_encoder.pkl"))
feature_cols = joblib.load(os.path.join(MODELS_DIR, "feature_cols.pkl"))
numeric_cols = joblib.load(os.path.join(MODELS_DIR, "numeric_cols.pkl"))

with open(os.path.join(MODELS_DIR, "metadata.json")) as f:
    metadata = json.load(f)

# In-memory store of recent predictions (mirrors the Prediction_Result /
# Loan_Application entities from the ER diagram) so the dashboard has
# something to display. Resets when the server restarts.
prediction_log = []


def build_feature_row(payload):
    """Transform raw form/JSON input into the model's expected feature vector."""
    dependents_raw = str(payload.get("dependents", "0")).strip()
    dependents_raw = "3" if dependents_raw in ("3+", "3", "3.0") else dependents_raw
    try:
        dependents = int(float(dependents_raw))
    except ValueError:
        dependents = 0

    row = {
        "Gender": payload.get("gender", "Male"),
        "Married": payload.get("married", "No"),
        "Dependents": dependents,
        "Education": payload.get("education", "Graduate"),
        "Self_Employed": payload.get("self_employed", "No"),
        "ApplicantIncome": float(payload.get("applicant_income", 0) or 0),
        "CoapplicantIncome": float(payload.get("coapplicant_income", 0) or 0),
        "LoanAmount": float(payload.get("loan_amount", 0) or 0),
        "Loan_Amount_Term": float(payload.get("loan_term", 360) or 360),
        "Credit_History": float(payload.get("credit_history", 1) or 0),
        "Property_Area": payload.get("property_area", "Urban"),
    }

    df_row = pd.DataFrame([row])

    for col, le in label_encoders.items():
        val = df_row.at[0, col]
        if val not in le.classes_:
            # Fallback to the most frequent class the encoder has seen
            val = le.classes_[0]
        df_row[col] = le.transform([val])[0]

    df_row[numeric_cols] = scaler.transform(df_row[numeric_cols])
    df_row = df_row[feature_cols]
    return df_row, row


@app.route("/")
def home():
    return render_template("index.html", metadata=metadata)


@app.route("/about")
def about():
    return render_template("about.html", metadata=metadata)


@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html",
        metadata=metadata,
        predictions=list(reversed(prediction_log[-25:])),
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if request.is_json:
            payload = request.get_json()
        else:
            payload = request.form.to_dict()

        features, cleaned_input = build_feature_row(payload)
        pred_encoded = model.predict(features)[0]
        proba = model.predict_proba(features)[0]
        pred_label = target_encoder.inverse_transform([pred_encoded])[0]
        approved = pred_label == "Y"
        confidence = float(proba[1] if approved else proba[0]) * 100

        result = {
            "applicant_name": payload.get("applicant_name", "Applicant"),
            "loan_id": f"LP{datetime.now().strftime('%y%m%d%H%M%S')}",
            "approved": bool(approved),
            "status_label": "Approved" if approved else "Rejected",
            "confidence": round(confidence, 2),
            "probability_approved": round(float(proba[1]) * 100, 2),
            "probability_rejected": round(float(proba[0]) * 100, 2),
            "model_used": metadata["best_model_name"],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "input": cleaned_input,
        }

        prediction_log.append(result)

        if request.is_json:
            return jsonify(result)
        return render_template("result.html", result=result, metadata=metadata)

    except Exception as exc:
        error_msg = f"Prediction failed: {exc}"
        if request.is_json:
            return jsonify({"error": error_msg}), 400
        return render_template("result.html", error=error_msg, metadata=metadata)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": metadata["best_model_name"]})


@app.route("/api/metadata")
def api_metadata():
    return jsonify(metadata)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
