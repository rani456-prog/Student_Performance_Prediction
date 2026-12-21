"""
app.py
------
Flask Web Application for Student Performance Prediction.
Provides web routes for interactive user predictions and RESTful JSON endpoints.
"""

import json
import os
from flask import Flask, jsonify, render_template, request
from src.predict import PredictionPipeline

app = Flask(__name__)

# Initialize ML inference pipeline
inference_pipeline = PredictionPipeline(
    model_path="models/model.pkl",
    preprocessor_path="models/preprocessor.pkl"
)

# Load evaluation metrics for display
METRICS_PATH = "models/metrics.json"
model_metrics = {}
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        model_metrics = json.load(f)


@app.route("/", methods=["GET"])
def home():
    """Renders the main prediction portal with model performance stats."""
    return render_template("index.html", metrics=model_metrics.get("metrics", {}))


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles form submission from web interface.
    Validates inputs, executes ML inference, and renders results.
    """
    try:
        # Extract form inputs
        form_data = {
            "gender": request.form.get("gender", "").strip(),
            "race_ethnicity": request.form.get("race_ethnicity", "").strip(),
            "parental_level_of_education": request.form.get("parental_level_of_education", "").strip(),
            "lunch": request.form.get("lunch", "").strip(),
            "test_preparation_course": request.form.get("test_preparation_course", "").strip(),
            "reading_score": float(request.form.get("reading_score", 0)),
            "writing_score": float(request.form.get("writing_score", 0)),
        }

        # Input validation
        for score_col in ["reading_score", "writing_score"]:
            val = form_data[score_col]
            if val < 0 or val > 100:
                raise ValueError(f"{score_col.replace('_', ' ').title()} must be between 0 and 100.")

        # Run inference
        prediction_result = inference_pipeline.predict_student(form_data)

        return render_template(
            "result.html",
            prediction=prediction_result,
            metrics=model_metrics.get("metrics", {})
        )

    except ValueError as ve:
        return render_template(
            "index.html",
            error=str(ve),
            metrics=model_metrics.get("metrics", {})
        ), 400
    except Exception as e:
        return render_template(
            "index.html",
            error=f"Prediction error: {str(e)}",
            metrics=model_metrics.get("metrics", {})
        ), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """REST API endpoint for programmatic JSON predictions."""
    try:
        data = request.get_json(force=True)
        required_fields = [
            "gender",
            "race_ethnicity",
            "parental_level_of_education",
            "lunch",
            "test_preparation_course",
            "reading_score",
            "writing_score",
        ]

        for field in required_fields:
            if field not in data:
                return jsonify({"status": "error", "message": f"Missing required field: {field}"}), 400

        # Validate score bounds
        for score_col in ["reading_score", "writing_score"]:
            val = float(data[score_col])
            if val < 0 or val > 100:
                return jsonify({"status": "error", "message": f"{score_col} must be between 0 and 100"}), 400

        result = inference_pipeline.predict_student(data)
        return jsonify({"status": "success", "data": result}), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    """Returns champion model metrics and hyperparameters."""
    return jsonify({"status": "success", "data": model_metrics}), 200


@app.errorhandler(404)
def not_found(e):
    return render_template("index.html", error="Page not found (404).", metrics=model_metrics.get("metrics", {})), 404


if __name__ == "__main__":
    # Run development server
    port = int(os.environ.get("PORT", 5000))
    print(f"[Flask] Server starting at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=True)
