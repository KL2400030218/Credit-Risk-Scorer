
from flask import Flask, request, jsonify, render_template
from pathlib import Path
import numpy as np
import pandas as pd
import pickle
import json
import os
import shap

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "credit_model.pkl"
EXPLAINER_PATH = MODEL_DIR / "shap_explainer.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.json"


# --------------------------------------------------
# FEATURE CONFIGURATION
# --------------------------------------------------

FEATURE_NAMES = [
    "loan_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "emp_length_num",
    "home_ownership_enc"
]

INTEGER_FEATURES = {
    "delinq_2yrs",
    "fico_range_low",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "total_acc",
    "emp_length_num",
    "home_ownership_enc"
}

model = None
explainer = None
decision_threshold = 0.15
transformed_feature_names = []


# --------------------------------------------------
# LOAD TRAINED ARTIFACTS
# --------------------------------------------------

def load_artifacts():

    global model
    global explainer
    global decision_threshold
    global transformed_feature_names

    required_files = [
        MODEL_PATH,
        EXPLAINER_PATH,
        METADATA_PATH,
        FEATURE_NAMES_PATH
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required model artifact missing: {path}"
            )

    print("Loading trained CreditSense model...")

    # Load only trusted project artifacts.
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(EXPLAINER_PATH, "rb") as f:
        explainer = pickle.load(f)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with open(FEATURE_NAMES_PATH, "r", encoding="utf-8") as f:
        transformed_feature_names = json.load(f)

    decision_threshold = float(
        metadata.get("decision_threshold", 0.15)
    )

    if not 0 < decision_threshold < 0.35:
        raise ValueError(
            "Decision threshold is incompatible with risk categories."
        )

    print("Model:", metadata.get("best_model"))
    print("Decision threshold:", decision_threshold)
    print("Model artifacts loaded successfully!")


# --------------------------------------------------
# PREPARE AND VALIDATE APPLICANT INPUT
# --------------------------------------------------

def prepare_input(data):

    missing_features = [
        feature for feature in FEATURE_NAMES
        if feature not in data
        or data[feature] is None
        or (
            isinstance(data[feature], str)
            and not data[feature].strip()
        )
    ]

    if missing_features:
        raise ValueError(
            "Missing required fields: "
            + ", ".join(missing_features)
        )

    numeric_values = {}

    for feature in FEATURE_NAMES:

        raw_value = data[feature]

        if isinstance(raw_value, bool):
            raise ValueError(
                f"Invalid numeric input for {feature}"
            )

        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                f"Invalid numeric input for {feature}"
            )

        if not np.isfinite(value):
            raise ValueError(
                f"Non-finite input for {feature}"
            )

        if value < 0:
            raise ValueError(
                f"{feature} cannot be negative"
            )

        if feature in INTEGER_FEATURES:
            if not value.is_integer():
                raise ValueError(
                    f"{feature} must be a whole number"
                )

        numeric_values[feature] = value

    # Validate important financial inputs.

    for feature in [
        "loan_amnt",
        "installment",
        "annual_inc"
    ]:
        if numeric_values[feature] <= 0:
            raise ValueError(
                f"{feature} must be greater than zero"
            )

    if not 0 <= numeric_values["int_rate"] <= 100:
        raise ValueError(
            "Interest rate must be between 0 and 100"
        )

    if not 300 <= numeric_values["fico_range_low"] <= 850:
        raise ValueError(
            "FICO score must be between 300 and 850"
        )

    if not 0 <= numeric_values["emp_length_num"] <= 10:
        raise ValueError(
            "Employment length must be between 0 and 10"
        )

    if numeric_values["home_ownership_enc"] not in [0, 1, 2]:
        raise ValueError(
            "home_ownership_enc must be 0, 1 or 2"
        )

    return pd.DataFrame(
        [numeric_values],
        columns=FEATURE_NAMES
    )


# --------------------------------------------------
# GENERATE REAL SHAP EXPLANATIONS
# --------------------------------------------------

def generate_shap_explanations(input_df):

    preprocessor = model.named_steps["preprocessor"]

    transformed = preprocessor.transform(input_df)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    shap_output = explainer.shap_values(transformed)

    if isinstance(shap_output, list):
        shap_output = shap_output[1]

    shap_array = np.asarray(shap_output)

    if shap_array.ndim == 3:
        shap_array = shap_array[0, :, 1]

    elif shap_array.ndim == 2:
        shap_array = shap_array[0]

    else:
        raise ValueError(
            f"Unexpected SHAP output shape: {shap_array.shape}"
        )

    if len(shap_array) != len(transformed_feature_names):
        raise ValueError(
            "SHAP feature count does not match saved feature names"
        )

    if not np.all(np.isfinite(shap_array)):
        raise ValueError(
            "SHAP output contains non-finite values"
        )

    explanations = []

    for name, value in zip(
        transformed_feature_names,
        shap_array
    ):

        clean_name = (
            name.replace("numeric__", "")
                .replace("categorical__", "")
        )

        explanations.append({
            "feature": clean_name,
            "value": round(float(value), 5)
        })

    explanations.sort(
        key=lambda item: abs(item["value"]),
        reverse=True
    )

    return explanations[:8]


# --------------------------------------------------
# RISK CLASSIFICATION
# --------------------------------------------------

def risk_label(probability):

    if probability < decision_threshold:
        return "LOW"

    elif probability < 0.35:
        return "MODERATE"

    elif probability < 0.60:
        return "HIGH"

    return "VERY HIGH"


# --------------------------------------------------
# FRONTEND
# --------------------------------------------------

@app.route("/")
def index():

    return render_template("index.html")


# --------------------------------------------------
# MODEL STATUS
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    ready = (
        model is not None
        and explainer is not None
        and bool(transformed_feature_names)
    )

    return jsonify({
        "status": "healthy" if ready else "unavailable",
        "mode": "live" if ready else "unavailable",
        "model_loaded": model is not None,
        "explainer_loaded": explainer is not None,
        "decision_threshold": decision_threshold
    }), 200 if ready else 503


# --------------------------------------------------
# REQUEST SIZE ERROR
# --------------------------------------------------

@app.errorhandler(413)
def request_too_large(error):

    return jsonify({
        "error": "Request payload is too large."
    }), 413


# --------------------------------------------------
# PREDICTION API
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if model is None:
        return jsonify({
            "error": "Trained ML model is not available."
        }), 503

    if not request.is_json:
        return jsonify({
            "error": "Content-Type must be application/json."
        }), 415

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Please provide a valid JSON object."
        }), 400

    # Validate applicant inputs separately.

    try:
        input_df = prepare_input(data)

    except ValueError as error:
        return jsonify({
            "error": str(error)
        }), 400

    # Generate the actual model prediction.

    try:

        probability = float(
            model.predict_proba(input_df)[0][1]
        )

        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(
                "Model returned an invalid probability"
            )

        prediction = (
            "DEFAULT"
            if probability >= decision_threshold
            else "NON-DEFAULT"
        )

        risk_level = risk_label(probability)

        shap_values = []
        explanation_available = False

        if explainer is not None:

            try:
                shap_values = generate_shap_explanations(
                    input_df
                )

                explanation_available = bool(shap_values)

            except Exception:
                app.logger.exception(
                    "SHAP explanation generation failed"
                )

        return jsonify({

            "default_probability": round(
                probability, 4
            ),

            "default_percentage": round(
                probability * 100, 2
            ),

            "prediction": prediction,

            "decision_threshold": decision_threshold,

            "risk_level": risk_level,

            "shap_values": shap_values,

            "explanation_available": explanation_available,

            "mode": "live"

        })

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed. Check the server logs."
        }), 500


# --------------------------------------------------
# INITIALIZE MODEL FOR FLASK AND GUNICORN
# --------------------------------------------------

load_artifacts()


# --------------------------------------------------
# LOCAL APPLICATION STARTUP
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
