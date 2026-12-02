
from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import pickle
import json
import os
import shap

app = Flask(__name__)

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

MODEL_PATH = "models/credit_model.pkl"
EXPLAINER_PATH = "models/shap_explainer.pkl"
METADATA_PATH = "models/model_metadata.json"
FEATURE_NAMES_PATH = "models/feature_names.json"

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
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required model artifact missing: {path}"
            )

    print("Loading trained CreditSense model...")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(EXPLAINER_PATH, "rb") as f:
        explainer = pickle.load(f)

    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)

    with open(FEATURE_NAMES_PATH, "r") as f:
        transformed_feature_names = json.load(f)

    decision_threshold = float(
        metadata.get("decision_threshold", 0.15)
    )

    print("Model:", metadata.get("best_model"))
    print("Decision threshold:", decision_threshold)
    print("Model artifacts loaded successfully!")


# --------------------------------------------------
# PREPARE APPLICANT INPUT
# --------------------------------------------------

def prepare_input(data):

    values = {
        "loan_amnt": data.get("loan_amnt", 10000),
        "int_rate": data.get("int_rate", 12.0),
        "installment": data.get("installment", 300),
        "annual_inc": data.get("annual_inc", 60000),
        "dti": data.get("dti", 15.0),
        "delinq_2yrs": data.get("delinq_2yrs", 0),
        "fico_range_low": data.get("fico_range_low", 680),
        "inq_last_6mths": data.get("inq_last_6mths", 1),
        "open_acc": data.get("open_acc", 8),
        "pub_rec": data.get("pub_rec", 0),
        "revol_bal": data.get("revol_bal", 5000),
        "revol_util": data.get("revol_util", 30.0),
        "total_acc": data.get("total_acc", 15),
        "emp_length_num": data.get("emp_length_num", 3),
        "home_ownership_enc": data.get("home_ownership_enc", 1)
    }

    numeric_values = {}

    for feature in FEATURE_NAMES:

        try:
            value = float(values[feature])
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid numeric input for {feature}"
            )

        if not np.isfinite(value):
            raise ValueError(
                f"Non-finite input for {feature}"
            )

        numeric_values[feature] = value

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

    if probability < 0.15:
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

    return jsonify({
        "status": "healthy" if model is not None else "unavailable",
        "mode": "live" if model is not None else "unavailable",
        "model_loaded": model is not None,
        "explainer_loaded": explainer is not None,
        "decision_threshold": decision_threshold
    })


# --------------------------------------------------
# PREDICTION API
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        if model is None:
            return jsonify({
                "error": "Trained ML model is not available."
            }), 503

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Please provide valid JSON input."
            }), 400

        input_df = prepare_input(data)

        # Actual trained model prediction
        probability = float(
            model.predict_proba(input_df)[0][1]
        )

        # Apply selected decision threshold
        prediction = (
            "DEFAULT"
            if probability >= decision_threshold
            else "NON-DEFAULT"
        )

        risk_level = risk_label(probability)

        # Generate actual SHAP explanations
        shap_values = []
        explanation_available = False

        if explainer is not None:

            try:
                shap_values = generate_shap_explanations(
                    input_df
                )

                explanation_available = True

            except Exception as shap_error:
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

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception as error:

        app.logger.exception(
            "Prediction failed"
        )

        return jsonify({
            "error": "Prediction failed. Check the server logs."
        }), 500


# --------------------------------------------------
# APPLICATION STARTUP
# --------------------------------------------------

if __name__ == "__main__":

    load_artifacts()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
