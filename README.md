# CreditSense — Explainable Credit Risk Scorer

CreditSense is a machine learning-based credit risk assessment application that estimates loan default risk using historical US Lending Club accepted-loan data. It compares multiple supervised learning models and provides interpretable predictions through SHAP-based feature explanations.

## Live Demo

**[Launch CreditSense](https://creditsense-i7x0.onrender.com)**

Hosted on Render using Flask and Gunicorn.

The free hosting instance may take longer to respond after periods of inactivity.

Use fictional applicant details for testing.
This application is an educational prototype.

## Key Features

- Loan default risk estimation using XGBoost.
- Comparison of Logistic Regression, Random Forest and XGBoost.
- Chronological train-validation-test splitting.
- Class weighting for Logistic Regression and Random Forest.
- Validation-based classification threshold of 0.15.
- SHAP-based individual prediction explanations.
- Flask REST API with input validation and health monitoring endpoint.
- Interactive web interface with risk classification.
- Gunicorn-compatible application initialization.
- Reproducible Python environment with pinned direct dependencies.

## Dataset

The project uses the historical Lending Club accepted-loan dataset.

| Dataset characteristic | Value |
|---|---:|
| Original dataset | Approximately 2.26 million records |
| Original columns | 151 |
| Prepared sample | 200,000 records |
| Input features | 15 |
| Non-default records | 160,044 |
| Default records | 39,956 |
| Default proportion | 19.98% |

Original dataset filename: `accepted_2007_to_2018Q4.csv.gz`

### Target Classification

- Fully Paid: Non-default (0)
- Charged Off: Default (1)
- Default: Default (1)
- Unresolved loan outcomes are excluded.

SMOTE and synthetic oversampling are not used in the implemented training pipeline.

## System Architecture

```mermaid
flowchart TD
    A[Lending Club Dataset] --> B[Data Preparation]
    B --> C[Chronological Data Split]
    C --> D[Preprocessing and Model Training]
    D --> E[Model Comparison]
    E --> F[Selected XGBoost Pipeline]
    F --> G[Saved Model Artifacts]
    G --> H[Flask REST API]
    I[Applicant Input] --> H
    H --> J[Risk Prediction]
    H --> K[SHAP Explanation]
    J --> L[Web Dashboard]
    K --> L
```

## Model Performance

### Validation Results

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| Logistic Regression | 0.7092 | 0.3999 |
| Random Forest | 0.7099 | 0.4032 |
| XGBoost | 0.7138 | 0.4090 |

XGBoost was selected based on validation ROC-AUC.

### Held-Out Test Results

| Metric | Value |
|---|---:|
| ROC-AUC | 0.7029 |
| PR-AUC | 0.3612 |
| Training records | 91,216 |
| Validation records | 82,133 |
| Test records | 26,651 |

These are recorded historical evaluation results. The model has moderate predictive performance and is not independently validated for real lending decisions.

## Decision Threshold

A classification threshold of 0.15 was selected through validation-based threshold analysis.

- Model probability below 0.15: NON-DEFAULT
- Model probability at or above 0.15: DEFAULT

The threshold is an experimental operating choice, not a regulatory credit standard.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12.10 |
| Machine learning | Scikit-learn, XGBoost |
| Data processing | Pandas, NumPy |
| Explainability | SHAP |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| WSGI server | Gunicorn |
| Version control | Git, GitHub |
| Deployment target | Render |

## Project Structure

```text
Credit-Risk-Scorer/
├── app.py
├── prepare_dataset.py
├── inspect_dataset.py
├── train_model.py
├── threshold_analysis.py
├── evaluate_final_threshold.py
├── verify_sample.py
├── models/
│   ├── credit_model.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── shap_explainer.pkl
│   ├── feature_names.json
│   ├── model_metadata.json
│   └── model_comparison.csv
├── templates/
│   └── index.html
├── requirements.txt
├── .python-version
├── .gitignore
├── Procfile
└── README.md
```

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/KL2400030218/Credit-Risk-Scorer.git
cd Credit-Risk-Scorer
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows Command Prompt:

```cmd
.venv\Scripts\activate
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

Pretrained model artifacts are included in the repository. The original dataset and model retraining are not required for inference.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Web interface |
| GET | `/health` | Model artifact availability |
| POST | `/predict` | Credit risk prediction |

### Example Prediction Request

```json
{
  "loan_amnt": 10000,
  "int_rate": 8.5,
  "installment": 316,
  "annual_inc": 100000,
  "dti": 10,
  "delinq_2yrs": 0,
  "fico_range_low": 780,
  "inq_last_6mths": 0,
  "open_acc": 8,
  "pub_rec": 0,
  "revol_bal": 3000,
  "revol_util": 15,
  "total_acc": 20,
  "emp_length_num": 10,
  "home_ownership_enc": 2
}
```

### Example Prediction Result

Selected fields from a locally verified prediction:

```json
{
  "default_probability": 0.0484,
  "default_percentage": 4.84,
  "prediction": "NON-DEFAULT",
  "risk_level": "LOW",
  "decision_threshold": 0.15,
  "explanation_available": true,
  "mode": "live"
}
```

The complete response also includes SHAP feature contributions.

## Deployment

The application is configured for deployment using Gunicorn on a Linux-based hosting environment.

Build command:

```bash
pip install -r requirements.txt
```

Start command:

```bash
gunicorn --workers 1 --bind 0.0.0.0:$PORT app:app
```

Health check endpoint: `/health`

Deployment target: Render.

## Model Limitations

- The model is trained on historical US accepted-loan data.
- All monetary inputs must be in USD.
- Accepted-loan data may introduce selection bias.
- The model has not been independently calibrated.
- Predictions have not been validated for Indian borrowers.
- SHAP contributions explain model behaviour and do not establish causation.
- Interest rate and installment features may depend on prior lending decisions.
- This application is an educational prototype and must not be used for actual lending decisions.
- Use fictional applicant details when testing the public demo.

## Future Enhancements

- Data leakage and outcome maturity analysis.
- Probability calibration.
- Cost-sensitive threshold optimization.
- Enhanced automated testing.
- MLflow experiment tracking and model versioning.
- Data drift monitoring.
- Docker and CI/CD integration.

## Author

Chunduru Ektha Nymisha

GitHub: [KL2400030218](https://github.com/KL2400030218)