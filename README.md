# CreditSense — ML Loan Default Risk Analyzer

CreditSense is a machine learning-based loan default risk analyzer that estimates the probability of a borrower defaulting on a loan using historical Lending Club data. The project compares multiple machine learning models and uses XGBoost as the selected model for risk prediction.

It also incorporates SHAP-based explainability to help understand the factors influencing a borrower's predicted risk.

## Features

- Predicts the probability of loan default using borrower financial information.
- Trains and compares three machine learning models:
  - Logistic Regression
  - Random Forest
  - XGBoost
- Handles class imbalance using class-weighting strategies instead of SMOTE.
- Uses a chronological train-validation-test split to reduce data leakage.
- Uses SHAP explainability to interpret feature contributions.
- Evaluates models using ROC-AUC and PR-AUC.
- Applies a probability threshold of 0.15 for classification.
- Provides a Flask REST API with a `/predict` endpoint.
- Includes a web interface for interacting with the loan risk prediction system.

## Dataset

The project uses a Lending Club loan dataset containing approximately 200,000 records and 18 columns.

| Dataset Detail | Value |
|---|---|
| Total records | 200,000 |
| Non-default cases | 160,044 (80.02%) |
| Default cases | 39,956 (19.98%) |
| Data period | April 2008 – September 2018 |

The dataset contains borrower-related financial attributes such as loan amount, interest rate, annual income, debt-to-income ratio, credit score, and credit history.

The raw and processed datasets are not included in this repository due to their size and data redistribution considerations. Dataset preparation and training scripts are provided to support reproducibility.

## Model Training and Evaluation

Three models were trained and compared:

| Model | Validation ROC-AUC | Validation PR-AUC |
|---|---:|---:|
| Logistic Regression | 0.7092 | 0.3999 |
| Random Forest | 0.7099 | 0.4032 |
| XGBoost | 0.7138 | 0.4090 |

XGBoost was selected as the final model based on its validation performance.

### Final Model Test Results

| Metric | XGBoost Test Score |
|---|---:|
| ROC-AUC | 0.7029 |
| PR-AUC | 0.3612 |

The project addresses class imbalance through class-weighting strategies. SMOTE is not used in the implemented training pipeline.

## Explainability

CreditSense uses SHAP (SHapley Additive exPlanations) to interpret model predictions.

SHAP helps identify which borrower attributes contribute to increasing or decreasing the predicted default risk. This improves model interpretability and helps users understand the factors behind a prediction.

## Project Structure

```text
Project-Credit-Risk-Scorer/
├── app.py                 # Flask server and prediction API
├── train_model.py         # Model training and evaluation
├── requirements.txt       # Python dependencies
├── Procfile               # Render deployment configuration
├── models/                # Saved model artifacts
├── data/                  # Lending Club dataset
└── templates/
    └── index.html         # Web interface
```

## Running Locally

### 1. Create a virtual environment

```bash
py -m venv venv
```

### 2. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

Mac/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the models

Download the Lending Club dataset, place it inside the `data/` folder, and run:

```bash
py train_model.py
```

### 5. Start the Flask application

```bash
py app.py
```

### 6. Open the application

```text
http://127.0.0.1:5000
```

## API Usage

CreditSense provides a Flask REST API for loan default risk prediction.

### Endpoint

```text
POST /predict
```

### Example Request

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amnt": 15000,
    "int_rate": 13.5,
    "fico_range_low": 700,
    "annual_inc": 65000,
    "dti": 16.0,
    "delinq_2yrs": 0,
    "installment": 340,
    "inq_last_6mths": 1,
    "open_acc": 9,
    "pub_rec": 0,
    "revol_bal": 8000,
    "revol_util": 35,
    "total_acc": 18,
    "emp_length_num": 4,
    "home_ownership_enc": 1
  }'
```

### Example Response

```json
{
  "default_probability": 0.142,
  "risk_level": "LOW",
  "shap_values": [],
  "mode": "demo"
}
```

*Note: The response above is an illustrative example. Actual prediction values and response fields depend on the running application and model mode.*

## Deployment

The application can be deployed using Render.

1. Push the project repository to GitHub.
2. Create a new Web Service on Render.
3. Connect the GitHub repository.
4. Configure the build command:

```bash
pip install -r requirements.txt
```

5. Configure the start command:

```bash
gunicorn app:app
```

6. Deploy the application.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning Models | Logistic Regression, Random Forest, XGBoost |
| Explainability | SHAP |
| Class Imbalance Handling | Class Weighting |
| Backend | Flask |
| Dataset | Lending Club |
| API | REST API |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Render |

## Project Objective

The objective of CreditSense is to develop an explainable machine learning system that estimates loan default risk from borrower financial data. By comparing multiple models and incorporating SHAP-based explanations, the project aims to support more interpretable and data-driven credit risk assessment.
