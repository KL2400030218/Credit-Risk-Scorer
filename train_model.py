import os
import re
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import shap

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = "data/processed/credit_risk_sample.csv"
MODEL_DIR = "models"

NUMERIC_FEATURES = [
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
    "emp_length_num"
]

CATEGORICAL_FEATURES = ["home_ownership_enc"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------
# FEATURE CONVERSION
# --------------------------------------------------

def encode_emp_length(value):
    if pd.isna(value):
        return np.nan

    value = str(value)

    if "10+" in value:
        return 10

    if "< 1" in value:
        return 0

    match = re.search(r"\d+", value)

    return int(match.group()) if match else np.nan


def encode_home_ownership(value):
    if pd.isna(value):
        return np.nan

    mapping = {
        "OWN": 2,
        "MORTGAGE": 1,
        "RENT": 0,
        "OTHER": 0,
        "NONE": 0,
        "ANY": 0
    }

    return mapping.get(str(value).upper(), np.nan)


# --------------------------------------------------
# LOAD AND PREPARE DATA
# --------------------------------------------------

def load_data():

    print("\nLoading prepared dataset...")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required = [
        "loan_status",
        "issue_d",
        "target",
        "emp_length",
        "home_ownership"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["emp_length_num"] = (
        df["emp_length"].apply(encode_emp_length)
    )

    df["home_ownership_enc"] = (
        df["home_ownership"].apply(encode_home_ownership)
    )

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["target"] = pd.to_numeric(
        df["target"], errors="coerce"
    )

    df["issue_d"] = pd.to_datetime(
        df["issue_d"],
        format="%b-%Y",
        errors="coerce"
    )

    df = df.dropna(subset=["target", "issue_d"])

    df["target"] = df["target"].astype(int)

    if not set(df["target"].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    df = df.sort_values("issue_d").reset_index(drop=True)

    print("Records loaded:", f"{len(df):,}")
    print("Default rate:", f"{df['target'].mean():.2%}")

    return df


# --------------------------------------------------
# CHRONOLOGICAL DATA SPLIT
# --------------------------------------------------

def split_data(df):

    dates = np.sort(df["issue_d"].unique())

    if len(dates) < 10:
        raise ValueError("Not enough unique issue dates.")

    train_cutoff = dates[int(len(dates) * 0.70)]
    validation_cutoff = dates[int(len(dates) * 0.85)]

    train_df = df[df["issue_d"] < train_cutoff].copy()

    val_df = df[
        (df["issue_d"] >= train_cutoff) &
        (df["issue_d"] < validation_cutoff)
    ].copy()

    test_df = df[
        df["issue_d"] >= validation_cutoff
    ].copy()

    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("One of the chronological splits is empty.")

    print("\nCHRONOLOGICAL DATA SPLIT")
    print("-" * 45)

    for name, part in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Testing", test_df)
    ]:
        print(
            f"{name:12} | {len(part):,} records | "
            f"Default rate: {part['target'].mean():.2%} | "
            f"{part['issue_d'].min():%b-%Y} to "
            f"{part['issue_d'].max():%b-%Y}"
        )

    return train_df, val_df, test_df


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

def evaluate_model(name, model, X, y):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    auc = roc_auc_score(y, probabilities)

    ap = average_precision_score(y, probabilities)

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print(f"ROC-AUC: {auc:.4f}")
    print(f"PR-AUC : {ap:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            y,
            predictions,
            target_names=["Non-default", "Default"],
            zero_division=0
        )
    )

    return auc, ap


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def train():

    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_data()

    train_df, val_df, test_df = split_data(df)

    X_train = train_df[ALL_FEATURES]
    y_train = train_df["target"]

    X_val = val_df[ALL_FEATURES]
    y_val = val_df["target"]

    X_test = test_df[ALL_FEATURES]
    y_test = test_df["target"]

    preprocessor = create_preprocessor()

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
    }

    trained_models = {}
    results = {}

    # --------------------------------------------------
    # TRAIN AND COMPARE
    # --------------------------------------------------

    for name, classifier in models.items():

        print("\n" + "#" * 55)
        print("TRAINING:", name)
        print("#" * 55)

        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        auc, ap = evaluate_model(
            name,
            pipeline,
            X_val,
            y_val
        )

        trained_models[name] = pipeline

        results[name] = {
            "ROC_AUC": auc,
            "PR_AUC": ap
        }

        filename = (
            name.lower().replace(" ", "_") + ".pkl"
        )

        with open(
            os.path.join(MODEL_DIR, filename), "wb"
        ) as f:
            pickle.dump(pipeline, f)

    # --------------------------------------------------
    # SELECT BEST MODEL
    # --------------------------------------------------

    best_name = max(
        results,
        key=lambda name: results[name]["ROC_AUC"]
    )

    best_pipeline = trained_models[best_name]

    print("\n" + "=" * 55)
    print("MODEL COMPARISON")
    print("=" * 55)

    comparison = pd.DataFrame(results).T
    comparison = comparison.sort_values(
        "ROC_AUC", ascending=False
    )

    print(comparison)

    print("\nSelected model:", best_name)

    # --------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------

    print("\nFINAL TEST SET EVALUATION")

    test_auc, test_ap = evaluate_model(
        best_name,
        best_pipeline,
        X_test,
        y_test
    )

    # --------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------

    with open(
        os.path.join(MODEL_DIR, "credit_model.pkl"), "wb"
    ) as f:
        pickle.dump(best_pipeline, f)

    # --------------------------------------------------
    # BUILD REAL SHAP EXPLAINER
    # --------------------------------------------------

    print("\nBuilding genuine SHAP explainer...")

    fitted_preprocessor = best_pipeline.named_steps[
        "preprocessor"
    ]

    best_classifier = best_pipeline.named_steps[
        "classifier"
    ]

    background_raw = X_train.sample(
        n=min(100, len(X_train)),
        random_state=42
    )

    background = fitted_preprocessor.transform(background_raw)

    if hasattr(background, "toarray"):
        background = background.toarray()

    feature_names = (
        fitted_preprocessor.get_feature_names_out().tolist()
    )

    if best_name == "Logistic Regression":
        explainer = shap.LinearExplainer(
            best_classifier,
            background
        )
    else:
        explainer = shap.TreeExplainer(
            best_classifier,
            data=background
        )

    with open(
        os.path.join(MODEL_DIR, "shap_explainer.pkl"), "wb"
    ) as f:
        pickle.dump(explainer, f)

    with open(
        os.path.join(MODEL_DIR, "feature_names.json"), "w"
    ) as f:
        json.dump(feature_names, f, indent=4)

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    comparison.to_csv(
        os.path.join(MODEL_DIR, "model_comparison.csv")
    )

    metadata = {
        "best_model": best_name,
        "validation_roc_auc": results[best_name]["ROC_AUC"],
        "validation_pr_auc": results[best_name]["PR_AUC"],
        "test_roc_auc": test_auc,
        "test_pr_auc": test_ap,
        "training_records": len(train_df),
        "validation_records": len(val_df),
        "testing_records": len(test_df),
        "test_start_date": str(test_df["issue_d"].min()),
        "test_end_date": str(test_df["issue_d"].max())
    }

    with open(
        os.path.join(MODEL_DIR, "model_metadata.json"), "w"
    ) as f:
        json.dump(metadata, f, indent=4)

    print("\n" + "=" * 55)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 55)

    print("Best model:", best_name)
    print(f"Test ROC-AUC: {test_auc:.4f}")
    print(f"Test PR-AUC: {test_ap:.4f}")

    print("\nSaved artifacts:")

    for filename in os.listdir(MODEL_DIR):
        print("models/" + filename)


if __name__ == "__main__":
    train()
