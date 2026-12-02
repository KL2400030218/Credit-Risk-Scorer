
import pickle
import re
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

DATA_PATH = "data/processed/credit_risk_sample.csv"
MODEL_PATH = "models/xgboost.pkl"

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

ALL_FEATURES = NUMERIC_FEATURES + ["home_ownership_enc"]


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


print("Loading validation dataset...")

df = pd.read_csv(DATA_PATH)

df["emp_length_num"] = df["emp_length"].apply(
    encode_emp_length
)

df["home_ownership_enc"] = df["home_ownership"].apply(
    encode_home_ownership
)

df["issue_d"] = pd.to_datetime(
    df["issue_d"],
    format="%b-%Y",
    errors="coerce"
)

df = df.dropna(subset=["issue_d", "target"])
df = df.sort_values("issue_d").reset_index(drop=True)

dates = np.sort(df["issue_d"].unique())

train_cutoff = dates[int(len(dates) * 0.70)]
validation_cutoff = dates[int(len(dates) * 0.85)]

val_df = df[
    (df["issue_d"] >= train_cutoff) &
    (df["issue_d"] < validation_cutoff)
].copy()

X_val = val_df[ALL_FEATURES]
y_val = val_df["target"].astype(int)

print("Validation records:", len(val_df))

print("\nLoading trained XGBoost model...")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

probabilities = model.predict_proba(X_val)[:, 1]

print("\nTHRESHOLD COMPARISON")
print("=" * 85)

print(
    f"{'Threshold':<12}"
    f"{'Precision':<13}"
    f"{'Recall':<13}"
    f"{'F1':<13}"
    f"{'False Negatives':<18}"
    f"{'False Positives'}"
)

for threshold in np.arange(0.05, 0.51, 0.05):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    print(
        f"{threshold:<12.2f}"
        f"{precision:<13.4f}"
        f"{recall:<13.4f}"
        f"{f1:<13.4f}"
        f"{fn:<18}"
        f"{fp}"
    )

print("\nTHRESHOLD ANALYSIS COMPLETE!")
