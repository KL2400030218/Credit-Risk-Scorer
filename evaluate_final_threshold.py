
import os
import json
import pickle

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from train_model import load_data, split_data, ALL_FEATURES

THRESHOLD = 0.15

print("Loading dataset and chronological split...")

df = load_data()
_, _, test_df = split_data(df)

X_test = test_df[ALL_FEATURES]
y_test = test_df["target"].astype(int)

print("\nLoading selected model...")

with open("models/credit_model.pkl", "rb") as f:
    model = pickle.load(f)

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= THRESHOLD
).astype(int)

print("\nFINAL TEST RESULTS")
print("=" * 50)

print("Decision threshold:", THRESHOLD)
print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
print("PR-AUC:", round(average_precision_score(y_test, probabilities), 4))

print("\nPrecision:", round(
    precision_score(y_test, predictions), 4
))

print("Recall:", round(
    recall_score(y_test, predictions), 4
))

print("F1-score:", round(
    f1_score(y_test, predictions), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Non-default", "Default"],
    zero_division=0
))

# Save the selected operating threshold
metadata_path = "models/model_metadata.json"

with open(metadata_path, "r") as f:
    metadata = json.load(f)

metadata["decision_threshold"] = THRESHOLD

with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=4)

print("\nThreshold saved in model_metadata.json")
print("FINAL THRESHOLD EVALUATION COMPLETE!")
