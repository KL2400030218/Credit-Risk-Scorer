
import pandas as pd
import os

path = "data/processed/credit_risk_sample.csv"

print("=" * 45)
print("CREDITSENSE DATASET VERIFICATION")
print("=" * 45)

if not os.path.exists(path):
    raise FileNotFoundError(f"Dataset not found: {path}")

df = pd.read_csv(path)

print("\n1. DATASET SHAPE")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n2. TARGET DISTRIBUTION")
print(df["target"].value_counts().sort_index())

print("\n3. DEFAULT RATE")
print(f"{df['target'].mean():.2%}")

print("\n4. LOAN STATUS DISTRIBUTION")
print(df["loan_status"].value_counts())

print("\n5. MISSING VALUES")
print(df.isnull().sum())

print("\n6. DATASET PREVIEW")
print(df.head())

print("\n7. ISSUE DATE RANGE")
print(df["issue_d"].min(), "to", df["issue_d"].max())

print("\nDATASET VERIFICATION COMPLETE!")
