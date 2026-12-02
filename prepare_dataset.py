
import os
import pandas as pd

PATH = "data/raw/accepted_2007_to_2018Q4.csv.gz"
OUTPUT = "data/processed/credit_risk_sample.csv"

TARGET_ROWS = 200_000
EXPECTED_ELIGIBLE = 1_345_350

FEATURES = [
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
    "emp_length",
    "home_ownership"
]

USE_COLS = FEATURES + ["loan_status", "issue_d"]

LABELS = {
    "Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1
}

def main():
    os.makedirs("data/processed", exist_ok=True)

    fraction = TARGET_ROWS / EXPECTED_ELIGIBLE

    samples = []
    total_eligible = 0

    print("PREPARING CREDIT RISK DATASET...")
    print("Target sample size:", TARGET_ROWS)

    for i, chunk in enumerate(
        pd.read_csv(
            PATH,
            compression="gzip",
            usecols=USE_COLS,
            chunksize=100_000
        )
    ):
        chunk = chunk[chunk["loan_status"].isin(LABELS)].copy()

        total_eligible += len(chunk)

        if len(chunk) > 0:
            sampled = chunk.sample(
                frac=fraction,
                random_state=42 + i
            )

            sampled["target"] = (
                sampled["loan_status"].map(LABELS)
            )

            samples.append(sampled)

        print(
            f"Processed chunk {i + 1} | "
            f"Eligible records: {total_eligible:,}"
        )

    if not samples:
        raise ValueError("No eligible loan records found.")

    result = pd.concat(samples, ignore_index=True)

    # Ensure a maximum of 200,000 records
    if len(result) > TARGET_ROWS:
        result = result.sample(
            n=TARGET_ROWS,
            random_state=42
        )

    result = result.reset_index(drop=True)

    result.to_csv(OUTPUT, index=False)

    print("\n" + "=" * 45)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 45)

    print("Eligible records:", f"{total_eligible:,}")
    print("Prepared records:", f"{len(result):,}")

    print("\nTarget distribution:")
    print(result["target"].value_counts())

    print("\nDefault rate:")
    print(f"{result['target'].mean():.2%}")

    print("\nMissing values:")
    print(result[FEATURES].isna().sum())

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()
