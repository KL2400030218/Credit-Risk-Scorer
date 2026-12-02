
import pandas as pd

PATH = "data/raw/accepted_2007_to_2018Q4.csv.gz"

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

USE_COLS = FEATURES + ["loan_status"]

status_counts = {}
missing_counts = pd.Series(0, index=FEATURES, dtype="int64")
total_rows = 0

print("SCANNING COMPLETE DATASET...")
print("This may take a few minutes.\n")

for chunk_number, chunk in enumerate(
    pd.read_csv(
        PATH,
        compression="gzip",
        usecols=USE_COLS,
        chunksize=100_000
    ),
    start=1
):
    total_rows += len(chunk)

    counts = chunk["loan_status"].value_counts(dropna=False)

    for status, count in counts.items():
        status_counts[status] = (
            status_counts.get(status, 0) + count
        )

    missing_counts += chunk[FEATURES].isna().sum()

    print(
        f"Processed chunk {chunk_number} | "
        f"Total rows: {total_rows:,}"
    )

print("\n" + "=" * 50)
print("COMPLETE DATASET INSPECTION")
print("=" * 50)

print(f"\nTotal records: {total_rows:,}")

print("\nLOAN STATUS DISTRIBUTION:")

for status, count in sorted(
    status_counts.items(),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{str(status):30} {count:,}")

print("\nMISSING VALUES IN FEATURES:")

for feature, count in missing_counts.items():
    percentage = (count / total_rows) * 100
    print(f"{feature:25} {count:12,} ({percentage:.2f}%)")

resolved = (
    status_counts.get("Fully Paid", 0)
    + status_counts.get("Charged Off", 0)
)

defaults = status_counts.get("Charged Off", 0)

if resolved:
    print(f"\nResolved loans: {resolved:,}")
    print(f"Default rate: {defaults / resolved:.2%}")

print("\nFULL DATASET INSPECTION COMPLETE!")
