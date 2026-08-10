"""
Exploratory Data Analysis Report for IEEE-CIS Fraud Detection Dataset.

Answers the key questions:
  1. How many transactions are there?
  2. How many features?
  3. Which columns have missing values?
  4. What is the target column?
  5. What data types are present?

Usage:
  python eda_report.py
"""

import pandas as pd
import numpy as np
import os
import sys
import io
import warnings
warnings.filterwarnings("ignore")

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Add project root to path (one level up from scripts/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    TRAIN_TRANSACTION, TRAIN_IDENTITY,
    TEST_TRANSACTION, TEST_IDENTITY, TARGET
)


def print_header(title: str):
    """Print a formatted section header."""
    width = 70
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_subheader(title: str):
    """Print a formatted subsection header."""
    print(f"\n  -- {title} --")


def load_datasets():
    """Load all IEEE-CIS datasets with progress indicators."""
    print_header("LOADING IEEE-CIS FRAUD DETECTION DATASET")

    print("\n  Loading train_transaction.csv ...", end=" ", flush=True)
    train_txn = pd.read_csv(TRAIN_TRANSACTION)
    print(f"✓ ({train_txn.shape[0]:,} rows × {train_txn.shape[1]} cols)")

    print("  Loading train_identity.csv ...", end=" ", flush=True)
    train_id = pd.read_csv(TRAIN_IDENTITY)
    print(f"✓ ({train_id.shape[0]:,} rows × {train_id.shape[1]} cols)")

    print("  Loading test_transaction.csv ...", end=" ", flush=True)
    test_txn = pd.read_csv(TEST_TRANSACTION)
    print(f"✓ ({test_txn.shape[0]:,} rows × {test_txn.shape[1]} cols)")

    print("  Loading test_identity.csv ...", end=" ", flush=True)
    test_id = pd.read_csv(TEST_IDENTITY)
    print(f"✓ ({test_id.shape[0]:,} rows × {test_id.shape[1]} cols)")

    return train_txn, train_id, test_txn, test_id


def question_1(train_txn, train_id, test_txn, test_id):
    """Q1: How many transactions are there?"""
    print_header("Q1: HOW MANY TRANSACTIONS ARE THERE?")

    print(f"""
  ┌───────────────────────────────────────────────────┐
  │  Dataset              │  Transactions             │
  ├───────────────────────┼───────────────────────────┤
  │  Train Transaction    │  {train_txn.shape[0]:>10,}              │
  │  Train Identity       │  {train_id.shape[0]:>10,}              │
  │  Test Transaction     │  {test_txn.shape[0]:>10,}              │
  │  Test Identity        │  {test_id.shape[0]:>10,}              │
  ├───────────────────────┼───────────────────────────┤
  │  TOTAL Transactions   │  {train_txn.shape[0] + test_txn.shape[0]:>10,}              │
  └───────────────────────┴───────────────────────────┘

  Note: Not all transactions have identity records.
  Train: {train_id.shape[0]:,}/{train_txn.shape[0]:,} = {train_id.shape[0]/train_txn.shape[0]*100:.1f}% have identity data
  Test:  {test_id.shape[0]:,}/{test_txn.shape[0]:,} = {test_id.shape[0]/test_txn.shape[0]*100:.1f}% have identity data
    """)


def question_2(train_txn, train_id):
    """Q2: How many features?"""
    print_header("Q2: HOW MANY FEATURES?")

    # Merge to count total
    merged = train_txn.merge(train_id, on="TransactionID", how="left")
    total_features = merged.shape[1] - 1  # Exclude target

    print(f"""
  ┌─────────────────────────────────────────────────────┐
  │  Table                │  Features                   │
  ├───────────────────────┼─────────────────────────────┤
  │  Transaction Table    │  {train_txn.shape[1]:>5} columns              │
  │  Identity Table       │  {train_id.shape[1]:>5} columns              │
  │  Merged (unique)      │  {merged.shape[1]:>5} columns              │
  │  Features (excl. target + ID) │  {total_features - 1:>5}                │
  └───────────────────────┴─────────────────────────────┘

  Feature groups in Transaction table:
    • TransactionDT, TransactionAmt    (2 core features)
    • ProductCD                         (1 product feature)
    • card1-card6                       (6 card features)
    • addr1-addr2                       (2 address features)
    • dist1-dist2                       (2 distance features)
    • P_emaildomain, R_emaildomain      (2 email features)
    • C1-C14                            (14 counting features)
    • D1-D15                            (15 timedelta features)
    • M1-M9                             (9 match features)
    • V1-V339                           (339 Vesta-engineered features)

  Feature groups in Identity table:
    • id_01 to id_38                    (38 identity features)
    • DeviceType                        (1 device type)
    • DeviceInfo                        (1 device info)
    """)


def question_3(train_txn, train_id):
    """Q3: Which columns have missing values?"""
    print_header("Q3: WHICH COLUMNS HAVE MISSING VALUES?")

    # Transaction table missing values
    txn_missing = train_txn.isnull().sum()
    txn_missing_pct = (txn_missing / len(train_txn) * 100).round(2)
    txn_missing_df = pd.DataFrame({
        "Missing Count": txn_missing,
        "Missing %": txn_missing_pct
    })
    txn_missing_df = txn_missing_df[txn_missing_df["Missing Count"] > 0].sort_values(
        "Missing %", ascending=False
    )

    print_subheader("Transaction Table - Missing Values Summary")
    print(f"\n  Total columns: {train_txn.shape[1]}")
    print(f"  Columns with missing values: {len(txn_missing_df)}")
    print(f"  Columns with NO missing values: {train_txn.shape[1] - len(txn_missing_df)}")

    print(f"\n  {'Column':<20} {'Missing %':>10} {'Missing Count':>15}")
    print(f"  {'─'*20} {'─'*10} {'─'*15}")

    # Show top 30 by missing %
    for col, row in txn_missing_df.head(30).iterrows():
        bar = "█" * int(row["Missing %"] / 5)
        print(f"  {col:<20} {row['Missing %']:>9.1f}% {int(row['Missing Count']):>14,}  {bar}")

    if len(txn_missing_df) > 30:
        print(f"\n  ... and {len(txn_missing_df) - 30} more columns with missing values")

    # Identity table missing values
    id_missing = train_id.isnull().sum()
    id_missing_pct = (id_missing / len(train_id) * 100).round(2)
    id_missing_df = pd.DataFrame({
        "Missing Count": id_missing,
        "Missing %": id_missing_pct
    })
    id_missing_df = id_missing_df[id_missing_df["Missing Count"] > 0].sort_values(
        "Missing %", ascending=False
    )

    print_subheader("Identity Table - Missing Values Summary")
    print(f"\n  Total columns: {train_id.shape[1]}")
    print(f"  Columns with missing values: {len(id_missing_df)}")

    print(f"\n  {'Column':<20} {'Missing %':>10} {'Missing Count':>15}")
    print(f"  {'─'*20} {'─'*10} {'─'*15}")

    for col, row in id_missing_df.iterrows():
        bar = "█" * int(row["Missing %"] / 5)
        print(f"  {col:<20} {row['Missing %']:>9.1f}% {int(row['Missing Count']):>14,}  {bar}")


def question_4(train_txn):
    """Q4: What is the target column?"""
    print_header("Q4: WHAT IS THE TARGET COLUMN?")

    fraud_count = train_txn[TARGET].sum()
    total = len(train_txn)
    legit_count = total - fraud_count
    fraud_rate = fraud_count / total * 100

    print(f"""
  Target Column: '{TARGET}'
  Type: Binary (0 = Legitimate, 1 = Fraud)

  ┌────────────────────────────────────────────────────┐
  │  Class            │  Count       │  Percentage     │
  ├───────────────────┼──────────────┼─────────────────┤
  │  0 (Legitimate)   │  {legit_count:>10,}  │  {(100 - fraud_rate):>8.2f}%      │
  │  1 (Fraud)        │  {fraud_count:>10,}  │  {fraud_rate:>8.2f}%      │
  ├───────────────────┼──────────────┼─────────────────┤
  │  TOTAL            │  {total:>10,}  │  100.00%        │
  └───────────────────┴──────────────┴─────────────────┘

  ⚠️  Highly imbalanced dataset!
  Imbalance ratio: 1:{int(legit_count/fraud_count)} (Fraud:Legitimate)

  Strategy: Use XGBoost with scale_pos_weight = {legit_count/fraud_count:.1f}
    """)


def question_5(train_txn, train_id):
    """Q5: What data types are present?"""
    print_header("Q5: WHAT DATA TYPES ARE PRESENT?")

    # Transaction table
    txn_dtypes = train_txn.dtypes.value_counts()
    print_subheader("Transaction Table Data Types")
    print(f"\n  {'Data Type':<20} {'Count':>10}")
    print(f"  {'─'*20} {'─'*10}")
    for dtype, count in txn_dtypes.items():
        print(f"  {str(dtype):<20} {count:>10}")

    # Identity table
    id_dtypes = train_id.dtypes.value_counts()
    print_subheader("Identity Table Data Types")
    print(f"\n  {'Data Type':<20} {'Count':>10}")
    print(f"  {'─'*20} {'─'*10}")
    for dtype, count in id_dtypes.items():
        print(f"  {str(dtype):<20} {count:>10}")

    # Categorical columns
    txn_cat = train_txn.select_dtypes(include=["object"]).columns.tolist()
    id_cat = train_id.select_dtypes(include=["object"]).columns.tolist()

    print_subheader("Categorical (Object) Columns")
    print(f"\n  Transaction table ({len(txn_cat)} columns):")
    for col in txn_cat:
        nunique = train_txn[col].nunique()
        top = train_txn[col].value_counts().head(3).index.tolist()
        print(f"    {col:<20} {nunique:>6} unique  Top: {top}")

    print(f"\n  Identity table ({len(id_cat)} columns):")
    for col in id_cat:
        nunique = train_id[col].nunique()
        top = train_id[col].value_counts().head(3).index.tolist()
        print(f"    {col:<20} {nunique:>6} unique  Top: {top}")


def bonus_analysis(train_txn):
    """Additional analysis useful for the project."""
    print_header("BONUS: KEY STATISTICS FOR FRAUD DETECTION")

    print_subheader("Transaction Amount Distribution")
    amt = train_txn["TransactionAmt"]
    print(f"""
  Mean:    ${amt.mean():>12,.2f}
  Median:  ${amt.median():>12,.2f}
  Std:     ${amt.std():>12,.2f}
  Min:     ${amt.min():>12,.2f}
  Max:     ${amt.max():>12,.2f}
  95th %:  ${amt.quantile(0.95):>12,.2f}
  99th %:  ${amt.quantile(0.99):>12,.2f}
    """)

    # Fraud by amount
    print_subheader("Fraud Rate by Amount Range")
    bins = [0, 50, 100, 200, 500, 1000, 5000, 10000, float("inf")]
    labels = ["$0-50", "$50-100", "$100-200", "$200-500", "$500-1K", "$1K-5K", "$5K-10K", "$10K+"]
    train_txn["amt_bin"] = pd.cut(train_txn["TransactionAmt"], bins=bins, labels=labels)
    fraud_by_amt = train_txn.groupby("amt_bin", observed=False).agg(
        total=("isFraud", "count"),
        fraud=("isFraud", "sum")
    )
    fraud_by_amt["fraud_rate"] = (fraud_by_amt["fraud"] / fraud_by_amt["total"] * 100).round(2)

    print(f"\n  {'Amount Range':<15} {'Total':>10} {'Fraud':>8} {'Rate':>8}")
    print(f"  {'─'*15} {'─'*10} {'─'*8} {'─'*8}")
    for idx, row in fraud_by_amt.iterrows():
        bar = "█" * int(row["fraud_rate"])
        print(f"  {str(idx):<15} {int(row['total']):>10,} {int(row['fraud']):>8,} {row['fraud_rate']:>7.2f}%  {bar}")

    train_txn.drop("amt_bin", axis=1, inplace=True)

    # Fraud by ProductCD
    print_subheader("Fraud Rate by Product Code")
    fraud_by_prod = train_txn.groupby("ProductCD").agg(
        total=("isFraud", "count"),
        fraud=("isFraud", "sum")
    )
    fraud_by_prod["fraud_rate"] = (fraud_by_prod["fraud"] / fraud_by_prod["total"] * 100).round(2)

    print(f"\n  {'Product':<10} {'Total':>10} {'Fraud':>8} {'Rate':>8}")
    print(f"  {'─'*10} {'─'*10} {'─'*8} {'─'*8}")
    for idx, row in fraud_by_prod.iterrows():
        bar = "█" * int(row["fraud_rate"])
        print(f"  {str(idx):<10} {int(row['total']):>10,} {int(row['fraud']):>8,} {row['fraud_rate']:>7.2f}%  {bar}")

    # Fraud by card type
    if "card4" in train_txn.columns and "card6" in train_txn.columns:
        print_subheader("Fraud Rate by Card Type")
        fraud_by_card = train_txn.groupby("card4").agg(
            total=("isFraud", "count"),
            fraud=("isFraud", "sum")
        )
        fraud_by_card["fraud_rate"] = (fraud_by_card["fraud"] / fraud_by_card["total"] * 100).round(2)
        fraud_by_card = fraud_by_card.sort_values("fraud_rate", ascending=False)

        print(f"\n  {'Card Type':<15} {'Total':>10} {'Fraud':>8} {'Rate':>8}")
        print(f"  {'─'*15} {'─'*10} {'─'*8} {'─'*8}")
        for idx, row in fraud_by_card.iterrows():
            print(f"  {str(idx):<15} {int(row['total']):>10,} {int(row['fraud']):>8,} {row['fraud_rate']:>7.2f}%")

    # Memory usage
    print_subheader("Memory Usage")
    txn_mem = train_txn.memory_usage(deep=True).sum() / 1024**2
    print(f"\n  Train Transaction: {txn_mem:,.1f} MB")


def main():
    """Run the complete EDA report."""
    print("\n" + "+" + "=" * 68 + "+")
    print("|" + " IEEE-CIS FRAUD DETECTION - EXPLORATORY DATA ANALYSIS REPORT ".center(68) + "|")
    print("|" + " Adaptive Fraud Investigation Prioritization System ".center(68) + "|")
    print("+" + "=" * 68 + "+")

    # Load datasets
    train_txn, train_id, test_txn, test_id = load_datasets()

    # Answer all 5 questions
    question_1(train_txn, train_id, test_txn, test_id)
    question_2(train_txn, train_id)
    question_3(train_txn, train_id)
    question_4(train_txn)
    question_5(train_txn, train_id)

    # Bonus analysis
    bonus_analysis(train_txn)

    print_header("EDA REPORT COMPLETE")
    print("\n  All 5 questions answered. Ready for feature engineering.\n")


if __name__ == "__main__":
    main()
