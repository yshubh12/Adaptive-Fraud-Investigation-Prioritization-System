"""
Data Loader for IEEE-CIS Fraud Detection Dataset.

Handles:
  - Loading train/test transaction and identity CSVs
  - Merging on TransactionID (left join)
  - Memory optimization (downcasting numerics)
  - Time-based train/validation split using TransactionDT
"""

import pandas as pd
import numpy as np
import os
import gc
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    TRAIN_TRANSACTION, TRAIN_IDENTITY,
    TEST_TRANSACTION, TEST_IDENTITY,
    PROCESSED_DIR, TARGET
)


def reduce_memory(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Reduce memory usage by downcasting numeric types.
    
    This is essential for the IEEE-CIS dataset which has 434 columns.
    Typically reduces memory by 50-70%.
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024**2

    for col in df.columns:
        col_type = df[col].dtype

        if pd.api.types.is_numeric_dtype(col_type):
            c_min = df[col].min()
            c_max = df[col].max()

            if str(col_type).startswith("int"):
                if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min >= np.finfo(np.float32).min and c_max <= np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)

    end_mem = df.memory_usage(deep=True).sum() / 1024**2

    if verbose:
        print(f"    Memory: {start_mem:.1f} MB → {end_mem:.1f} MB "
              f"({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)")

    return df


def load_train_data(reduce_mem: bool = True) -> pd.DataFrame:
    """
    Load and merge training transaction + identity data.
    
    Returns:
        Merged DataFrame with all features and isFraud target.
    """
    print("  Loading train_transaction.csv ...")
    train_txn = pd.read_csv(TRAIN_TRANSACTION)
    print(f"    Shape: {train_txn.shape}")

    print("  Loading train_identity.csv ...")
    train_id = pd.read_csv(TRAIN_IDENTITY)
    print(f"    Shape: {train_id.shape}")

    print("  Merging on TransactionID (left join) ...")
    train = train_txn.merge(train_id, on="TransactionID", how="left")
    print(f"    Merged shape: {train.shape}")
    print(f"    Transactions with identity: {train_id.shape[0]:,} / {train_txn.shape[0]:,} "
          f"({train_id.shape[0]/train_txn.shape[0]*100:.1f}%)")

    del train_txn, train_id
    gc.collect()

    if reduce_mem:
        print("  Optimizing memory ...")
        train = reduce_memory(train)

    return train


def load_test_data(reduce_mem: bool = True) -> pd.DataFrame:
    """
    Load and merge test transaction + identity data.
    
    Returns:
        Merged DataFrame (no isFraud column).
    """
    print("  Loading test_transaction.csv ...")
    test_txn = pd.read_csv(TEST_TRANSACTION)
    print(f"    Shape: {test_txn.shape}")

    print("  Loading test_identity.csv ...")
    test_id = pd.read_csv(TEST_IDENTITY)
    print(f"    Shape: {test_id.shape}")

    print("  Merging on TransactionID (left join) ...")
    test = test_txn.merge(test_id, on="TransactionID", how="left")
    print(f"    Merged shape: {test.shape}")

    del test_txn, test_id
    gc.collect()

    if reduce_mem:
        print("  Optimizing memory ...")
        test = reduce_memory(test)

    return test


def time_based_split(df: pd.DataFrame, split_ratio: float = 0.8):
    """
    Split data by time using TransactionDT for realistic evaluation.
    
    In production fraud systems, we always train on past data and
    validate on future data. Random splits would leak future info.
    
    Args:
        df: Merged training DataFrame
        split_ratio: Fraction of data for training (by time)
    
    Returns:
        (train_df, val_df)
    """
    df = df.sort_values("TransactionDT").reset_index(drop=True)

    split_idx = int(len(df) * split_ratio)
    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()

    print(f"  Time-based split:")
    print(f"    Train: {len(train_df):,} rows ({train_df[TARGET].mean()*100:.2f}% fraud)")
    print(f"    Val:   {len(val_df):,} rows ({val_df[TARGET].mean()*100:.2f}% fraud)")
    print(f"    Train TransactionDT range: {train_df['TransactionDT'].min()} - {train_df['TransactionDT'].max()}")
    print(f"    Val   TransactionDT range: {val_df['TransactionDT'].min()} - {val_df['TransactionDT'].max()}")

    return train_df, val_df


def get_feature_target_split(df: pd.DataFrame, feature_cols: list = None):
    """
    Split DataFrame into features (X) and target (y).
    
    Args:
        df: DataFrame with features and target
        feature_cols: List of feature columns to use. If None, use all except target + ID.
    
    Returns:
        (X, y)
    """
    exclude_cols = [TARGET, "TransactionID", "TransactionDT"]

    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols]
    y = df[TARGET]

    return X, y


if __name__ == "__main__":
    print("\n=== Data Loader Test ===\n")
    train = load_train_data()
    print(f"\nFinal training data: {train.shape}")
    print(f"Target distribution:\n{train[TARGET].value_counts()}")

    train_split, val_split = time_based_split(train)
    print("\nData loading complete!")
