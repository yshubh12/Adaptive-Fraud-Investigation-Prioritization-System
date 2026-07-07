"""
XGBoost Model Training for Fraud Detection.

Handles:
  - Training XGBoost with class imbalance handling (scale_pos_weight)
  - Feature selection and preparation
  - Cross-validation and evaluation
  - Model serialization
  - Performance metrics: AUC-ROC, PR-AUC, F1, Confusion Matrix
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
    classification_report, precision_recall_curve, roc_curve
)
import joblib
import os
import sys
import gc
import io
import time
import warnings
warnings.filterwarnings("ignore")

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from src.config import (
    TARGET, XGBOOST_PARAMS, MODEL_PATH,
    ENCODERS_PATH, FEATURE_LIST_PATH, MODELS_DIR, PROCESSED_DIR
)
from src.data_loader import load_train_data, time_based_split
from src.feature_engineering import (
    engineer_features, get_model_features, prepare_categorical_features
)


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list,
) -> tuple:
    """
    Train XGBoost model with class imbalance handling.
    
    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame  
        feature_cols: List of feature column names
    
    Returns:
        (model, metrics_dict)
    """
    print("\n" + "=" * 60)
    print("  XGBOOST MODEL TRAINING")
    print("=" * 60)

    # Prepare data
    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET].values
    X_val = val_df[feature_cols].values
    y_val = val_df[TARGET].values

    print(f"\n  Training set: {X_train.shape[0]:,} samples, {X_train.shape[1]} features")
    print(f"  Validation set: {X_val.shape[0]:,} samples")
    print(f"  Train fraud rate: {y_train.mean()*100:.2f}%")
    print(f"  Val fraud rate: {y_val.mean()*100:.2f}%")

    # Calculate scale_pos_weight for class imbalance
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / n_pos
    print(f"  Scale pos weight: {scale_pos_weight:.1f}")

    # Update params with scale_pos_weight
    params = XGBOOST_PARAMS.copy()
    params["scale_pos_weight"] = scale_pos_weight

    # Train model
    print("\n  Training XGBoost ...")
    model = xgb.XGBClassifier(**params)

    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=50,
    )

    # Predictions
    print("\n  Evaluating ...")
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    # Metrics
    metrics = compute_metrics(y_val, y_pred, y_pred_proba)
    print_metrics(metrics)

    return model, metrics, y_pred_proba


def compute_metrics(y_true, y_pred, y_pred_proba) -> dict:
    """Compute all evaluation metrics."""
    metrics = {
        "auc_roc": roc_auc_score(y_true, y_pred_proba),
        "auc_pr": average_precision_score(y_true, y_pred_proba),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred),
    }

    # ROC curve data
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred_proba)
    metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

    # PR curve data
    precision_vals, recall_vals, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
    metrics["pr_curve"] = {
        "precision": precision_vals.tolist(),
        "recall": recall_vals.tolist()
    }

    return metrics


def print_metrics(metrics: dict):
    """Print evaluation metrics in a formatted table."""
    print(f"""
  +------------------------------------------+
  |  EVALUATION METRICS                      |
  +------------------------------------------+
  |  AUC-ROC:    {metrics['auc_roc']:.4f}                       |
  |  AUC-PR:     {metrics['auc_pr']:.4f}                       |
  |  F1 Score:   {metrics['f1']:.4f}                       |
  |  Precision:  {metrics['precision']:.4f}                       |
  |  Recall:     {metrics['recall']:.4f}                       |
  +------------------------------------------+

  Confusion Matrix:
    {metrics['confusion_matrix'][0]}
    {metrics['confusion_matrix'][1]}

  {metrics['classification_report']}
    """)


def get_feature_importance(model, feature_cols: list) -> pd.DataFrame:
    """Get sorted feature importance from trained model."""
    importance = model.feature_importances_
    fi_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importance
    }).sort_values("importance", ascending=False)

    return fi_df


def save_model(model, feature_cols: list, encoders: dict = None):
    """Save trained model and artifacts."""
    print("\n  Saving model artifacts ...")

    joblib.dump(model, MODEL_PATH)
    print(f"    Model → {MODEL_PATH}")

    joblib.dump(feature_cols, FEATURE_LIST_PATH)
    print(f"    Features → {FEATURE_LIST_PATH}")

    if encoders:
        joblib.dump(encoders, ENCODERS_PATH)
        print(f"    Encoders → {ENCODERS_PATH}")

    print("  ✓ Model artifacts saved!")


def load_model():
    """Load saved model and artifacts."""
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEATURE_LIST_PATH)

    encoders = None
    if os.path.exists(ENCODERS_PATH):
        encoders = joblib.load(ENCODERS_PATH)

    return model, feature_cols, encoders


def run_training_pipeline():
    """
    Execute the complete training pipeline:
    1. Load data
    2. Engineer features
    3. Prepare categorical features
    4. Time-based split
    5. Train model
    6. Evaluate
    7. Save
    """
    print("\n" + "+" + "=" * 58 + "+")
    print("|" + " FRAUD DETECTION MODEL TRAINING PIPELINE ".center(58) + "|")
    print("+" + "=" * 58 + "+")
    
    total_start_time = time.time()
    checkpoint_path = os.path.join(PROCESSED_DIR, "train_features_checkpoint.pkl")
    encoders_checkpoint_path = os.path.join(PROCESSED_DIR, "encoders_checkpoint.pkl")

    if os.path.exists(checkpoint_path) and os.path.exists(encoders_checkpoint_path):
        print(f"\n[INFO] Found existing checkpoint at {checkpoint_path}")
        print("Skipping Steps 1-3 and loading pre-engineered features...")
        step_start = time.time()
        train_full = pd.read_pickle(checkpoint_path)
        encoders = joblib.load(encoders_checkpoint_path)
        print(f"  ✓ Loaded checkpoint in {time.time() - step_start:.1f} seconds")
    else:
        # Step 1: Load data
        print("\n[Step 1/7] Loading data ...")
        step_start = time.time()
        train_full = load_train_data()
        print(f"  ✓ Data loaded in {time.time() - step_start:.1f} seconds")

        # Step 2: Engineer features
        print("\n[Step 2/7] Engineering features (this may take a few minutes)...")
        step_start = time.time()
        train_full = engineer_features(train_full, is_train=True)
        print(f"  ✓ Features engineered in {time.time() - step_start:.1f} seconds")

        # Step 3: Prepare categorical features
        print("\n[Step 3/7] Encoding categorical features ...")
        step_start = time.time()
        train_full, encoders = prepare_categorical_features(train_full)
        print(f"  ✓ Encoding completed in {time.time() - step_start:.1f} seconds")
        
        # Save checkpoint
        print("\n[Checkpoint] Saving engineered features to disk to save time on future runs...")
        step_start = time.time()
        train_full.to_pickle(checkpoint_path)
        joblib.dump(encoders, encoders_checkpoint_path)
        print(f"  ✓ Checkpoint saved in {time.time() - step_start:.1f} seconds")

    # Step 4: Time-based split
    print("\n[Step 4/7] Time-based train/validation split ...")
    step_start = time.time()
    train_df, val_df = time_based_split(train_full)
    del train_full
    gc.collect()
    print(f"  ✓ Data split in {time.time() - step_start:.1f} seconds")

    # Step 5: Get feature columns
    print("\n[Step 5/7] Selecting features and handling missing values ...")
    step_start = time.time()
    feature_cols = get_model_features(train_df)
    print(f"  Using {len(feature_cols)} features")

    # Handle any remaining NaN/inf
    for col in feature_cols:
        train_df[col] = train_df[col].replace([np.inf, -np.inf], np.nan)
        val_df[col] = val_df[col].replace([np.inf, -np.inf], np.nan)
        median_val = train_df[col].median()
        train_df[col] = train_df[col].fillna(median_val)
        val_df[col] = val_df[col].fillna(median_val)
    print(f"  ✓ Missing values handled in {time.time() - step_start:.1f} seconds")

    # Step 6: Train model
    print("\n[Step 6/7] Training model (Watch XGBoost progress below)...")
    step_start = time.time()
    model, metrics, val_predictions = train_model(train_df, val_df, feature_cols)
    print(f"  ✓ Model trained and evaluated in {time.time() - step_start:.1f} seconds")

    # Feature importance
    fi_df = get_feature_importance(model, feature_cols)
    print("\n  Top 20 Features by Importance:")
    print(f"  {'Feature':<35} {'Importance':>10}")
    print(f"  {'-'*35} {'-'*10}")
    for _, row in fi_df.head(20).iterrows():
        bar = "█" * int(row["importance"] * 200)
        print(f"  {row['feature']:<35} {row['importance']:>10.4f}  {bar}")

    # Step 7: Save
    print("\n[Step 7/7] Saving model ...")
    step_start = time.time()
    save_model(model, feature_cols, encoders)

    # Save metrics and feature importance
    metrics_save = {k: v for k, v in metrics.items()
                    if k not in ["roc_curve", "pr_curve", "classification_report", "confusion_matrix"]}
    joblib.dump(metrics, os.path.join(MODELS_DIR, "metrics.pkl"))
    fi_df.to_csv(os.path.join(MODELS_DIR, "feature_importance.csv"), index=False)

    # Save validation predictions for dashboard
    print("  Saving validation predictions for the dashboard...")
    val_df["fraud_probability"] = val_predictions
    val_df.to_pickle(os.path.join(PROCESSED_DIR, "val_with_predictions.pkl"))
    print(f"  ✓ Save operations completed in {time.time() - step_start:.1f} seconds")

    print("\n" + "=" * 60)
    print("  ✓ TRAINING PIPELINE COMPLETE!")
    print(f"  Total time taken: {(time.time() - total_start_time)/60:.1f} minutes")
    print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"  AUC-PR:  {metrics['auc_pr']:.4f}")
    print("=" * 60)

    return model, metrics, feature_cols


if __name__ == "__main__":
    run_training_pipeline()
