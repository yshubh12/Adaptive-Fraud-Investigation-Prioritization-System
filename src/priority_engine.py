"""
Business Priority Engine for Fraud Investigation Prioritization.

The MAIN INNOVATION of this project.

Instead of ranking fraud cases purely by fraud score, we compute a
multi-factor Business Priority Score that considers:

  Priority Score =
      0.50 × Fraud Probability +
      0.20 × Estimated Financial Loss Score +
      0.10 × Merchant Risk Score +
      0.10 × Customer Value Score +
      0.05 × Velocity Score +
      0.05 × Device Risk Score

Priority Levels:
  90+   → ★★★★★ Critical  → Block Card
  75-90 → ★★★★  High      → Immediate Investigation
  55-75 → ★★★   Medium    → OTP Verification
  <55   → ★★    Low       → Approve
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    PRIORITY_WEIGHTS, PRIORITY_THRESHOLDS, PRIORITY_LABELS,
    PRIORITY_COLORS, RECOMMENDED_ACTIONS
)


def normalize_score(series: pd.Series, method: str = "minmax") -> pd.Series:
    """
    Normalize a series to 0-100 scale.
    
    Args:
        series: Input pandas Series
        method: 'minmax' or 'percentile'
    
    Returns:
        Normalized series (0-100)
    """
    if method == "minmax":
        s_min = series.min()
        s_max = series.max()
        if s_max - s_min > 0:
            return ((series - s_min) / (s_max - s_min) * 100).clip(0, 100)
        return pd.Series(50, index=series.index)
    elif method == "percentile":
        return series.rank(pct=True) * 100


def compute_fraud_probability_score(df: pd.DataFrame) -> pd.Series:
    """
    Normalize fraud probability to 0-100 scale.
    Already 0-1 from model output.
    """
    if "fraud_probability" in df.columns:
        return (df["fraud_probability"] * 100).clip(0, 100)
    return pd.Series(0, index=df.index)


def compute_financial_loss_score(df: pd.DataFrame) -> pd.Series:
    """
    Estimated Financial Loss = Amount × Fraud Probability
    Normalized to 0-100 scale.
    """
    if "fraud_probability" in df.columns:
        estimated_loss = df["TransactionAmt"] * df["fraud_probability"]
    else:
        estimated_loss = df["TransactionAmt"]

    df["estimated_financial_loss"] = estimated_loss
    return normalize_score(estimated_loss, method="percentile")


def compute_merchant_risk_score(df: pd.DataFrame) -> pd.Series:
    """
    Combined merchant risk from:
    - Merchant fraud rate (data-derived)
    - Merchant category risk (business rule)
    - Merchant volume risk (data-derived)
    """
    scores = []

    if "merchant_fraud_rate_smooth" in df.columns:
        scores.append(normalize_score(df["merchant_fraud_rate_smooth"]))
    if "merchant_category_risk" in df.columns:
        scores.append(df["merchant_category_risk"] * 100)
    if "merchant_volume_risk" in df.columns:
        scores.append(df["merchant_volume_risk"] * 100)

    if scores:
        return pd.concat(scores, axis=1).mean(axis=1).clip(0, 100)
    return pd.Series(50, index=df.index)


def compute_customer_value_score(df: pd.DataFrame) -> pd.Series:
    """
    Customer value score: higher value customers = higher priority.
    Combines CLV score and customer tier.
    
    Note: Higher customer value → HIGHER priority (protect valuable customers).
    """
    scores = []

    if "customer_clv_score" in df.columns:
        scores.append(df["customer_clv_score"])
    if "customer_tier_score" in df.columns:
        scores.append(df["customer_tier_score"] * 100)

    if scores:
        return pd.concat(scores, axis=1).mean(axis=1).clip(0, 100)
    return pd.Series(50, index=df.index)


def compute_velocity_score_final(df: pd.DataFrame) -> pd.Series:
    """
    Velocity risk score from transaction frequency analysis.
    """
    scores = []

    if "velocity_score" in df.columns:
        scores.append(df["velocity_score"] * 100)
    if "velocity_composite_norm" in df.columns:
        scores.append(df["velocity_composite_norm"] * 100)
    if "rapid_transaction_flag" in df.columns:
        scores.append(df["rapid_transaction_flag"] * 100)

    if scores:
        return pd.concat(scores, axis=1).mean(axis=1).clip(0, 100)
    return pd.Series(50, index=df.index)


def compute_device_risk_score(df: pd.DataFrame) -> pd.Series:
    """
    Device risk score (inverted trust: low trust = high risk).
    """
    scores = []

    if "device_trust_normalized" in df.columns:
        # Invert: low trust → high risk
        scores.append((1 - df["device_trust_normalized"]) * 100)
    if "browser_risk" in df.columns:
        scores.append(df["browser_risk"] * 100)
    if "device_anomaly" in df.columns:
        scores.append(df["device_anomaly"] * 100)

    if scores:
        return pd.concat(scores, axis=1).mean(axis=1).clip(0, 100)
    return pd.Series(50, index=df.index)


def compute_priority_scores(
    df: pd.DataFrame,
    weights: dict = None
) -> pd.DataFrame:
    """
    Compute the Business Priority Score for each transaction.
    
    This is the MAIN INNOVATION — multi-factor priority that
    goes beyond simple fraud probability ranking.
    
    Args:
        df: DataFrame with fraud predictions and engineered features
        weights: Priority weight overrides (for dashboard configurability)
    
    Returns:
        DataFrame with priority scores, labels, and recommended actions
    """
    if weights is None:
        weights = PRIORITY_WEIGHTS

    print("\n  Computing Business Priority Scores ...")
    print(f"    Weights: {weights}")

    # Compute individual component scores
    df["_score_fraud"] = compute_fraud_probability_score(df)
    df["_score_loss"] = compute_financial_loss_score(df)
    df["_score_merchant"] = compute_merchant_risk_score(df)
    df["_score_customer"] = compute_customer_value_score(df)
    df["_score_velocity"] = compute_velocity_score_final(df)
    df["_score_device"] = compute_device_risk_score(df)

    # ═══════════════════════════════════════════════════════
    # PRIORITY FORMULA
    # ═══════════════════════════════════════════════════════
    df["priority_score"] = (
        weights["fraud_probability"] * df["_score_fraud"] +
        weights["financial_loss_score"] * df["_score_loss"] +
        weights["merchant_risk_score"] * df["_score_merchant"] +
        weights["customer_value_score"] * df["_score_customer"] +
        weights["velocity_score"] * df["_score_velocity"] +
        weights["device_risk_score"] * df["_score_device"]
    ).clip(0, 100)

    # Assign priority level
    df["priority_level"] = "low"
    df.loc[df["priority_score"] >= PRIORITY_THRESHOLDS["medium"], "priority_level"] = "medium"
    df.loc[df["priority_score"] >= PRIORITY_THRESHOLDS["high"], "priority_level"] = "high"
    df.loc[df["priority_score"] >= PRIORITY_THRESHOLDS["critical"], "priority_level"] = "critical"

    # Assign display labels
    df["priority_label"] = df["priority_level"].map(PRIORITY_LABELS)
    df["priority_color"] = df["priority_level"].map(PRIORITY_COLORS)
    df["recommended_action"] = df["priority_level"].map(RECOMMENDED_ACTIONS)

    # Store component scores for dashboard transparency
    df["score_fraud_probability"] = df["_score_fraud"]
    df["score_financial_loss"] = df["_score_loss"]
    df["score_merchant_risk"] = df["_score_merchant"]
    df["score_customer_value"] = df["_score_customer"]
    df["score_velocity"] = df["_score_velocity"]
    df["score_device_risk"] = df["_score_device"]

    # Clean up temp columns
    temp_cols = [c for c in df.columns if c.startswith("_score_")]
    df.drop(columns=temp_cols, inplace=True)

    # Print summary
    print(f"\n  Priority Distribution:")
    priority_counts = df["priority_level"].value_counts()
    for level in ["critical", "high", "medium", "low"]:
        count = priority_counts.get(level, 0)
        pct = count / len(df) * 100
        label = PRIORITY_LABELS.get(level, level)
        print(f"    {label:<20} {count:>8,} ({pct:>5.1f}%)")

    return df


def get_priority_queue(df: pd.DataFrame, top_n: int = 100) -> pd.DataFrame:
    """
    Get the top N highest priority cases for investigation.
    
    Returns a clean DataFrame suitable for the analyst dashboard.
    """
    display_cols = [
        "TransactionID", "TransactionAmt", "fraud_probability",
        "priority_score", "priority_label", "recommended_action",
        "estimated_financial_loss", "customer_tier",
        "score_fraud_probability", "score_financial_loss",
        "score_merchant_risk", "score_customer_value",
        "score_velocity", "score_device_risk",
    ]

    # Only include columns that exist
    available_cols = [c for c in display_cols if c in df.columns]

    queue = (
        df[available_cols]
        .sort_values("priority_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    return queue


if __name__ == "__main__":
    import joblib
    from src.config import PROCESSED_DIR
    import os

    val_path = os.path.join(PROCESSED_DIR, "val_with_predictions.pkl")
    if os.path.exists(val_path):
        print("\n=== Priority Engine Test ===\n")
        df = pd.read_pickle(val_path)
        df = compute_priority_scores(df)
        queue = get_priority_queue(df, top_n=10)
        print("\n  Top 10 Priority Cases:")
        print(queue.to_string(index=False))
    else:
        print("Run model_training.py first to generate predictions.")
