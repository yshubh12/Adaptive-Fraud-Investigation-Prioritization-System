"""
Feature Engineering for Adaptive Fraud Investigation Prioritization System.

Implements all 11 feature categories across the 3-tier enterprise architecture:

  Tier 1 - Data-Derived:
    1. Customer Risk Features
    2. Merchant Features  
    3. Velocity Features
    4. Geographic Features
    5. Time Features
    6. Behavioral Features

  Tier 2 - Business-Rule:
    7. Device Features (trust scores)
    8. Business Impact Features
    
  Tier 3 - ML-Generated:
    9. Fraud Prediction (from model_training.py)
    10. Explainability (from explainability.py)
    11. Priority Engine (from priority_engine.py)
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    TARGET, TRUST_PENALTIES, INITIAL_TRUST_SCORE,
    CUSTOMER_TIERS, DEVICE_TRUST, BROWSER_RISK,
    MERCHANT_CATEGORY_RISK, VELOCITY_THRESHOLDS,
    NIGHT_HOURS, FRAUD_SEVERITY, INVESTIGATION_COST
)


# ============================================================================
# 1. CUSTOMER RISK FEATURES (Tier 1: Data-Derived)
# ============================================================================

def create_customer_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create customer risk features:
    - CLV Score (Customer Lifetime Value for fraud teams)
    - Average Transaction Amount per customer
    - Spending Deviation
    - Transaction Frequency
    - High Amount Flag
    """
    print("  [1/8] Customer Risk Features ...")

    # Use card1 as customer proxy (most common approach for IEEE-CIS)
    customer_col = "card1"

    # --- Customer Lifetime Value (CLV) Score ---
    # CLV = Total Spend × Account Age × Tx Frequency (normalized 0-100)
    customer_stats = df.groupby(customer_col).agg(
        customer_total_spend=("TransactionAmt", "sum"),
        customer_tx_count=("TransactionAmt", "count"),
        customer_avg_amt=("TransactionAmt", "mean"),
        customer_std_amt=("TransactionAmt", "std"),
        customer_max_amt=("TransactionAmt", "max"),
        customer_min_amt=("TransactionAmt", "min"),
        customer_first_dt=("TransactionDT", "min"),
        customer_last_dt=("TransactionDT", "max"),
    ).reset_index()

    # Account age (time span in seconds)
    customer_stats["customer_tenure"] = (
        customer_stats["customer_last_dt"] - customer_stats["customer_first_dt"]
    )
    # Normalize tenure to 0-1
    tenure_max = customer_stats["customer_tenure"].max()
    if tenure_max > 0:
        customer_stats["customer_tenure_norm"] = customer_stats["customer_tenure"] / tenure_max
    else:
        customer_stats["customer_tenure_norm"] = 0

    # CLV Score: combine spend, tenure, frequency → normalize 0-100
    customer_stats["clv_raw"] = (
        np.log1p(customer_stats["customer_total_spend"]) *
        (1 + customer_stats["customer_tenure_norm"]) *
        np.log1p(customer_stats["customer_tx_count"])
    )
    clv_max = customer_stats["clv_raw"].max()
    if clv_max > 0:
        customer_stats["customer_clv_score"] = (
            customer_stats["clv_raw"] / clv_max * 100
        ).clip(0, 100)
    else:
        customer_stats["customer_clv_score"] = 0

    # Fill std with 0 for single-transaction customers
    customer_stats["customer_std_amt"] = customer_stats["customer_std_amt"].fillna(0)

    # Merge back
    merge_cols = [
        customer_col, "customer_total_spend", "customer_tx_count",
        "customer_avg_amt", "customer_std_amt", "customer_max_amt",
        "customer_min_amt", "customer_tenure", "customer_clv_score"
    ]
    df = df.merge(customer_stats[merge_cols], on=customer_col, how="left")

    # --- Spending Deviation ---
    # Current Amount / Average Amount (e.g., 15× = very suspicious)
    df["spending_deviation"] = (
        df["TransactionAmt"] / df["customer_avg_amt"].clip(lower=0.01)
    )

    # --- High Amount Flag ---
    # 1 if amount > 95th percentile
    p95 = df["TransactionAmt"].quantile(0.95)
    df["high_amount_flag"] = (df["TransactionAmt"] > p95).astype(np.int8)

    # --- Log Amount ---
    df["amt_log"] = np.log1p(df["TransactionAmt"])

    # --- Amount Z-Score (also belongs to behavioral) ---
    amt_mean = df["TransactionAmt"].mean()
    amt_std = df["TransactionAmt"].std()
    df["amt_zscore"] = (df["TransactionAmt"] - amt_mean) / (amt_std + 1e-8)

    # --- Amount to Customer Average Ratio ---
    df["amt_to_avg_ratio"] = (
        df["TransactionAmt"] / df["customer_avg_amt"].clip(lower=0.01)
    )

    return df


# ============================================================================
# 2. MERCHANT FEATURES (Tier 1: Data-Derived + Tier 2: Business-Rule)
# ============================================================================

def create_merchant_features(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Create merchant features:
    - Merchant Fraud Rate (data-derived, only on training)
    - Merchant Volume
    - Merchant Category Risk (business rule)
    """
    print("  [2/8] Merchant Features ...")

    # Use ProductCD + card4 + addr1 as merchant proxy
    # (IEEE-CIS doesn't have explicit merchant ID)
    df["merchant_proxy"] = (
        df["ProductCD"].astype(str) + "_" +
        df["card4"].astype(str) + "_" +
        df["addr1"].astype(str)
    )

    if is_train and TARGET in df.columns:
        # --- Merchant Fraud Rate (Data-Derived) ---
        merchant_stats = df.groupby("merchant_proxy").agg(
            merchant_total_tx=("TransactionAmt", "count"),
            merchant_fraud_count=(TARGET, "sum"),
            merchant_avg_amt=("TransactionAmt", "mean"),
            merchant_total_amt=("TransactionAmt", "sum"),
        ).reset_index()

        merchant_stats["merchant_fraud_rate"] = (
            merchant_stats["merchant_fraud_count"] /
            merchant_stats["merchant_total_tx"].clip(lower=1)
        )

        # Smooth merchant fraud rate (laplace smoothing to avoid 0/1 extremes)
        global_fraud_rate = df[TARGET].mean()
        alpha = 10  # smoothing factor
        merchant_stats["merchant_fraud_rate_smooth"] = (
            (merchant_stats["merchant_fraud_count"] + alpha * global_fraud_rate) /
            (merchant_stats["merchant_total_tx"] + alpha)
        )

        df = df.merge(
            merchant_stats[["merchant_proxy", "merchant_total_tx",
                            "merchant_fraud_rate", "merchant_fraud_rate_smooth",
                            "merchant_avg_amt"]],
            on="merchant_proxy", how="left"
        )

        # Save merchant stats for inference/validation use
        import os, joblib
        from src.config import MODELS_DIR
        stats_path = os.path.join(MODELS_DIR, "merchant_stats.pkl")
        merchant_stats.to_pickle(stats_path)
        global_avg_path = os.path.join(MODELS_DIR, "global_fraud_rate.pkl")
        joblib.dump(global_fraud_rate, global_avg_path)
        print(f"    Saved merchant stats ({len(merchant_stats)} merchants) to {stats_path}")
    else:
        # For test/validation data, load saved training stats
        import os
        from src.config import MODELS_DIR
        stats_path = os.path.join(MODELS_DIR, "merchant_stats.pkl")
        if os.path.exists(stats_path):
            import joblib
            merchant_stats = joblib.load(stats_path)
            df = df.merge(
                merchant_stats[["merchant_proxy", "merchant_total_tx",
                                "merchant_fraud_rate", "merchant_fraud_rate_smooth",
                                "merchant_avg_amt"]],
                on="merchant_proxy", how="left"
            )
            # Fill missing merchants with global averages from training
            global_avg_path = os.path.join(MODELS_DIR, "global_fraud_rate.pkl")
            if os.path.exists(global_avg_path):
                global_rate = joblib.load(global_avg_path)
            else:
                global_rate = 0.035  # default fallback
            df["merchant_total_tx"] = df["merchant_total_tx"].fillna(1)
            df["merchant_fraud_rate"] = df["merchant_fraud_rate"].fillna(global_rate)
            df["merchant_fraud_rate_smooth"] = df["merchant_fraud_rate_smooth"].fillna(global_rate)
            df["merchant_avg_amt"] = df["merchant_avg_amt"].fillna(df["TransactionAmt"].median())
        else:
            # No saved stats available, use reasonable defaults
            df["merchant_total_tx"] = 1
            df["merchant_fraud_rate"] = 0.035
            df["merchant_fraud_rate_smooth"] = 0.035
            df["merchant_avg_amt"] = df["TransactionAmt"].median()

    # --- Merchant Volume Risk (Data-Derived) ---
    # Smaller merchants are riskier
    tx_median = df["merchant_total_tx"].median()
    if tx_median > 0:
        df["merchant_volume_risk"] = 1 - (
            df["merchant_total_tx"] / df["merchant_total_tx"].max()
        ).clip(0, 1)
    else:
        df["merchant_volume_risk"] = 0.5

    # --- Merchant Category Risk (Business Rule) ---
    df["merchant_category_risk"] = df["ProductCD"].map(MERCHANT_CATEGORY_RISK).fillna(0.5)

    return df


# ============================================================================
# 3. DEVICE FEATURES (Tier 2: Business-Rule)
# ============================================================================

def create_device_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create device-related features:
    - Device Trust Score (business rule)
    - Browser Risk (business rule)
    - Device Change Count (data-derived)
    """
    print("  [3/8] Device Features ...")

    # --- Device Trust Score ---
    # Known = 100, New = 40, Shared = 20
    # Use DeviceType and DeviceInfo to determine trust
    df["has_device_info"] = df["DeviceInfo"].notna().astype(np.int8)

    # Device type scoring
    df["device_trust_score"] = DEVICE_TRUST["new"]  # Default: new device
    df.loc[df["DeviceInfo"].notna(), "device_trust_score"] = DEVICE_TRUST["known"]
    df.loc[df["DeviceInfo"].isna() & df["DeviceType"].isna(), "device_trust_score"] = DEVICE_TRUST["shared"]

    # Normalize to 0-1
    df["device_trust_normalized"] = df["device_trust_score"] / 100.0

    # --- Browser Risk ---
    if "id_31" in df.columns:
        df["browser_clean"] = df["id_31"].astype(str).str.lower().str.split().str[0]
        df["browser_risk"] = df["browser_clean"].map(
            lambda x: next(
                (v for k, v in BROWSER_RISK.items() if k in str(x)),
                BROWSER_RISK["other"]
            )
        )
        df.drop("browser_clean", axis=1, inplace=True)
    else:
        df["browser_risk"] = BROWSER_RISK["unknown"]

    # --- Device Change Indicator ---
    # If DeviceInfo is null but DeviceType exists → potential device masking
    df["device_anomaly"] = (
        (df["DeviceInfo"].isna()) & (df["DeviceType"].notna())
    ).astype(np.int8)

    # --- Device Change Count (per customer) ---
    customer_col = "card1"
    if "DeviceInfo" in df.columns:
        device_counts = df.groupby(customer_col)["DeviceInfo"].nunique().reset_index()
        device_counts.columns = [customer_col, "device_change_count"]
        df = df.merge(device_counts, on=customer_col, how="left")
        df["device_change_count"] = df["device_change_count"].fillna(1)
    else:
        df["device_change_count"] = 1

    return df


# ============================================================================
# 4. VELOCITY FEATURES (Tier 1: Data-Derived)
# ============================================================================

def create_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create velocity features:
    - Transactions per time window (using C-features as proxies)
    - Time since last transaction
    - Velocity Score
    
    Note: IEEE-CIS C-features are counting features that represent
    velocity-like measures (e.g., addresses per card).
    """
    print("  [4/8] Velocity Features ...")

    customer_col = "card1"

    # --- Time Since Last Transaction ---
    # D1 represents days since a reference point for the customer
    if "D1" in df.columns:
        df["time_since_last_tx"] = df["D1"]
        # Very small D1 = rapid transactions = card testing
        df["rapid_transaction_flag"] = (df["D1"] < 1).astype(np.int8)
    else:
        df["time_since_last_tx"] = np.nan
        df["rapid_transaction_flag"] = 0

    # --- C-features as velocity proxies ---
    # C1 = count of addresses associated with card
    # C2 = count of similar transactions
    # These are already velocity indicators from Vesta
    c_features = [f"C{i}" for i in range(1, 15) if f"C{i}" in df.columns]

    # Create velocity composite: sum of all C-features (normalized)
    if c_features:
        df["velocity_composite"] = df[c_features].sum(axis=1)
        v_max = df["velocity_composite"].max()
        if v_max > 0:
            df["velocity_composite_norm"] = df["velocity_composite"] / v_max
        else:
            df["velocity_composite_norm"] = 0

        # C1 (addresses per card) — high = suspicious
        if "C1" in df.columns:
            df["c1_risk"] = (df["C1"] > df["C1"].quantile(0.95)).astype(np.int8)

        # C13 (similar measure) — high = suspicious
        if "C13" in df.columns:
            df["c13_risk"] = (df["C13"] > df["C13"].quantile(0.95)).astype(np.int8)

    # --- Transaction Count per Customer (proxy for daily velocity) ---
    tx_counts = df.groupby(customer_col)["TransactionAmt"].count().reset_index()
    tx_counts.columns = [customer_col, "customer_tx_frequency"]
    df = df.merge(tx_counts, on=customer_col, how="left")

    # --- Velocity Score (Business Rule overlay) ---
    # Based on customer_tx_frequency thresholds
    df["velocity_score"] = 0.0
    df.loc[df["customer_tx_frequency"] <= VELOCITY_THRESHOLDS["normal"], "velocity_score"] = 0.2
    df.loc[
        (df["customer_tx_frequency"] > VELOCITY_THRESHOLDS["normal"]) &
        (df["customer_tx_frequency"] <= VELOCITY_THRESHOLDS["medium"]),
        "velocity_score"
    ] = 0.5
    df.loc[df["customer_tx_frequency"] > VELOCITY_THRESHOLDS["medium"], "velocity_score"] = 0.9

    # --- Amount Velocity (total spend in window) ---
    customer_spend = df.groupby(customer_col)["TransactionAmt"].sum().reset_index()
    customer_spend.columns = [customer_col, "customer_window_spend"]
    df = df.merge(customer_spend, on=customer_col, how="left")

    return df


# ============================================================================
# 5. GEOGRAPHIC FEATURES (Tier 1: Data-Derived)
# ============================================================================

def create_geographic_features(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Create geographic features:
    - Address mismatch (billing vs shipping)
    - Country change flag
    - Distance anomaly
    - Region risk score
    """
    print("  [5/8] Geographic Features ...")

    # --- Address Mismatch ---
    if "addr1" in df.columns and "addr2" in df.columns:
        # addr1 = billing region, addr2 = billing country
        # Missing address is suspicious
        df["addr1_missing"] = df["addr1"].isna().astype(np.int8)
        df["addr2_missing"] = df["addr2"].isna().astype(np.int8)
        df["both_addr_missing"] = (
            (df["addr1"].isna()) & (df["addr2"].isna())
        ).astype(np.int8)

    # --- Country Anomaly ---
    # If addr2 differs from the most common addr2 for this card → suspicious
    customer_col = "card1"
    if "addr2" in df.columns:
        # Most common country for each customer
        mode_country = df.groupby(customer_col)["addr2"].agg(
            lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan
        ).reset_index()
        mode_country.columns = [customer_col, "customer_usual_country"]
        df = df.merge(mode_country, on=customer_col, how="left")

        df["country_change_flag"] = (
            df["addr2"] != df["customer_usual_country"]
        ).astype(np.int8)
        df.drop("customer_usual_country", axis=1, inplace=True)
    else:
        df["country_change_flag"] = 0

    # --- Distance Features ---
    if "dist1" in df.columns:
        df["dist1_missing"] = df["dist1"].isna().astype(np.int8)
        # High distance = potential impossible travel
        dist_p95 = df["dist1"].quantile(0.95)
        df["high_distance_flag"] = (df["dist1"] > dist_p95).astype(np.int8)
        # Log distance
        df["dist1_log"] = np.log1p(df["dist1"].fillna(0))
    else:
        df["dist1_missing"] = 1
        df["high_distance_flag"] = 0
        df["dist1_log"] = 0

    if "dist2" in df.columns:
        df["dist2_missing"] = df["dist2"].isna().astype(np.int8)
        df["dist2_log"] = np.log1p(df["dist2"].fillna(0))

    # --- Email Domain Geographic Risk ---
    # Different purchaser and recipient email domains could indicate cross-region
    if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
        df["email_domain_mismatch"] = (
            df["P_emaildomain"] != df["R_emaildomain"]
        ).astype(np.int8)
        df["email_missing"] = (
            df["P_emaildomain"].isna() | df["R_emaildomain"].isna()
        ).astype(np.int8)

    # --- Region Risk Score (from addr2 fraud rate) ---
    if is_train and TARGET in df.columns and "addr2" in df.columns:
        region_fraud = df.groupby("addr2")[TARGET].mean().reset_index()
        region_fraud.columns = ["addr2", "region_fraud_rate"]
        df = df.merge(region_fraud, on="addr2", how="left")
        df["region_fraud_rate"] = df["region_fraud_rate"].fillna(df[TARGET].mean())
        # Save for inference
        import os, joblib
        from src.config import MODELS_DIR
        region_fraud.to_pickle(os.path.join(MODELS_DIR, "region_fraud_stats.pkl"))
    elif "addr2" in df.columns:
        import os, joblib
        from src.config import MODELS_DIR
        region_path = os.path.join(MODELS_DIR, "region_fraud_stats.pkl")
        if os.path.exists(region_path):
            region_fraud = pd.read_pickle(region_path)
            df = df.merge(region_fraud, on="addr2", how="left")
            df["region_fraud_rate"] = df["region_fraud_rate"].fillna(0.035)
        else:
            df["region_fraud_rate"] = 0.035
    else:
        df["region_fraud_rate"] = 0.035

    return df


# ============================================================================
# 6. TIME FEATURES (Tier 1: Data-Derived)
# ============================================================================

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create time-based features:
    - Hour of day, day of week
    - Night transaction flag
    - Weekend flag
    - Time since last transaction
    """
    print("  [6/8] Time Features ...")

    # TransactionDT is a timedelta from a reference datetime
    # We can extract relative time features

    # --- Hour of Day ---
    # TransactionDT is in seconds; extract hour
    START_DATE = "2017-12-01"
    df["transaction_datetime"] = pd.to_datetime(START_DATE) + pd.to_timedelta(
        df["TransactionDT"], unit="s"
    )
    df["tx_hour"] = df["transaction_datetime"].dt.hour
    df["tx_dayofweek"] = df["transaction_datetime"].dt.dayofweek
    df["tx_day"] = df["transaction_datetime"].dt.day
    df["tx_month"] = df["transaction_datetime"].dt.month

    # --- Night Transaction Flag ---
    night_start, night_end = NIGHT_HOURS
    df["is_night_transaction"] = (
        (df["tx_hour"] >= night_start) | (df["tx_hour"] < night_end)
    ).astype(np.int8)

    # --- Weekend Transaction ---
    df["is_weekend"] = (df["tx_dayofweek"] >= 5).astype(np.int8)

    # --- Time Since Last Transaction (per customer) ---
    customer_col = "card1"
    df = df.sort_values("TransactionDT")
    df["time_since_prev_tx"] = df.groupby(customer_col)["TransactionDT"].diff()
    df["time_since_prev_tx"] = df["time_since_prev_tx"].fillna(-1)

    # Very short interval → card testing
    df["card_testing_flag"] = (
        (df["time_since_prev_tx"] > 0) & (df["time_since_prev_tx"] < 600)
    ).astype(np.int8)  # Less than 10 minutes

    # Drop the datetime column (not needed for model)
    df.drop("transaction_datetime", axis=1, inplace=True)

    return df


# ============================================================================
# 7. BEHAVIORAL FEATURES (Tier 1: Data-Derived)
# ============================================================================

def create_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create behavioral features:
    - Amount Z-Score (per customer)
    - Purchase Pattern Score
    - Category Change detection
    """
    print("  [7/8] Behavioral Features ...")

    customer_col = "card1"

    # --- Per-Customer Amount Z-Score ---
    # (Current - Customer Mean) / Customer Std
    df["customer_amt_zscore"] = (
        (df["TransactionAmt"] - df["customer_avg_amt"]) /
        df["customer_std_amt"].clip(lower=0.01)
    )

    # --- Purchase Pattern Score ---
    # How different is this transaction from the customer's usual behavior?
    # Combine spending deviation, amount z-score, and product change
    if "customer_avg_amt" in df.columns:
        df["purchase_pattern_score"] = (
            np.abs(df["customer_amt_zscore"]).clip(0, 10) / 10
        )
    else:
        df["purchase_pattern_score"] = 0

    # --- Category Change ---
    # If current ProductCD differs from customer's most common ProductCD
    if "ProductCD" in df.columns:
        mode_product = df.groupby(customer_col)["ProductCD"].agg(
            lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "unknown"
        ).reset_index()
        mode_product.columns = [customer_col, "customer_usual_product"]
        df = df.merge(mode_product, on=customer_col, how="left")

        df["category_change_flag"] = (
            df["ProductCD"] != df["customer_usual_product"]
        ).astype(np.int8)
        df.drop("customer_usual_product", axis=1, inplace=True)
    else:
        df["category_change_flag"] = 0

    # --- Email Match Features ---
    # M1-M9 are match features (e.g., name matches, address matches)
    m_features = [f"M{i}" for i in range(1, 10) if f"M{i}" in df.columns]
    if m_features:
        # Count of "T" (true/match) values
        for col in m_features:
            df[col] = df[col].map({"T": 1, "F": 0})
        df["match_count"] = df[m_features].sum(axis=1)
        df["match_ratio"] = df["match_count"] / len(m_features)

    return df


# ============================================================================
# 8. BUSINESS IMPACT FEATURES (Tier 2: Business-Rule)
# ============================================================================

def create_business_impact_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create business impact features:
    - Customer Tier (Platinum/Gold/Silver/Bronze)
    - Customer Trust Score
    - Estimated Financial Loss (placeholder — needs fraud_probability)
    - Investigation Cost estimate
    - Fraud Severity level
    """
    print("  [8/8] Business Impact Features ...")

    # --- Customer Tier (Business Rule) ---
    # Based on total spend and transaction count
    df["customer_tier"] = "Bronze"
    for tier_name, tier_config in CUSTOMER_TIERS.items():
        mask = (
            (df["customer_total_spend"] >= tier_config["min_spend"]) &
            (df["customer_tx_count"] >= tier_config["min_tx"])
        )
        df.loc[mask, "customer_tier"] = tier_config["label"]

    # Numeric encoding for model
    tier_map = {"Bronze Member": 0.25, "Silver Member": 0.50,
                "Gold Member": 0.75, "Platinum Member": 1.0}
    df["customer_tier_score"] = df["customer_tier"].map(tier_map).fillna(0.25)

    # --- Customer Trust Score (Business Rule) ---
    # Start at 100, apply penalties based on flags
    df["customer_trust_score"] = float(INITIAL_TRUST_SCORE)

    # Apply penalties based on available features
    if "device_trust_score" in df.columns:
        df.loc[
            df["device_trust_score"] < DEVICE_TRUST["known"],
            "customer_trust_score"
        ] += TRUST_PENALTIES["new_device"]

    if "country_change_flag" in df.columns:
        df.loc[
            df["country_change_flag"] == 1,
            "customer_trust_score"
        ] += TRUST_PENALTIES["foreign_country"]

    if "velocity_score" in df.columns:
        df.loc[
            df["velocity_score"] > 0.7,
            "customer_trust_score"
        ] += TRUST_PENALTIES["high_velocity"]

    # Clip to 0-100
    df["customer_trust_score"] = df["customer_trust_score"].clip(0, 100)

    # Normalize to 0-1
    df["customer_trust_normalized"] = df["customer_trust_score"] / 100.0

    # --- Fraud Severity (Business Rule) ---
    # Based on transaction amount thresholds
    df["fraud_severity"] = "Low"
    for sev_name, sev_config in FRAUD_SEVERITY.items():
        df.loc[
            df["TransactionAmt"] >= sev_config["min_loss"],
            "fraud_severity"
        ] = sev_config["label"]

    # Numeric severity
    severity_map = {"Low": 0.25, "Medium": 0.50, "High": 0.75, "Critical": 1.0}
    df["fraud_severity_score"] = df["fraud_severity"].map(severity_map).fillna(0.25)

    # --- Investigation Cost (Business Rule) ---
    # Cost depends on expected review level
    df["investigation_cost"] = INVESTIGATION_COST["auto_approve"]
    df.loc[df["TransactionAmt"] > 1000, "investigation_cost"] = INVESTIGATION_COST["otp_verify"]
    df.loc[df["TransactionAmt"] > 5000, "investigation_cost"] = INVESTIGATION_COST["manual_review"]
    df.loc[df["TransactionAmt"] > 25000, "investigation_cost"] = INVESTIGATION_COST["full_investigation"]

    return df


# ============================================================================
# MASTER FEATURE ENGINEERING PIPELINE
# ============================================================================

def engineer_features(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Run the complete feature engineering pipeline.
    
    Args:
        df: Merged transaction + identity DataFrame
        is_train: If True, compute fraud-rate features from target
    
    Returns:
        DataFrame with all engineered features
    """
    print("\n" + "=" * 60)
    print("  FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    initial_cols = df.shape[1]

    # Tier 1: Data-Derived Features
    df = create_customer_risk_features(df)
    df = create_merchant_features(df, is_train=is_train)
    df = create_velocity_features(df)
    df = create_geographic_features(df, is_train=is_train)
    df = create_time_features(df)
    df = create_behavioral_features(df)

    # Tier 2: Business-Rule Features
    df = create_device_features(df)
    df = create_business_impact_features(df)

    new_cols = df.shape[1] - initial_cols
    print(f"\n  ✓ Feature engineering complete!")
    print(f"    Original features: {initial_cols}")
    print(f"    New features:      {new_cols}")
    print(f"    Total features:    {df.shape[1]}")
    print("=" * 60)

    return df


def get_model_features(df: pd.DataFrame) -> list:
    """
    Get the list of numeric feature columns suitable for XGBoost.
    Excludes target, IDs, and non-numeric columns.
    """
    exclude_cols = [
        TARGET, "TransactionID", "TransactionDT",
        "merchant_proxy", "customer_tier", "fraud_severity",
    ]

    # Get all numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in exclude_cols]

    return feature_cols


def prepare_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features for XGBoost.
    Uses label encoding for tree-based models (more efficient than one-hot).
    """
    from sklearn.preprocessing import LabelEncoder

    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    # Exclude non-feature columns
    exclude = ["merchant_proxy", "customer_tier", "fraud_severity"]
    cat_cols = [c for c in cat_cols if c not in exclude]

    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        # Handle NaN by converting to string
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    return df, encoders


if __name__ == "__main__":
    from src.data_loader import load_train_data

    print("\n=== Feature Engineering Test ===\n")
    train = load_train_data()
    train = engineer_features(train, is_train=True)
    print(f"\nFinal shape: {train.shape}")
    print(f"\nNew feature columns:")
    for col in sorted(train.columns):
        if col not in ["TransactionID"]:
            print(f"  {col}: {train[col].dtype}")
