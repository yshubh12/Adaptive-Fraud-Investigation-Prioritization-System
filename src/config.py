"""
Central configuration for the Adaptive Fraud Investigation Prioritization System.

All constants, weights, thresholds, and paths are defined here.
Features are organized by the 3-tier enterprise architecture:
  - Tier 1: Data-Derived (computed from IEEE-CIS dataset)
  - Tier 2: Business-Rule (configurable assumptions)
  - Tier 3: ML-Generated (XGBoost + SHAP)
"""

import os

# ============================================================================
# PATHS
# ============================================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset paths
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
TRAIN_TRANSACTION = os.path.join(DATASET_DIR, "train_transaction.csv")
TRAIN_IDENTITY = os.path.join(DATASET_DIR, "train_identity.csv")
TEST_TRANSACTION = os.path.join(DATASET_DIR, "test_transaction.csv")
TEST_IDENTITY = os.path.join(DATASET_DIR, "test_identity.csv")

# Processed data
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Models
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODELS_DIR, "xgboost_model.pkl")
ENCODERS_PATH = os.path.join(MODELS_DIR, "label_encoders.pkl")
FEATURE_LIST_PATH = os.path.join(MODELS_DIR, "feature_list.pkl")

# Database
DB_PATH = os.path.join(PROJECT_ROOT, "data", "fraud_cases.db")

# ============================================================================
# TARGET COLUMN
# ============================================================================
TARGET = "isFraud"

# ============================================================================
# PRIORITY ENGINE WEIGHTS (configurable via dashboard)
# ============================================================================
PRIORITY_WEIGHTS = {
    "fraud_probability": 0.50,
    "financial_loss_score": 0.20,
    "merchant_risk_score": 0.10,
    "customer_value_score": 0.10,
    "velocity_score": 0.05,
    "device_risk_score": 0.05,
}

# ============================================================================
# PRIORITY THRESHOLDS & LABELS
# ============================================================================
PRIORITY_THRESHOLDS = {
    "critical": 80,   # 80+ = Critical (lowered from 90 — was mathematically unreachable)
    "high": 65,        # 65-80 = High
    "medium": 45,      # 45-65 = Medium
    # < 45 = Low
}

PRIORITY_LABELS = {
    "critical": "Critical",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
}

PRIORITY_COLORS = {
    "critical": "#FF1744",
    "high": "#FF9100",
    "medium": "#FFEA00",
    "low": "#00E676",
}

# ============================================================================
# RECOMMENDED ACTIONS BY PRIORITY
# ============================================================================
RECOMMENDED_ACTIONS = {
    "critical": "Block Card",
    "high": "Immediate Investigation",
    "medium": "OTP Verification",
    "low": "Approve",
}

# ============================================================================
# CUSTOMER TRUST SCORE PENALTIES (Tier 2: Business Rule)
# ============================================================================
TRUST_PENALTIES = {
    "new_device": -5,
    "foreign_country": -13,
    "high_velocity": -22,
    "prior_fraud": -30,
    "declined_transaction": -8,
    "chargeback": -15,
    "shared_device": -10,
}

INITIAL_TRUST_SCORE = 100

# ============================================================================
# CUSTOMER IMPORTANCE TIERS (Tier 2: Business Rule)
# ============================================================================
CUSTOMER_TIERS = {
    "platinum": {"min_spend": 500, "min_tx": 4, "label": "Platinum Member"},
    "gold": {"min_spend": 250, "min_tx": 3, "label": "Gold Member"},
    "silver": {"min_spend": 100, "min_tx": 2, "label": "Silver Member"},
    "bronze": {"min_spend": 0, "min_tx": 0, "label": "Bronze Member"},
}

# ============================================================================
# DEVICE TRUST SCORES (Tier 2: Business Rule)
# ============================================================================
DEVICE_TRUST = {
    "known": 100,
    "new": 40,
    "shared": 20,
}

# ============================================================================
# BROWSER RISK LEVELS (Tier 2: Business Rule)
# ============================================================================
BROWSER_RISK = {
    "chrome": 0.1,
    "safari": 0.1,
    "firefox": 0.15,
    "edge": 0.15,
    "ie": 0.2,
    "opera": 0.2,
    "samsung": 0.15,
    "unknown": 0.5,
    "tor": 0.9,
    "other": 0.3,
}

# ============================================================================
# MERCHANT CATEGORY RISK (Tier 2: Business Rule)
# ============================================================================
MERCHANT_CATEGORY_RISK = {
    "W": 0.7,    # Gift cards / high-risk
    "H": 0.6,    # Electronics / high-risk  
    "C": 0.3,    # General merchandise
    "R": 0.2,    # Retail
    "S": 0.4,    # Services
}

# ============================================================================
# VELOCITY THRESHOLDS (Tier 2: Business Rule)
# ============================================================================
VELOCITY_THRESHOLDS = {
    "normal": 2,    # 0-2 transactions = Normal
    "medium": 5,    # 3-5 = Medium risk
    # 6+ = High risk
}

# ============================================================================
# TIME FEATURES (Tier 2: Business Rule)
# ============================================================================
NIGHT_HOURS = (23, 5)  # 23:00 - 05:00 is "night"

# ============================================================================
# FRAUD SEVERITY LEVELS (Tier 2: Business Rule)
# ============================================================================
FRAUD_SEVERITY = {
    "critical": {"min_loss": 5000, "label": "Critical"},
    "high": {"min_loss": 1000, "label": "High"},
    "medium": {"min_loss": 200, "label": "Medium"},
    "low": {"min_loss": 0, "label": "Low"},
}

# ============================================================================
# INVESTIGATION COST (Tier 2: Business Rule)
# ============================================================================
XGBOOST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}

# ============================================================================
# INVESTIGATION COST ESTIMATES (Tier 2: Business Rule)
# ============================================================================
INVESTIGATION_COST = {
    "auto_approve": 0.50,       # Automated approval cost
    "otp_verify": 2.00,         # OTP verification cost
    "manual_review": 25.00,     # Manual analyst review
    "full_investigation": 150.00,  # Full fraud investigation
}

# ============================================================================
# FEATURE GROUPS FOR MODEL TRAINING
# ============================================================================
# Key features from the IEEE-CIS dataset to use
TRANSACTION_FEATURES = [
    "TransactionAmt", "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2",
    "P_emaildomain", "R_emaildomain",
]

# C-features (counting)
C_FEATURES = [f"C{i}" for i in range(1, 15)]

# D-features (timedelta)
D_FEATURES = [f"D{i}" for i in range(1, 16)]

# M-features (match)
M_FEATURES = [f"M{i}" for i in range(1, 10)]

# V-features (Vesta engineered) — select top ones to avoid memory issues
V_FEATURES_SELECTED = [
    f"V{i}" for i in list(range(1, 12)) + list(range(12, 35)) +
    list(range(53, 75)) + list(range(75, 95)) +
    list(range(95, 138)) + list(range(279, 322))
]

# Identity features
IDENTITY_FEATURES = [
    "DeviceType", "DeviceInfo",
    "id_01", "id_02", "id_05", "id_06",
    "id_12", "id_13", "id_15", "id_16", "id_17",
    "id_19", "id_20", "id_28", "id_29", "id_30", "id_31",
]

# ============================================================================
# DASHBOARD CONFIG
# ============================================================================
PAGE_TITLE = "Fraud Investigation Prioritization System"
PAGE_ICON = "🛡️"
LAYOUT = "wide"

DASHBOARD_THEME = {
    "bg_primary": "#0E1117",
    "bg_secondary": "#1A1D23",
    "bg_card": "#21252B",
    "text_primary": "#FFFFFF",
    "text_secondary": "#8B949E",
    "accent_blue": "#58A6FF",
    "accent_green": "#3FB950",
    "accent_red": "#F85149",
    "accent_orange": "#D29922",
    "accent_purple": "#BC8CFF",
    "border": "#30363D",
}
