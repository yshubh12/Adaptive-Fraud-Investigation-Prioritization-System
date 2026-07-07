"""
Explainability Engine using SHAP.

Provides:
  - Per-case SHAP explanations (why was this flagged?)
  - Human-readable reason bullets
  - Template-based investigator summaries
  - Global feature importance

Tier 3: ML-Generated Features
"""

import pandas as pd
import numpy as np
import shap
import joblib
import warnings
warnings.filterwarnings("ignore")

from src.config import MODEL_PATH, FEATURE_LIST_PATH


# ============================================================================
# SHAP EXPLANATION GENERATION
# ============================================================================

def create_shap_explainer(model, X_background=None):
    """
    Create a SHAP TreeExplainer for the XGBoost model.
    
    Args:
        model: Trained XGBoost model
        X_background: Background dataset for SHAP (optional)
    
    Returns:
        SHAP TreeExplainer
    """
    explainer = shap.TreeExplainer(model)
    return explainer


def get_shap_values(explainer, X: np.ndarray, feature_names: list = None):
    """
    Compute SHAP values for a set of instances.
    
    Returns:
        shap.Explanation object
    """
    shap_values = explainer(X)

    if feature_names is not None:
        shap_values.feature_names = feature_names

    return shap_values


def get_top_reasons(
    shap_values,
    instance_idx: int,
    feature_names: list,
    top_n: int = 5
) -> list:
    """
    Get the top N SHAP-based reasons for a specific case.
    
    Returns:
        List of dicts: [{"feature": ..., "value": ..., "impact": ..., "direction": ...}]
    """
    if hasattr(shap_values, 'values'):
        values = shap_values.values[instance_idx]
    else:
        values = shap_values[instance_idx]

    # Get absolute values sorted
    abs_values = np.abs(values)
    top_indices = np.argsort(abs_values)[-top_n:][::-1]

    reasons = []
    for idx in top_indices:
        reasons.append({
            "feature": feature_names[idx],
            "shap_value": float(values[idx]),
            "direction": "increases" if values[idx] > 0 else "decreases",
            "impact": "High" if abs(values[idx]) > 0.5 else
                      "Medium" if abs(values[idx]) > 0.1 else "Low",
        })

    return reasons


# ============================================================================
# HUMAN-READABLE REASON MAPPING
# ============================================================================

# Maps technical feature names to investigator-friendly explanations
FEATURE_EXPLANATIONS = {
    # Amount features
    "TransactionAmt": "Transaction amount is {dir} than typical",
    "amt_log": "Transaction amount is unusually {dir2}",
    "amt_zscore": "Transaction amount is {abs_val:.1f} standard deviations from average",
    "spending_deviation": "Spending is {val:.1f}× the customer's average",
    "high_amount_flag": "Transaction amount exceeds 95th percentile",

    # Customer features
    "customer_clv_score": "Customer lifetime value is {dir2}",
    "customer_trust_score": "Customer trust score is {dir2} ({val:.0f}/100)",
    "customer_trust_normalized": "Customer trust level is {dir2}",
    "customer_tx_count": "Customer has {dir2} transaction history",
    "customer_avg_amt": "Customer's average transaction is ${val:.2f}",
    "customer_tier_score": "Customer is a {tier} member",

    # Merchant features
    "merchant_fraud_rate": "Merchant fraud rate is {val:.1%}",
    "merchant_fraud_rate_smooth": "Merchant has {dir2} historical fraud rate",
    "merchant_category_risk": "Merchant category has {dir2} risk profile",
    "merchant_volume_risk": "Merchant has {dir2} transaction volume (less established)",

    # Device features
    "device_trust_score": "Device trust score is {dir2} ({val:.0f}/100)",
    "device_trust_normalized": "Device has not been seen before" if True else "",
    "browser_risk": "Browser has {dir2} risk profile",
    "device_anomaly": "Device information is anomalous",
    "device_change_count": "Multiple devices used by this customer",
    "has_device_info": "No device information available",

    # Velocity features
    "velocity_score": "Transaction velocity is {dir2}",
    "velocity_composite": "Multiple velocity indicators triggered",
    "velocity_composite_norm": "Transaction frequency is {dir2} than normal",
    "rapid_transaction_flag": "Rapid successive transactions detected",
    "c1_risk": "Unusual number of addresses associated with card",
    "c13_risk": "Unusual counting pattern detected",
    "customer_tx_frequency": "Customer has {dir2} transaction frequency",

    # Geographic features
    "country_change_flag": "Transaction from a different country than usual",
    "addr1_missing": "Billing address is missing",
    "addr2_missing": "Country information is missing",
    "both_addr_missing": "Both billing address and country are missing",
    "email_domain_mismatch": "Purchaser and recipient email domains don't match",
    "high_distance_flag": "Unusual geographic distance detected",
    "dist1_log": "Geographic distance is {dir2} than typical",
    "region_fraud_rate": "Region has {dir2} historical fraud rate",

    # Time features
    "is_night_transaction": "Transaction occurred during night hours (11PM-5AM)",
    "is_weekend": "Transaction occurred on a weekend",
    "tx_hour": "Transaction at unusual hour ({val:.0f}:00)",
    "card_testing_flag": "Possible card testing — rapid small transactions",
    "time_since_prev_tx": "Very short interval since last transaction",

    # Behavioral features
    "customer_amt_zscore": "Amount is {abs_val:.1f}σ from customer's pattern",
    "purchase_pattern_score": "Unusual purchase pattern detected",
    "category_change_flag": "Different product category than customer's usual",
    "match_count": "Low match count for identity verification",
    "match_ratio": "Identity verification match rate is {dir2}",

    # Network features
    "network_risk_score": "Connected to entities with fraud history",
    "fraud_neighbor_ratio": "{val:.0%} of connected entities have fraud history",
    "community_fraud_rate": "Part of a community with {val:.0%} fraud rate",
    "degree_centrality": "Entity has {dir2} network connectivity",

    # D-features (timedelta)
    "D1": "Time since reference event is {dir2}",
    "D4": "Historical time pattern is {dir2}",
    "D15": "Recent transaction timing is anomalous",

    # C-features (counting)
    "C1": "Unusual number of addresses for this card",
    "C2": "Unusual count of similar transactions",
    "C13": "Abnormal entity count pattern",
    "C14": "Unusual transaction count pattern",
}


def translate_reason(feature: str, shap_value: float, feature_value=None) -> str:
    """
    Translate a SHAP feature contribution to a human-readable reason.
    
    Args:
        feature: Feature name
        shap_value: SHAP value (positive = fraud, negative = legitimate)
        feature_value: Original feature value
    
    Returns:
        Human-readable explanation string
    """
    direction = "higher" if shap_value > 0 else "lower"
    dir2 = "high" if shap_value > 0 else "low"
    abs_val = abs(shap_value)

    # Try exact match first
    template = FEATURE_EXPLANATIONS.get(feature)

    if template is None:
        # Try prefix match
        for key in FEATURE_EXPLANATIONS:
            if feature.startswith(key):
                template = FEATURE_EXPLANATIONS[key]
                break

    if template is None:
        # Fallback to generic
        if shap_value > 0:
            return f"{feature} is contributing to fraud risk"
        else:
            return f"{feature} is reducing fraud risk"

    try:
        return template.format(
            dir=direction, dir2=dir2,
            val=feature_value if feature_value is not None else abs_val,
            abs_val=abs_val,
            tier="high-value" if shap_value > 0 else "regular"
        )
    except (KeyError, ValueError, IndexError):
        return template.split("{")[0].strip() or f"{feature} is notable"


def generate_case_explanation(
    shap_values,
    instance_idx: int,
    feature_names: list,
    feature_values: np.ndarray = None,
    top_n: int = 5
) -> dict:
    """
    Generate a complete case explanation with human-readable reasons.
    
    Returns:
        {
            "top_reasons": [{"bullet": "...", "impact": "High/Med/Low"}, ...],
            "raw_shap": [...],
            "summary": "..."
        }
    """
    reasons = get_top_reasons(shap_values, instance_idx, feature_names, top_n)

    bullets = []
    for reason in reasons:
        feature = reason["feature"]
        shap_val = reason["shap_value"]

        # Get original feature value if available
        feat_val = None
        if feature_values is not None:
            feat_idx = feature_names.index(feature) if feature in feature_names else None
            if feat_idx is not None:
                feat_val = feature_values[feat_idx]

        human_reason = translate_reason(feature, shap_val, feat_val)

        bullets.append({
            "bullet": human_reason,
            "impact": reason["impact"],
            "direction": reason["direction"],
            "feature": feature,
            "shap_value": shap_val,
        })

    # Generate template summary
    risk_reasons = [b["bullet"] for b in bullets if b["direction"] == "increases"]
    summary = generate_template_summary(risk_reasons)

    return {
        "top_reasons": bullets,
        "raw_shap": reasons,
        "summary": summary,
    }


def generate_template_summary(risk_reasons: list) -> str:
    """
    Generate a template-based investigator summary.
    
    This replaces the LLM — produces clear, actionable text.
    """
    if not risk_reasons:
        return "This transaction shows no significant fraud indicators."

    n = len(risk_reasons)
    intro = f"This transaction has been flagged due to {n} risk indicator{'s' if n > 1 else ''}."

    bullet_text = "\n".join(f"  • {r}" for r in risk_reasons[:5])

    if n >= 3:
        conclusion = "Multiple risk factors are present. Recommend immediate investigation."
    elif n >= 2:
        conclusion = "Two risk factors detected. Review recommended."
    else:
        conclusion = "Single risk factor detected. Monitor for additional activity."

    return f"{intro}\n\n{bullet_text}\n\n{conclusion}"


def get_global_feature_importance(shap_values, feature_names: list) -> pd.DataFrame:
    """
    Get global feature importance from SHAP values.
    
    Returns sorted DataFrame of mean |SHAP value| per feature.
    """
    if hasattr(shap_values, 'values'):
        vals = np.abs(shap_values.values).mean(axis=0)
    else:
        vals = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_shap": vals
    }).sort_values("mean_shap", ascending=False)

    return importance_df


if __name__ == "__main__":
    print("\n=== Explainability Engine Test ===")
    print("Run after model_training.py to test explanations.")
