"""
🔍 Case Investigation Page — The Flagship Page

Deep-dive into individual fraud cases showing:
  - Case card matching the spec format
  - SHAP waterfall chart
  - Transaction timeline
  - Investigator action buttons
  
Output format:
  Case #19234
  Fraud Risk: 84%
  Business Impact: High
  Customer Value: Platinum Member
  Reason:
    • Device never seen before
    • 9 failed attempts  
    • Foreign IP
    • Merchant previously involved in fraud
  Priority: ★★★★★ Immediate Review
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import sys
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import (
    PROCESSED_DIR, PRIORITY_COLORS, PRIORITY_LABELS,
    MODEL_PATH, FEATURE_LIST_PATH, RECOMMENDED_ACTIONS,
    DASHBOARD_THEME
)
from src.priority_engine import compute_priority_scores
from src.explainability import (
    create_shap_explainer, get_shap_values,
    generate_case_explanation
)

st.set_page_config(page_title="Case Investigation", page_icon="🔍", layout="wide")


# ============================================================================
# LOAD DATA & MODEL
# ============================================================================
@st.cache_data
def load_data():
    val_path = os.path.join(PROCESSED_DIR, "val_with_predictions.pkl")
    if not os.path.exists(val_path):
        return None
    df = pd.read_pickle(val_path)
    if "priority_score" not in df.columns:
        df = compute_priority_scores(df)
    return df


@st.cache_resource
def load_model_and_explainer():
    if not os.path.exists(MODEL_PATH):
        return None, None, None
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEATURE_LIST_PATH)
    explainer = create_shap_explainer(model)
    return model, feature_cols, explainer


df = load_data()
model, feature_cols, explainer = load_model_and_explainer()

if df is None:
    st.error("⚠️ No processed data found. Run `python -m src.model_training` first.")
    st.stop()


# ============================================================================
# HEADER
# ============================================================================
st.markdown("""
<div style="background: linear-gradient(135deg, #0D1117 0%, #161B22 100%);
            border: 1px solid #21262D; border-radius: 16px; padding: 1.5rem 2rem;
            margin-bottom: 1.5rem; box-shadow: 0 4px 16px rgba(0,0,0,0.4);">
    <h1 style="font-size: 1.8rem; font-weight: 800;
               background: linear-gradient(135deg, #58A6FF, #BC8CFF);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;
               margin: 0;">🔍 Case Investigation</h1>
    <p style="color: #8B949E; margin-top: 0.5rem; margin-bottom: 0;">
        Deep-dive into individual fraud cases with SHAP explanations
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================================
# CASE SELECTOR
# ============================================================================
col_sel1, col_sel2, col_sel3 = st.columns([2, 1, 1])

with col_sel1:
    # Get top cases by priority
    top_cases = df.nlargest(500, "priority_score")
    case_options = top_cases["TransactionID"].tolist()

    selected_case = st.selectbox(
        "🔎 Select Case (sorted by priority)",
        options=case_options,
        format_func=lambda x: f"Case #{x}",
        key="case_selector"
    )

with col_sel2:
    # Quick navigation
    nav_priority = st.selectbox(
        "Jump to Priority",
        ["All", "Critical", "High", "Medium", "Low"],
        key="nav_priority"
    )

with col_sel3:
    if st.button("🔄 Next Case", use_container_width=True, key="next_case"):
        current_idx = case_options.index(selected_case) if selected_case in case_options else 0
        next_idx = (current_idx + 1) % len(case_options)
        selected_case = case_options[next_idx]

# Get selected case data
case = df[df["TransactionID"] == selected_case].iloc[0]

st.markdown("---")

# ============================================================================
# MAIN CASE CARD (Matching spec format)
# ============================================================================
priority_level = case.get("priority_level", "low")
priority_color = PRIORITY_COLORS.get(priority_level, "#888")
priority_label = case.get("priority_label", "★★ Low")
fraud_prob = case.get("fraud_probability", 0)
tx_amt = case.get("TransactionAmt", 0)
customer_tier = case.get("customer_tier", "Bronze Member")
recommended_action = case.get("recommended_action", "✅ Approve")
est_loss = case.get("estimated_financial_loss", tx_amt * fraud_prob)
trust_score = case.get("customer_trust_score", 100)
priority_score = case.get("priority_score", 0)

# Determine severity class for animation
card_class = "critical-glow" if priority_level == "critical" else ""
border_class = f"case-card-{priority_level}"

col_card, col_gauge = st.columns([3, 1])

with col_card:
    st.markdown(f"""
<div class="case-card {border_class} {card_class}" style="border-left: 5px solid {priority_color};">
<div style="display: flex; justify-content: space-between; align-items: flex-start;">
<div>
<h2 style="color: #FFFFFF; margin: 0; font-size: 1.5rem; font-weight: 800;">
Case #{selected_case}
</h2>
<p style="color: #8B949E; margin: 0.3rem 0 0 0; font-size: 0.9rem;">
Transaction Amount: <strong style="color: #FFFFFF;">${tx_amt:,.2f}</strong>
</p>
</div>
<div>
<span class="priority-{priority_level}" style="font-size: 1rem; padding: 8px 16px;">
{priority_label}
</span>
</div>
</div>

<div style="margin-top: 1.5rem; display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1rem;">
<div>
<p style="color: #8B949E; font-size: 0.75rem; margin: 0; text-transform: uppercase;">
Fraud Risk
</p>
<p style="color: {'#FF1744' if fraud_prob > 0.7 else '#FF9100' if fraud_prob > 0.4 else '#00E676'}; font-size: 1.8rem; font-weight: 800; margin: 0;">
{fraud_prob:.0%}
</p>
</div>
<div>
<p style="color: #8B949E; font-size: 0.75rem; margin: 0; text-transform: uppercase;">
Business Impact
</p>
<p style="color: {priority_color}; font-size: 1.4rem; font-weight: 700; margin: 0;">
{case.get('fraud_severity', 'Medium')}
</p>
</div>
<div>
<p style="color: #8B949E; font-size: 0.75rem; margin: 0; text-transform: uppercase;">
Customer Value
</p>
<p style="color: #BC8CFF; font-size: 1.4rem; font-weight: 700; margin: 0;">
{customer_tier}
</p>
</div>
</div>

<div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid #30363D;">
<p style="color: #8B949E; font-size: 0.75rem; margin: 0; text-transform: uppercase;">
Recommended Action
</p>
<p style="color: #FFFFFF; font-size: 1.2rem; font-weight: 700; margin: 0.3rem 0 0 0;">
{recommended_action}
</p>
</div>
</div>
""", unsafe_allow_html=True)

with col_gauge:
    # Priority Score Gauge
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=priority_score,
        title={"text": "Priority Score", "font": {"size": 14, "color": "#8B949E"}},
        number={"font": {"size": 42, "color": "#FFFFFF"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#30363D"},
            "bar": {"color": priority_color},
            "bgcolor": "#21262D",
            "bordercolor": "#30363D",
            "steps": [
                {"range": [0, 55], "color": "rgba(0, 230, 118, 0.1)"},
                {"range": [55, 75], "color": "rgba(255, 234, 0, 0.1)"},
                {"range": [75, 90], "color": "rgba(255, 145, 0, 0.1)"},
                {"range": [90, 100], "color": "rgba(255, 23, 68, 0.1)"},
            ],
            "threshold": {
                "line": {"color": "#FF1744", "width": 3},
                "thickness": 0.8,
                "value": 90,
            },
        },
    ))
    fig_gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_gauge, use_container_width=True)


# ============================================================================
# SHAP EXPLANATIONS — Reason Bullets
# ============================================================================
st.markdown("### 🔍 Why Was This Case Flagged?")

if model is not None and feature_cols is not None and explainer is not None:
    # Get SHAP values for this case
    available_features = [c for c in feature_cols if c in df.columns]

    case_data = df[df["TransactionID"] == selected_case][available_features]
    case_values = case_data.fillna(0).values

    try:
        shap_values = explainer(case_values)
        explanation = generate_case_explanation(
            shap_values, 0, available_features,
            feature_values=case_values[0],
            top_n=6
        )

        # Display reason bullets
        for reason in explanation["top_reasons"]:
            impact_class = "reason-bullet-high" if reason["impact"] == "High" else \
                          "reason-bullet-medium" if reason["impact"] == "Medium" else \
                          "reason-bullet"
            direction_icon = "🔴" if reason["direction"] == "increases" else "🟢"

            st.markdown(f"""
<div class="{impact_class}">
{direction_icon} <strong>{reason['bullet']}</strong>
<span style="float: right; color: #6E7681; font-size: 0.8rem;">
SHAP: {reason['shap_value']:+.3f} | Impact: {reason['impact']}
</span>
</div>
""", unsafe_allow_html=True)

        # Investigator summary
        st.markdown("#### 📝 Investigator Summary")
        st.markdown(f"""
<div style="background: rgba(88, 166, 255, 0.05); border: 1px solid #21262D; border-radius: 12px; padding: 1.2rem; margin: 0.5rem 0;">
<p style="color: #C9D1D9; line-height: 1.7; margin: 0; white-space: pre-line;">
{explanation['summary']}
</p>
</div>
""", unsafe_allow_html=True)

        # SHAP waterfall chart
        st.markdown("#### 📊 SHAP Feature Contributions")

        if hasattr(shap_values, 'values'):
            sv = shap_values.values[0]
        else:
            sv = shap_values[0]

        top_n_viz = 12
        abs_sv = np.abs(sv)
        top_idx = np.argsort(abs_sv)[-top_n_viz:]

        features_plot = [available_features[i] for i in top_idx]
        values_plot = [sv[i] for i in top_idx]
        colors_plot = ["#FF1744" if v > 0 else "#00E676" for v in values_plot]

        fig_waterfall = go.Figure(go.Bar(
            y=features_plot,
            x=values_plot,
            orientation="h",
            marker_color=colors_plot,
            text=[f"{v:+.3f}" for v in values_plot],
            textposition="outside",
            textfont=dict(color="white", size=11),
        ))
        fig_waterfall.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            xaxis=dict(title="SHAP Value (→ Fraud | ← Legitimate)",
                      gridcolor="#21262D", zeroline=True,
                      zerolinecolor="#30363D", zerolinewidth=2),
            yaxis=dict(gridcolor="#21262D"),
            height=400,
            margin=dict(l=200, r=60, t=20, b=40),
        )
        st.plotly_chart(fig_waterfall, use_container_width=True)

    except Exception as e:
        st.warning(f"SHAP explanations unavailable: {str(e)[:100]}")
        # Fallback to feature-based reasons
        st.markdown("""
        <div class="reason-bullet-high">
            🔴 <strong>High fraud probability detected</strong>
        </div>
        """, unsafe_allow_html=True)
else:
    st.info("Model not loaded. SHAP explanations will be available after training.")

st.markdown("---")

# ============================================================================
# SCORE BREAKDOWN
# ============================================================================
st.markdown("### 📊 Priority Score Breakdown")

score_components = {
    "Fraud Probability": case.get("score_fraud_probability", 0),
    "Financial Loss": case.get("score_financial_loss", 0),
    "Merchant Risk": case.get("score_merchant_risk", 0),
    "Customer Value": case.get("score_customer_value", 0),
    "Velocity": case.get("score_velocity", 0),
    "Device Risk": case.get("score_device_risk", 0),
}

component_colors = ["#F85149", "#D29922", "#FF9100", "#BC8CFF", "#58A6FF", "#3FB950"]

fig_radar = go.Figure()
fig_radar.add_trace(go.Scatterpolar(
    r=list(score_components.values()),
    theta=list(score_components.keys()),
    fill="toself",
    fillcolor="rgba(88, 166, 255, 0.15)",
    line_color="#58A6FF",
    name="Case Score",
))
fig_radar.update_layout(
    polar=dict(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(
            visible=True, range=[0, 100],
            gridcolor="#21262D", linecolor="#30363D",
            tickfont=dict(color="#6E7681"),
        ),
        angularaxis=dict(
            gridcolor="#21262D", linecolor="#30363D",
            tickfont=dict(color="#C9D1D9"),
        ),
    ),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="white",
    height=350,
    margin=dict(l=60, r=60, t=40, b=40),
    showlegend=False,
)
st.plotly_chart(fig_radar, use_container_width=True)

# Component breakdown bar
cols = st.columns(len(score_components))
for i, (name, value) in enumerate(score_components.items()):
    with cols[i]:
        color = component_colors[i]
        st.markdown(f"""
        <div style="text-align: center; padding: 0.5rem;">
            <p style="color: #8B949E; font-size: 0.7rem; margin: 0;
                      text-transform: uppercase;">{name}</p>
            <p style="color: {color}; font-size: 1.5rem; font-weight: 800;
                      margin: 0;">{value:.0f}</p>
        </div>
        """, unsafe_allow_html=True)


st.markdown("---")

# ============================================================================
# CASE DETAILS TABLE
# ============================================================================
st.markdown("### 📋 Case Details")

detail_cols = {
    "TransactionAmt": ("Transaction Amount", lambda x: f"${x:,.2f}"),
    "fraud_probability": ("Fraud Probability", lambda x: f"{x:.1%}"),
    "priority_score": ("Priority Score", lambda x: f"{x:.1f}/100"),
    "priority_label": ("Priority Level", str),
    "estimated_financial_loss": ("Estimated Loss", lambda x: f"${x:,.2f}"),
    "customer_tier": ("Customer Tier", str),
    "customer_trust_score": ("Trust Score", lambda x: f"{x:.0f}/100"),
    "customer_clv_score": ("CLV Score", lambda x: f"{x:.1f}"),
    "spending_deviation": ("Spending Deviation", lambda x: f"{x:.1f}×"),
    "velocity_score": ("Velocity Score", lambda x: f"{x:.2f}"),
    "merchant_fraud_rate": ("Merchant Fraud Rate", lambda x: f"{x:.2%}"),
    "device_trust_score": ("Device Trust", lambda x: f"{x:.0f}/100"),
    "country_change_flag": ("Country Change", lambda x: "⚠️ Yes" if x == 1 else "✅ No"),
    "is_night_transaction": ("Night Transaction", lambda x: "🌙 Yes" if x == 1 else "☀️ No"),
    "card_testing_flag": ("Card Testing", lambda x: "⚠️ Yes" if x == 1 else "✅ No"),
    "recommended_action": ("Recommended Action", str),
}

col_d1, col_d2 = st.columns(2)

items = list(detail_cols.items())
half = len(items) // 2

with col_d1:
    for col_name, (display_name, formatter) in items[:half]:
        value = case.get(col_name)
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            formatted = formatter(value)
            st.markdown(f"""
<div style="display: flex; justify-content: space-between;
            padding: 0.4rem 0; border-bottom: 1px solid #21262D;">
    <span style="color: #8B949E;">{display_name}</span>
    <span style="color: #C9D1D9; font-weight: 600;">{formatted}</span>
</div>
""", unsafe_allow_html=True)

with col_d2:
    for col_name, (display_name, formatter) in items[half:]:
        value = case.get(col_name)
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            formatted = formatter(value)
            st.markdown(f"""
<div style="display: flex; justify-content: space-between;
            padding: 0.4rem 0; border-bottom: 1px solid #21262D;">
    <span style="color: #8B949E;">{display_name}</span>
    <span style="color: #C9D1D9; font-weight: 600;">{formatted}</span>
</div>
""", unsafe_allow_html=True)


# ============================================================================
# INVESTIGATOR ACTIONS
# ============================================================================
st.markdown("---")
st.markdown("### ⚡ Investigator Actions")

col_a1, col_a2, col_a3, col_a4 = st.columns(4)

with col_a1:
    if st.button("✅ Approve", use_container_width=True, type="secondary", key="btn_approve"):
        st.success(f"Case #{selected_case} approved.")

with col_a2:
    if st.button("🔍 Investigate", use_container_width=True, type="primary", key="btn_investigate"):
        st.info(f"Case #{selected_case} assigned for investigation.")

with col_a3:
    if st.button("⬆️ Escalate", use_container_width=True, type="secondary", key="btn_escalate"):
        st.warning(f"Case #{selected_case} escalated to senior analyst.")

with col_a4:
    if st.button("🚫 Block Card", use_container_width=True, type="secondary", key="btn_block"):
        st.error(f"Case #{selected_case} — Card blocked.")

# Notes
with st.expander("📝 Add Investigation Notes"):
    notes = st.text_area("Notes", placeholder="Enter investigation findings...", key="case_notes")
    if st.button("Save Notes", key="save_notes"):
        st.success("Notes saved.")
