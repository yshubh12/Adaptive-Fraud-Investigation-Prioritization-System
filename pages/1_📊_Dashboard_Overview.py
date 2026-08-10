"""
📊 Dashboard Overview Page

Shows:
  - KPI metrics (total cases, fraud rate, critical count, financial exposure)
  - Priority distribution charts
  - Priority queue table (sortable, filterable)
  - Fraud trend over time
  - Real-time alert feed
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import (
    PROCESSED_DIR, PRIORITY_COLORS, PRIORITY_LABELS,
    RECOMMENDED_ACTIONS, PRIORITY_WEIGHTS
)
from src.priority_engine import compute_priority_scores, get_priority_queue

st.set_page_config(page_title="Dashboard Overview", page_icon="📊", layout="wide")

# ============================================================================
# LOAD DATA
# ============================================================================
@st.cache_data
def load_data():
    """Load processed validation data with predictions."""
    val_path = os.path.join(PROCESSED_DIR, "val_with_predictions.pkl")
    if not os.path.exists(val_path):
        return None
    df = pd.read_pickle(val_path)
    # Compute priority if not already done
    if "priority_score" not in df.columns:
        df = compute_priority_scores(df)
    return df


df = load_data()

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
               margin: 0;">📊 Dashboard Overview</h1>
    <p style="color: #8B949E; margin-top: 0.5rem; margin-bottom: 0;">
        Real-time fraud investigation prioritization dashboard
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# KPI METRICS ROW
# ============================================================================
col1, col2, col3, col4, col5, col6 = st.columns(6)

total_cases = len(df)
fraud_flagged = (df["fraud_probability"] >= 0.5).sum()
critical_count = (df["priority_level"] == "critical").sum() if "priority_level" in df.columns else 0
high_count = (df["priority_level"] == "high").sum() if "priority_level" in df.columns else 0
avg_priority = df["priority_score"].mean() if "priority_score" in df.columns else 0
total_exposure = df.get("estimated_financial_loss", df["TransactionAmt"] * df["fraud_probability"]).sum()

with col1:
    st.metric("Total Cases", f"{total_cases:,}")
with col2:
    st.metric("Fraud Flagged", f"{fraud_flagged:,}", f"{fraud_flagged/total_cases*100:.1f}%")
with col3:
    st.metric("🔴 Critical", f"{critical_count:,}")
with col4:
    st.metric("🟠 High", f"{high_count:,}")
with col5:
    st.metric("Avg Priority", f"{avg_priority:.1f}")
with col6:
    st.metric("Est. Exposure", f"${total_exposure:,.0f}")

st.markdown("---")

# ============================================================================
# PRIORITY DISTRIBUTION + TREND (Row 2)
# ============================================================================
col_left, col_right = st.columns([1, 2])

with col_left:
    st.markdown("### Priority Distribution")

    if "priority_level" in df.columns:
        priority_counts = df["priority_level"].value_counts()

        # Donut chart
        colors = [PRIORITY_COLORS.get(level, "#888") for level in priority_counts.index]
        fig_donut = go.Figure(data=[go.Pie(
            labels=[PRIORITY_LABELS.get(l, l) for l in priority_counts.index],
            values=priority_counts.values,
            hole=0.55,
            marker_colors=colors,
            textinfo="label+percent",
            textfont_size=12,
            textfont_color="white",
        )])
        fig_donut.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            showlegend=False,
            height=350,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

with col_right:
    st.markdown("### Fraud Risk Distribution")

    # Fraud probability histogram
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=df["fraud_probability"],
        nbinsx=50,
        marker_color="#58A6FF",
        opacity=0.8,
        name="All Transactions",
    ))

    # Overlay high-risk
    high_risk = df[df["fraud_probability"] >= 0.5]
    fig_hist.add_trace(go.Histogram(
        x=high_risk["fraud_probability"],
        nbinsx=50,
        marker_color="#FF1744",
        opacity=0.7,
        name="High Risk (≥50%)",
    ))

    fig_hist.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        xaxis_title="Fraud Probability",
        yaxis_title="Number of Cases",
        barmode="overlay",
        height=350,
        margin=dict(l=40, r=20, t=20, b=40),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1, font_color="white"
        ),
        xaxis=dict(gridcolor="#21262D"),
        yaxis=dict(gridcolor="#21262D"),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

st.markdown("---")

# ============================================================================
# PRIORITY SCORE COMPONENTS BREAKDOWN
# ============================================================================
st.markdown("### 🎯 Priority Score Components")

component_cols = [
    ("score_fraud_probability", "Fraud Probability", "#F85149"),
    ("score_financial_loss", "Financial Loss", "#D29922"),
    ("score_merchant_risk", "Merchant Risk", "#FF9100"),
    ("score_customer_value", "Customer Value", "#BC8CFF"),
    ("score_velocity", "Velocity", "#58A6FF"),
    ("score_device_risk", "Device Risk", "#3FB950"),
]

available_components = [(col, name, color) for col, name, color in component_cols if col in df.columns]

if available_components:
    comp_cols = st.columns(len(available_components))
    for i, (col, name, color) in enumerate(available_components):
        with comp_cols[i]:
            avg_val = df[col].mean()
            weight = list(PRIORITY_WEIGHTS.values())[i] if i < len(PRIORITY_WEIGHTS) else 0
            st.markdown(f"""
<div style="background: linear-gradient(135deg, #161B22, #21262D);
            border: 1px solid #30363D; border-radius: 12px;
            padding: 1rem; text-align: center;
            border-top: 3px solid {color};">
    <p style="color: #8B949E; font-size: 0.75rem; margin: 0;
              text-transform: uppercase; letter-spacing: 0.05em;">
        {name}
    </p>
    <p style="color: {color}; font-size: 1.8rem; font-weight: 800;
              margin: 0.3rem 0;">
        {avg_val:.1f}
    </p>
    <p style="color: #6E7681; font-size: 0.7rem; margin: 0;">
        Weight: {weight:.0%}
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ============================================================================
# PRIORITY QUEUE TABLE
# ============================================================================
st.markdown("### 📋 Investigation Priority Queue")

# Filters
col_f1, col_f2, col_f3 = st.columns(3)

with col_f1:
    priority_filter = st.multiselect(
        "Filter by Priority",
        options=["critical", "high", "medium", "low"],
        default=["critical", "high"],
        key="priority_filter_overview"
    )

with col_f2:
    min_fraud_prob = st.slider(
        "Min Fraud Probability",
        0.0, 1.0, 0.3, 0.05,
        key="min_fraud_overview"
    )

with col_f3:
    page_size = st.selectbox(
        "Items per page",
        [25, 50, 100, 250, 500],
        index=1,
        key="page_size_overview"
    )

# Filter data
filtered_df = df.copy()
if "priority_level" in filtered_df.columns and priority_filter:
    filtered_df = filtered_df[filtered_df["priority_level"].isin(priority_filter)]
filtered_df = filtered_df[filtered_df["fraud_probability"] >= min_fraud_prob]
filtered_df = filtered_df.sort_values("priority_score", ascending=False)

total_filtered = len(filtered_df)

if "queue_page" not in st.session_state:
    st.session_state.queue_page = 0

total_pages = max(1, (total_filtered + page_size - 1) // page_size)
if st.session_state.queue_page >= total_pages:
    st.session_state.queue_page = 0

# Pagination controls
pag_col1, pag_col2, pag_col3, pag_col4 = st.columns([1, 1, 2, 6])
with pag_col1:
    if st.button("⬅️ Previous", disabled=(st.session_state.queue_page == 0)):
        st.session_state.queue_page -= 1
        st.rerun()
with pag_col2:
    if st.button("Next ➡️", disabled=(st.session_state.queue_page >= total_pages - 1)):
        st.session_state.queue_page += 1
        st.rerun()
with pag_col3:
    st.markdown(f"<div style='padding-top:0.5rem; color:#8B949E;'>Page {st.session_state.queue_page + 1} of {total_pages}</div>", unsafe_allow_html=True)

start_idx = st.session_state.queue_page * page_size
end_idx = start_idx + page_size
paged_df = filtered_df.iloc[start_idx:end_idx]

# Display columns
display_cols = ["TransactionID", "TransactionAmt", "fraud_probability",
                "priority_score", "priority_label", "recommended_action"]
if "estimated_financial_loss" in filtered_df.columns:
    display_cols.append("estimated_financial_loss")
if "customer_tier" in filtered_df.columns:
    display_cols.append("customer_tier")

available_display = [c for c in display_cols if c in paged_df.columns]

if len(paged_df) > 0:
    display_df = paged_df[available_display].reset_index(drop=True)
    display_df.columns = [c.replace("_", " ").title() for c in available_display]

    # Format numbers
    if "Fraud Probability" in display_df.columns:
        display_df["Fraud Probability"] = display_df["Fraud Probability"].apply(
            lambda x: f"{x:.1%}"
        )
    if "Priority Score" in display_df.columns:
        display_df["Priority Score"] = display_df["Priority Score"].apply(
            lambda x: f"{x:.1f}"
        )
    if "Transactionamt" in display_df.columns:
        display_df["Transactionamt"] = display_df["Transactionamt"].apply(
            lambda x: f"${x:,.2f}"
        )
    if "Estimated Financial Loss" in display_df.columns:
        display_df["Estimated Financial Loss"] = display_df["Estimated Financial Loss"].apply(
            lambda x: f"${x:,.2f}"
        )

    st.dataframe(
        display_df,
        use_container_width=True,
        height=400,
    )

    st.caption(f"Showing {start_idx + 1}-{min(end_idx, total_filtered)} of {total_filtered:,} filtered cases (out of {len(df):,} total)")
else:
    st.info("No cases match the selected filters.")

# ============================================================================
# AMOUNT VS FRAUD PROBABILITY SCATTER
# ============================================================================
st.markdown("---")
st.markdown("### 💰 Transaction Amount vs Fraud Probability")

# Sample for performance
sample_size = min(5000, len(df))
sample_df = df.sample(n=sample_size, random_state=42)

fig_scatter = px.scatter(
    sample_df,
    x="TransactionAmt",
    y="fraud_probability",
    color="priority_level" if "priority_level" in sample_df.columns else None,
    color_discrete_map=PRIORITY_COLORS,
    opacity=0.5,
    hover_data=["TransactionID"],
    log_x=True,
)
fig_scatter.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="white",
    xaxis=dict(title="Transaction Amount (log scale)", gridcolor="#21262D"),
    yaxis=dict(title="Fraud Probability", gridcolor="#21262D"),
    height=400,
    margin=dict(l=40, r=20, t=20, b=40),
    legend_title="Priority Level",
)
st.plotly_chart(fig_scatter, use_container_width=True)
