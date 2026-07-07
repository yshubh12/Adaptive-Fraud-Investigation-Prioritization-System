"""
📈 Model Performance Page

Shows:
  - ROC curve and PR curve
  - Confusion matrix
  - Global SHAP feature importance
  - Model metrics table
  - Feature importance ranking
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import sys
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import (
    PROCESSED_DIR, MODELS_DIR, MODEL_PATH,
    FEATURE_LIST_PATH, DASHBOARD_THEME
)

st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide")


# ============================================================================
# LOAD DATA
# ============================================================================
@st.cache_data
def load_metrics():
    metrics_path = os.path.join(MODELS_DIR, "metrics.pkl")
    if os.path.exists(metrics_path):
        return joblib.load(metrics_path)
    return None


@st.cache_data
def load_feature_importance():
    fi_path = os.path.join(MODELS_DIR, "feature_importance.csv")
    if os.path.exists(fi_path):
        return pd.read_csv(fi_path)
    return None


@st.cache_data
def load_data():
    val_path = os.path.join(PROCESSED_DIR, "val_with_predictions.pkl")
    if os.path.exists(val_path):
        return pd.read_pickle(val_path)
    return None


metrics = load_metrics()
fi_df = load_feature_importance()
df = load_data()

if metrics is None:
    st.error("⚠️ No model metrics found. Run `python -m src.model_training` first.")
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
               margin: 0;">📈 Model Performance</h1>
    <p style="color: #8B949E; margin-top: 0.5rem; margin-bottom: 0;">
        XGBoost fraud detection model evaluation and SHAP feature importance
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================================
# METRICS OVERVIEW
# ============================================================================
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    auc_roc = metrics.get("auc_roc", 0)
    color = "#3FB950" if auc_roc > 0.9 else "#D29922" if auc_roc > 0.8 else "#F85149"
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px;
                padding: 1rem; text-align: center;
                border-top: 3px solid {color};">
        <p style="color: #8B949E; font-size: 0.75rem; margin: 0;
                  text-transform: uppercase;">AUC-ROC</p>
        <p style="color: {color}; font-size: 2rem; font-weight: 800;
                  margin: 0;">{auc_roc:.4f}</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    auc_pr = metrics.get("auc_pr", 0)
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px;
                padding: 1rem; text-align: center;
                border-top: 3px solid #BC8CFF;">
        <p style="color: #8B949E; font-size: 0.75rem; margin: 0;
                  text-transform: uppercase;">AUC-PR</p>
        <p style="color: #BC8CFF; font-size: 2rem; font-weight: 800;
                  margin: 0;">{auc_pr:.4f}</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    f1 = metrics.get("f1", 0)
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px;
                padding: 1rem; text-align: center;
                border-top: 3px solid #58A6FF;">
        <p style="color: #8B949E; font-size: 0.75rem; margin: 0;
                  text-transform: uppercase;">F1 Score</p>
        <p style="color: #58A6FF; font-size: 2rem; font-weight: 800;
                  margin: 0;">{f1:.4f}</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    precision = metrics.get("precision", 0)
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px;
                padding: 1rem; text-align: center;
                border-top: 3px solid #D29922;">
        <p style="color: #8B949E; font-size: 0.75rem; margin: 0;
                  text-transform: uppercase;">Precision</p>
        <p style="color: #D29922; font-size: 2rem; font-weight: 800;
                  margin: 0;">{precision:.4f}</p>
    </div>
    """, unsafe_allow_html=True)

with col5:
    recall = metrics.get("recall", 0)
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px;
                padding: 1rem; text-align: center;
                border-top: 3px solid #F85149;">
        <p style="color: #8B949E; font-size: 0.75rem; margin: 0;
                  text-transform: uppercase;">Recall</p>
        <p style="color: #F85149; font-size: 2rem; font-weight: 800;
                  margin: 0;">{recall:.4f}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ============================================================================
# ROC & PR CURVES
# ============================================================================
st.markdown("### 📉 Performance Curves")

col_roc, col_pr = st.columns(2)

with col_roc:
    st.markdown("#### ROC Curve")
    roc_data = metrics.get("roc_curve")
    if roc_data:
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=roc_data["fpr"], y=roc_data["tpr"],
            mode="lines",
            line=dict(color="#58A6FF", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(88, 166, 255, 0.1)",
            name=f"ROC (AUC = {auc_roc:.4f})",
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            line=dict(color="#30363D", width=1, dash="dash"),
            name="Random",
            showlegend=False,
        ))
        fig_roc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            xaxis=dict(title="False Positive Rate", gridcolor="#21262D"),
            yaxis=dict(title="True Positive Rate", gridcolor="#21262D"),
            height=400,
            margin=dict(l=40, r=20, t=20, b=40),
            legend=dict(x=0.55, y=0.05, font_color="white"),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

with col_pr:
    st.markdown("#### Precision-Recall Curve")
    pr_data = metrics.get("pr_curve")
    if pr_data:
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(
            x=pr_data["recall"], y=pr_data["precision"],
            mode="lines",
            line=dict(color="#BC8CFF", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(188, 140, 255, 0.1)",
            name=f"PR (AUC = {auc_pr:.4f})",
        ))
        fig_pr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            xaxis=dict(title="Recall", gridcolor="#21262D"),
            yaxis=dict(title="Precision", gridcolor="#21262D"),
            height=400,
            margin=dict(l=40, r=20, t=20, b=40),
            legend=dict(x=0.55, y=0.95, font_color="white"),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

st.markdown("---")

# ============================================================================
# CONFUSION MATRIX
# ============================================================================
st.markdown("### 🎯 Confusion Matrix")

cm = metrics.get("confusion_matrix")
if cm:
    cm = np.array(cm)

    fig_cm = go.Figure(go.Heatmap(
        z=cm,
        x=["Predicted Legit", "Predicted Fraud"],
        y=["Actual Legit", "Actual Fraud"],
        text=[[f"{cm[i][j]:,}" for j in range(2)] for i in range(2)],
        texttemplate="%{text}",
        textfont={"size": 18, "color": "white"},
        colorscale=[
            [0, "#161B22"],
            [0.5, "#1F3D5E"],
            [1, "#58A6FF"],
        ],
        showscale=False,
    ))
    fig_cm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        height=350,
        width=450,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(side="bottom"),
    )

    col_cm, col_report = st.columns([1, 1])
    with col_cm:
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_report:
        st.markdown("#### Classification Report")
        report = metrics.get("classification_report", "")
        st.code(report, language="text")

st.markdown("---")

# ============================================================================
# FEATURE IMPORTANCE
# ============================================================================
st.markdown("### 🏆 Top Feature Importance (XGBoost Gain)")

if fi_df is not None:
    top_n = st.slider("Number of features to show", 10, 50, 25, key="fi_slider")
    top_fi = fi_df.head(top_n)

    fig_fi = go.Figure(go.Bar(
        y=top_fi["feature"],
        x=top_fi["importance"],
        orientation="h",
        marker=dict(
            color=top_fi["importance"],
            colorscale=[
                [0, "#21262D"],
                [0.3, "#1F3D5E"],
                [0.6, "#58A6FF"],
                [1, "#BC8CFF"],
            ],
        ),
        text=[f"{v:.4f}" for v in top_fi["importance"]],
        textposition="outside",
        textfont=dict(color="white", size=10),
    ))
    fig_fi.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        xaxis=dict(title="Feature Importance (Gain)", gridcolor="#21262D"),
        yaxis=dict(gridcolor="#21262D", autorange="reversed"),
        height=max(400, top_n * 22),
        margin=dict(l=200, r=60, t=20, b=40),
    )
    st.plotly_chart(fig_fi, use_container_width=True)

st.markdown("---")

# ============================================================================
# MODEL DETAILS
# ============================================================================
st.markdown("### ⚙️ Model Configuration")

col_m1, col_m2 = st.columns(2)

with col_m1:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px; padding: 1.5rem;">
        <h4 style="color: #58A6FF; margin-top: 0;">Model Architecture</h4>
        <table style="width: 100%; color: #C9D1D9;">
            <tr><td style="color: #8B949E; padding: 4px 0;">Algorithm</td>
                <td style="text-align: right;">XGBoost</td></tr>
            <tr><td style="color: #8B949E; padding: 4px 0;">Objective</td>
                <td style="text-align: right;">Binary Logistic</td></tr>
            <tr><td style="color: #8B949E; padding: 4px 0;">Tree Method</td>
                <td style="text-align: right;">Histogram</td></tr>
            <tr><td style="color: #8B949E; padding: 4px 0;">Imbalance Handling</td>
                <td style="text-align: right;">scale_pos_weight</td></tr>
            <tr><td style="color: #8B949E; padding: 4px 0;">Validation Split</td>
                <td style="text-align: right;">Time-based (80/20)</td></tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

with col_m2:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px; padding: 1.5rem;">
        <h4 style="color: #BC8CFF; margin-top: 0;">Hyperparameters</h4>
        <table style="width: 100%; color: #C9D1D9;">
            <tr><td style="color: #8B949E; padding: 4px 0;">n_estimators</td>
                <td style="text-align: right;">500</td></tr>
            <tr><td style="color: #8B949E; padding: 4px 0;">max_depth</td>
                <td style="text-align: right;">8</td></tr>
            <tr><td style="color: #8B949E; padding: 4px 0;">learning_rate</td>
                <td style="text-align: right;">0.05</td></tr>
            <tr><td style="color: #8B949E; padding: 4px 0;">subsample</td>
                <td style="text-align: right;">0.8</td></tr>
            <tr><td style="color: #8B949E; padding: 4px 0;">colsample_bytree</td>
                <td style="text-align: right;">0.8</td></tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# PREDICTION DISTRIBUTION (if data available)
# ============================================================================
if df is not None and "fraud_probability" in df.columns and "isFraud" in df.columns:
    st.markdown("---")
    st.markdown("### 📊 Prediction Distribution by Actual Class")

    fig_dist = go.Figure()

    # Legitimate
    legit = df[df["isFraud"] == 0]["fraud_probability"]
    fig_dist.add_trace(go.Histogram(
        x=legit, nbinsx=100,
        marker_color="#3FB950", opacity=0.6,
        name=f"Legitimate (n={len(legit):,})",
    ))

    # Fraud
    fraud = df[df["isFraud"] == 1]["fraud_probability"]
    fig_dist.add_trace(go.Histogram(
        x=fraud, nbinsx=100,
        marker_color="#FF1744", opacity=0.6,
        name=f"Fraud (n={len(fraud):,})",
    ))

    fig_dist.update_layout(
        barmode="overlay",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        xaxis=dict(title="Predicted Fraud Probability", gridcolor="#21262D"),
        yaxis=dict(title="Count", gridcolor="#21262D"),
        height=400,
        margin=dict(l=40, r=20, t=20, b=40),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1, font_color="white"
        ),
    )
    st.plotly_chart(fig_dist, use_container_width=True)
