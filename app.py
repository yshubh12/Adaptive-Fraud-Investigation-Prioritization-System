"""
Adaptive Fraud Investigation Prioritization System
Main Streamlit Application

A premium fraud analyst dashboard that prioritizes cases
using multi-factor business priority scoring.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    PAGE_TITLE, PAGE_ICON, LAYOUT, DASHBOARD_THEME,
    PRIORITY_COLORS, PRIORITY_LABELS
)

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout=LAYOUT,
    initial_sidebar_state="expanded",
)

# ============================================================================
# CUSTOM CSS — Premium Dark Theme
# ============================================================================
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1117 0%, #161B22 100%);
        border-right: 1px solid #21262D;
    }
    [data-testid="stSidebar"] .stMarkdown h1 {
        color: #58A6FF;
        font-size: 1.3rem;
        font-weight: 700;
    }

    /* Main content area */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 100%;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #161B22 0%, #21262D 100%);
        border: 1px solid #30363D;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }
    .metric-card:hover {
        border-color: #58A6FF;
        box-shadow: 0 4px 16px rgba(88, 166, 255, 0.15);
        transform: translateY(-2px);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8B949E;
        margin: 0;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Priority badge */
    .priority-critical {
        background: linear-gradient(135deg, #FF1744 0%, #D50000 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
        display: inline-block;
    }
    .priority-high {
        background: linear-gradient(135deg, #FF9100 0%, #FF6D00 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
        display: inline-block;
    }
    .priority-medium {
        background: linear-gradient(135deg, #FFEA00 0%, #FFD600 100%);
        color: #1A1A1A;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
        display: inline-block;
    }
    .priority-low {
        background: linear-gradient(135deg, #00E676 0%, #00C853 100%);
        color: #1A1A1A;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
        display: inline-block;
    }

    /* Case card */
    .case-card {
        background: linear-gradient(135deg, #161B22 0%, #1C2128 100%);
        border: 1px solid #30363D;
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        transition: all 0.3s ease;
    }
    .case-card:hover {
        border-color: #58A6FF;
        box-shadow: 0 8px 24px rgba(88, 166, 255, 0.15);
    }
    .case-card-critical {
        border-left: 4px solid #FF1744;
    }
    .case-card-high {
        border-left: 4px solid #FF9100;
    }
    .case-card-medium {
        border-left: 4px solid #FFEA00;
    }
    .case-card-low {
        border-left: 4px solid #00E676;
    }

    /* Score gauge */
    .score-gauge {
        text-align: center;
        padding: 0.5rem;
    }
    .score-value {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF1744, #FF9100);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Reason bullets */
    .reason-bullet {
        background: rgba(88, 166, 255, 0.08);
        border-left: 3px solid #58A6FF;
        padding: 8px 12px;
        margin: 6px 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
    }
    .reason-bullet-high {
        border-left-color: #FF1744;
        background: rgba(255, 23, 68, 0.08);
    }
    .reason-bullet-medium {
        border-left-color: #FF9100;
        background: rgba(255, 145, 0, 0.08);
    }

    /* Table styling */
    .dataframe {
        font-size: 0.85rem;
    }

    /* Header */
    .dashboard-header {
        background: linear-gradient(135deg, #0D1117 0%, #161B22 50%, #1C2128 100%);
        border: 1px solid #21262D;
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.4);
    }
    .dashboard-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #58A6FF, #BC8CFF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .dashboard-subtitle {
        color: #8B949E;
        font-size: 1rem;
        margin-top: 0.5rem;
    }

    /* Action button */
    .action-btn {
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.5rem;
        transition: all 0.2s;
    }

    /* Animated glow for critical items */
    @keyframes pulse-glow {
        0% { box-shadow: 0 0 5px rgba(255, 23, 68, 0.3); }
        50% { box-shadow: 0 0 20px rgba(255, 23, 68, 0.6); }
        100% { box-shadow: 0 0 5px rgba(255, 23, 68, 0.3); }
    }
    .critical-glow {
        animation: pulse-glow 2s infinite;
    }

    /* Streamlit metric override */
    [data-testid="stMetricValue"] {
        font-family: 'Inter', sans-serif;
        font-weight: 700;
    }
    [data-testid="stMetricLabel"] {
        font-family: 'Inter', sans-serif;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown("# 🛡️ Fraud Investigator")
    st.markdown("---")
    st.markdown("### Navigation")
    st.markdown("""
    Use the pages in the sidebar to navigate:
    
    - 📊 **Dashboard Overview** — KPIs & queue
    - 🔍 **Case Investigation** — Deep dive
    - 🕸️ **Fraud Network** — Graph analysis
    - 📈 **Model Performance** — Metrics
    """)

    st.markdown("---")
    st.markdown("### System Status")

    # Check if model exists
    from src.config import MODEL_PATH, PROCESSED_DIR
    model_exists = os.path.exists(MODEL_PATH)
    data_exists = os.path.exists(os.path.join(PROCESSED_DIR, "val_with_predictions.pkl"))

    if model_exists:
        st.success("✅ Model: Trained")
    else:
        st.error("❌ Model: Not trained")
        st.info("Run: `python -m src.model_training`")

    if data_exists:
        st.success("✅ Data: Processed")
    else:
        st.warning("⚠️ Data: Not processed")

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#8B949E; font-size:0.75rem;'>"
        "Adaptive Fraud Investigation<br>Prioritization System v1.0"
        "</div>",
        unsafe_allow_html=True
    )


# ============================================================================
# MAIN PAGE — Landing / Home
# ============================================================================

# Header
st.markdown("""
<div class="dashboard-header">
    <h1 class="dashboard-title">🛡️ Adaptive Fraud Investigation Prioritization System</h1>
    <p class="dashboard-subtitle">
        AI-powered fraud case prioritization beyond simple fraud scores.
        Multi-factor business priority engine for fraud analysts.
    </p>
</div>
""", unsafe_allow_html=True)

# Quick stats from processed data
if data_exists:
    df = pd.read_pickle(os.path.join(PROCESSED_DIR, "val_with_predictions.pkl"))

    # Ensure priority scores are computed for accurate metrics (same as Dashboard Overview)
    from src.priority_engine import compute_priority_scores
    if "priority_score" not in df.columns:
        df = compute_priority_scores(df)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Total Cases</p>
            <p class="metric-value" style="color: #58A6FF;">{len(df):,}</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        fraud_rate = df["fraud_probability"].mean() * 100
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Avg Fraud Risk</p>
            <p class="metric-value" style="color: #F85149;">{fraud_rate:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        if "priority_score" in df.columns:
            critical = (df["priority_level"] == "critical").sum()
        else:
            critical = (df["fraud_probability"] > 0.9).sum()
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Critical Cases</p>
            <p class="metric-value" style="color: #FF1744;">{critical:,}</p>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        if "estimated_financial_loss" in df.columns:
            total_loss = df["estimated_financial_loss"].sum()
        else:
            total_loss = (df["TransactionAmt"] * df["fraud_probability"]).sum()
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Est. Exposure</p>
            <p class="metric-value" style="color: #D29922;">${total_loss:,.0f}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Architecture diagram
    st.markdown("### 🏗️ System Architecture")
    st.markdown("""
    ```
    Raw Transactions → Data Cleaning → Feature Engineering → Fraud Model → Priority Engine → Dashboard
         │                                    │                    │              │
         └──── IEEE-CIS Dataset ──────────────┘                    │              │
                                              ┌────────────────────┘              │
                                              ▼                                   ▼
                                        XGBoost + SHAP                    Business Priority
                                        (Fraud Score)                    (Multi-factor Score)
    ```
    """)

    st.markdown("### 📌 Navigate to pages using the sidebar to explore the system.")

else:
    st.warning("### ⚠️ Model not trained yet")
    st.markdown("""
    To get started, run the training pipeline:
    
    ```bash
    pip install -r requirements.txt
    python -m src.model_training
    ```
    
    This will:
    1. Load the IEEE-CIS dataset
    2. Engineer 40+ business features
    3. Train XGBoost fraud detection model
    4. Generate predictions for the dashboard
    """)
