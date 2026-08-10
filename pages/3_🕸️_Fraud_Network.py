"""
🕸️ Fraud Network Analysis Page

Visualizes:
  - Interactive fraud network graph (Plotly)
  - Fraud clusters and communities
  - Network risk metrics
  - Entity connections
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import networkx as nx
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import PROCESSED_DIR, PRIORITY_COLORS
from src.priority_engine import compute_priority_scores
from src.fraud_network import (
    build_fraud_network, detect_communities,
    compute_network_features, get_fraud_subgraph
)

st.set_page_config(page_title="Fraud Network", page_icon="🕸️", layout="wide")


# ============================================================================
# LOAD DATA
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
def build_network(_df):
    """Build and cache the fraud network."""
    # Use high-risk transactions for network
    high_risk = _df[_df["fraud_probability"] >= 0.3].head(5000)
    G = build_fraud_network(high_risk, max_edges=10000)
    partition = detect_communities(G)
    network_df = compute_network_features(G, partition)
    fraud_subgraph = get_fraud_subgraph(G, min_fraud_rate=0.05)
    return G, partition, network_df, fraud_subgraph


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
               margin: 0;">🕸️ Fraud Network Analysis</h1>
    <p style="color: #8B949E; margin-top: 0.5rem; margin-bottom: 0;">
        NetworkX graph analysis revealing fraud rings and connected entities
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================================
# BUILD NETWORK
# ============================================================================
with st.spinner("Building fraud network graph..."):
    try:
        G, partition, network_df, fraud_subgraph = build_network(df)
        network_built = True
    except Exception as e:
        st.warning(f"Network analysis encountered an issue: {str(e)[:200]}")
        network_built = False

if not network_built:
    st.stop()


# ============================================================================
# NETWORK METRICS
# ============================================================================
col1, col2, col3, col4 = st.columns(4)

n_communities = len(set(partition.values())) if partition else 0

with col1:
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px;
                padding: 1rem; text-align: center;
                border-top: 3px solid #58A6FF;">
        <p style="color: #8B949E; font-size: 0.75rem; margin: 0;
                  text-transform: uppercase;">Total Nodes</p>
        <p style="color: #58A6FF; font-size: 2rem; font-weight: 800;
                  margin: 0;">{G.number_of_nodes():,}</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px;
                padding: 1rem; text-align: center;
                border-top: 3px solid #BC8CFF;">
        <p style="color: #8B949E; font-size: 0.75rem; margin: 0;
                  text-transform: uppercase;">Total Edges</p>
        <p style="color: #BC8CFF; font-size: 2rem; font-weight: 800;
                  margin: 0;">{G.number_of_edges():,}</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px;
                padding: 1rem; text-align: center;
                border-top: 3px solid #3FB950;">
        <p style="color: #8B949E; font-size: 0.75rem; margin: 0;
                  text-transform: uppercase;">Communities</p>
        <p style="color: #3FB950; font-size: 2rem; font-weight: 800;
                  margin: 0;">{n_communities:,}</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    fraud_nodes = len([n for n in G.nodes() if G.nodes[n].get("fraud_count", 0) > 0])
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #161B22, #21262D);
                border: 1px solid #30363D; border-radius: 12px;
                padding: 1rem; text-align: center;
                border-top: 3px solid #F85149;">
        <p style="color: #8B949E; font-size: 0.75rem; margin: 0;
                  text-transform: uppercase;">Fraud Nodes</p>
        <p style="color: #F85149; font-size: 2rem; font-weight: 800;
                  margin: 0;">{fraud_nodes:,}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ============================================================================
# INTERACTIVE NETWORK GRAPH (Plotly)
# ============================================================================
st.markdown("### 🌐 Interactive Fraud Network")

# Use fraud subgraph for visualization (smaller, more meaningful)
viz_graph = fraud_subgraph if fraud_subgraph.number_of_nodes() > 5 else G

# Limit nodes for performance
max_viz_nodes = 200
if viz_graph.number_of_nodes() > max_viz_nodes:
    # Keep highest degree nodes
    degrees = sorted(viz_graph.degree(), key=lambda x: x[1], reverse=True)
    top_nodes = [n for n, d in degrees[:max_viz_nodes]]
    viz_graph = viz_graph.subgraph(top_nodes).copy()

if viz_graph.number_of_nodes() > 0:
    # Layout
    try:
        pos = nx.spring_layout(viz_graph, k=1.5, iterations=50, seed=42)
    except Exception:
        pos = nx.random_layout(viz_graph, seed=42)

    # Edge traces
    edge_x, edge_y = [], []
    for edge in viz_graph.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color="#30363D"),
        hoverinfo="none",
        mode="lines",
        showlegend=False,
    )

    # Node traces
    node_x, node_y = [], []
    node_text, node_colors, node_sizes = [], [], []

    for node in viz_graph.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

        data = viz_graph.nodes[node]
        tx_count = data.get("tx_count", 0)
        fraud_count = data.get("fraud_count", 0)
        entity_type = data.get("entity_type", "unknown")

        fraud_rate = fraud_count / max(tx_count, 1)

        node_text.append(
            f"Entity: {node}<br>"
            f"Type: {entity_type}<br>"
            f"Transactions: {tx_count}<br>"
            f"Fraud: {fraud_count} ({fraud_rate:.1%})"
        )

        # Color by fraud rate
        if fraud_rate >= 0.5:
            node_colors.append("#FF1744")
        elif fraud_rate >= 0.2:
            node_colors.append("#FF9100")
        elif fraud_count > 0:
            node_colors.append("#FFEA00")
        else:
            node_colors.append("#58A6FF")

        # Size by transaction count
        node_sizes.append(max(8, min(30, tx_count * 2)))

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers",
        hoverinfo="text",
        text=node_text,
        marker=dict(
            color=node_colors,
            size=node_sizes,
            line=dict(width=1, color="#21262D"),
            opacity=0.9,
        ),
        showlegend=False,
    )

    fig_network = go.Figure(data=[edge_trace, node_trace])
    fig_network.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        height=600,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        annotations=[dict(
            text="🔴 High Fraud  🟠 Medium Fraud  🟡 Low Fraud  🔵 Clean",
            xref="paper", yref="paper", x=0.5, y=-0.02,
            showarrow=False, font=dict(size=12, color="#8B949E"),
        )],
    )

    st.caption(f"Visualizing the {viz_graph.number_of_nodes()} most highly connected nodes (optimized for performance).")
    st.plotly_chart(fig_network, use_container_width=True)
else:
    st.info("Not enough data to build a visualization. Try adjusting the fraud probability threshold.")

st.markdown("---")

# ============================================================================
# TOP RISKY ENTITIES TABLE
# ============================================================================
st.markdown("### 🎯 Highest Risk Entities")

if not network_df.empty:
    top_entities = network_df.nlargest(20, "fraud_neighbor_ratio")

    display_cols = [
        "entity_type", "entity_value", "tx_count", "fraud_count",
        "fraud_neighbor_ratio", "community_fraud_rate", "degree_centrality"
    ]
    available = [c for c in display_cols if c in top_entities.columns]

    display = top_entities[available].copy()
    display.columns = [c.replace("_", " ").title() for c in available]

    if "Fraud Neighbor Ratio" in display.columns:
        display["Fraud Neighbor Ratio"] = display["Fraud Neighbor Ratio"].apply(lambda x: f"{x:.1%}")
    if "Community Fraud Rate" in display.columns:
        display["Community Fraud Rate"] = display["Community Fraud Rate"].apply(lambda x: f"{x:.1%}")
    if "Degree Centrality" in display.columns:
        display["Degree Centrality"] = display["Degree Centrality"].apply(lambda x: f"{x:.4f}")

    st.dataframe(display, use_container_width=True, height=400)

# ============================================================================
# COMMUNITY ANALYSIS
# ============================================================================
st.markdown("### 🏘️ Community Analysis")

if not network_df.empty and "community_id" in network_df.columns:
    community_stats = network_df.groupby("community_id").agg(
        nodes=("entity_value", "count"),
        total_tx=("tx_count", "sum"),
        total_fraud=("fraud_count", "sum"),
        avg_fraud_rate=("community_fraud_rate", "mean"),
    ).reset_index()
    community_stats = community_stats.sort_values("avg_fraud_rate", ascending=False).head(15)

    fig_community = go.Figure(go.Bar(
        x=[f"Community {c}" for c in community_stats["community_id"]],
        y=community_stats["avg_fraud_rate"] * 100,
        marker_color=["#FF1744" if r > 0.3 else "#FF9100" if r > 0.1 else "#58A6FF"
                      for r in community_stats["avg_fraud_rate"]],
        text=[f"{r:.1%}" for r in community_stats["avg_fraud_rate"]],
        textposition="outside",
        textfont=dict(color="white"),
    ))
    fig_community.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        xaxis=dict(title="Community", gridcolor="#21262D"),
        yaxis=dict(title="Avg Fraud Rate (%)", gridcolor="#21262D"),
        height=350,
        margin=dict(l=40, r=20, t=20, b=60),
    )
    st.plotly_chart(fig_community, use_container_width=True)
