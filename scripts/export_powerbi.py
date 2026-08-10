"""
Export Fraud Detection Data for Power BI Dashboard.

Converts the Python pickle data into clean CSV files
that Power BI Desktop can directly import.

Usage:
    python export_powerbi.py
"""

import sys
import os
import io
import warnings
warnings.filterwarnings("ignore")

# Fix Unicode encoding for Windows console
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Add project root to path (one level up from scripts/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np

from src.config import PROCESSED_DIR
from src.priority_engine import compute_priority_scores
from src.fraud_network import (
    build_fraud_network, detect_communities,
    compute_network_features, get_fraud_subgraph
)

# Output directory
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "powerbi_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def safe_cols(df, cols):
    """Return only columns that exist in the dataframe."""
    return [c for c in cols if c in df.columns]


def export_transactions(df):
    """Export the main transactions fact table."""
    print("\n[1/6] Exporting transactions.csv ...")

    # Add time features
    if "TransactionDT" in df.columns:
        import datetime
        START_DATE = pd.Timestamp("2017-12-01")
        dt_series = START_DATE + pd.to_timedelta(df["TransactionDT"], unit="s")
        df["transaction_hour"] = dt_series.dt.hour
        df["transaction_day"] = dt_series.dt.dayofweek
        df["transaction_date"] = dt_series.dt.date.astype(str)
        df["is_weekend"] = (dt_series.dt.dayofweek >= 5).astype(int)

    desired_cols = [
        "TransactionID", "TransactionAmt", "TransactionDT",
        "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
        "P_emaildomain", "R_emaildomain",
        "isFraud", "fraud_probability",
        "priority_score", "priority_level", "priority_label", "recommended_action",
        "estimated_financial_loss", "customer_tier", "customer_trust_score",
        "customer_clv_score", "fraud_severity",
        "score_fraud_probability", "score_financial_loss",
        "score_merchant_risk", "score_customer_value",
        "score_velocity", "score_device_risk",
        "merchant_fraud_rate", "merchant_fraud_rate_smooth",
        "velocity_score", "spending_deviation",
        "is_night_transaction", "country_change_flag", "card_testing_flag",
        "device_trust_normalized", "browser_risk",
        "transaction_date", "is_weekend",
        "transaction_hour", "transaction_day",
    ]

    export_cols = safe_cols(df, desired_cols)
    out = df[export_cols].copy()
    # Round amounts to 2 decimal places
    for col in ["TransactionAmt", "estimated_financial_loss"]:
        if col in out.columns:
            out[col] = out[col].round(2)
    # Round probabilities and scores to 4 decimal places
    for col in ["fraud_probability", "priority_score", "score_fraud_probability",
                "score_financial_loss", "score_merchant_risk", "score_customer_value",
                "score_velocity", "score_device_risk", "merchant_fraud_rate",
                "merchant_fraud_rate_smooth", "device_trust_normalized", "browser_risk",
                "velocity_score", "spending_deviation", "customer_trust_score",
                "customer_clv_score"]:
        if col in out.columns:
            out[col] = out[col].round(4)
    path = os.path.join(OUTPUT_DIR, "transactions.csv")
    out.to_csv(path, index=False)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"    ✓ {len(out):,} rows, {len(export_cols)} columns, {size_mb:.1f} MB")
    return path


def export_network(df):
    """Export network nodes, edges, and community summary."""
    print("\n[2/6] Building fraud network ...")
    high_risk = df[df["fraud_probability"] >= 0.3].nlargest(5000, "fraud_probability")
    G = build_fraud_network(high_risk, max_edges=10000)
    partition = detect_communities(G)
    network_df = compute_network_features(G, partition)

    # --- Nodes ---
    print("\n[3/6] Exporting network_nodes.csv ...")
    path_nodes = os.path.join(OUTPUT_DIR, "network_nodes.csv")
    network_df.to_csv(path_nodes, index=False)
    size_mb = os.path.getsize(path_nodes) / (1024 * 1024)
    print(f"    ✓ {len(network_df):,} nodes, {size_mb:.2f} MB")

    # --- Edges ---
    print("\n[4/6] Exporting network_edges.csv ...")
    edges_data = []
    for u, v, data in G.edges(data=True):
        edges_data.append({
            "source": u,
            "target": v,
            "weight": data.get("weight", 1)
        })
    edges_df = pd.DataFrame(edges_data)
    path_edges = os.path.join(OUTPUT_DIR, "network_edges.csv")
    edges_df.to_csv(path_edges, index=False)
    size_mb = os.path.getsize(path_edges) / (1024 * 1024)
    print(f"    ✓ {len(edges_df):,} edges, {size_mb:.2f} MB")

    # --- Community Summary ---
    print("\n[5/6] Exporting community_summary.csv ...")
    if not network_df.empty and "community_id" in network_df.columns:
        comm = network_df.groupby("community_id").agg(
            node_count=("entity_value", "count"),
            total_tx=("tx_count", "sum"),
            total_fraud=("fraud_count", "sum"),
            avg_fraud_rate=("community_fraud_rate", "mean"),
            avg_degree_centrality=("degree_centrality", "mean"),
        ).reset_index()
        comm = comm.sort_values("avg_fraud_rate", ascending=False)
    else:
        comm = pd.DataFrame(columns=[
            "community_id", "node_count", "total_tx",
            "total_fraud", "avg_fraud_rate", "avg_degree_centrality"
        ])

    path_comm = os.path.join(OUTPUT_DIR, "community_summary.csv")
    comm.to_csv(path_comm, index=False)
    size_mb = os.path.getsize(path_comm) / (1024 * 1024)
    print(f"    ✓ {len(comm):,} communities, {size_mb:.2f} MB")

    return path_nodes, path_edges, path_comm


def export_priority_summary(df):
    """Export aggregated priority-level statistics."""
    print("\n[6/6] Exporting priority_summary.csv & model_performance.csv ...")

    # Priority summary
    summary_rows = []
    for level in ["critical", "high", "medium", "low"]:
        subset = df[df["priority_level"] == level]
        summary_rows.append({
            "priority_level": level,
            "count": len(subset),
            "pct": len(subset) / len(df) * 100 if len(df) > 0 else 0,
            "avg_fraud_probability": subset["fraud_probability"].mean() if len(subset) > 0 else 0,
            "avg_transaction_amt": subset["TransactionAmt"].mean() if len(subset) > 0 else 0,
            "total_estimated_loss": subset["estimated_financial_loss"].sum() if "estimated_financial_loss" in subset.columns and len(subset) > 0 else 0,
        })

    priority_df = pd.DataFrame(summary_rows)
    path_pri = os.path.join(OUTPUT_DIR, "priority_summary.csv")
    priority_df.to_csv(path_pri, index=False)
    print(f"    ✓ priority_summary.csv: {len(priority_df)} rows")

    # Model performance at various thresholds
    if "isFraud" in df.columns:
        perf_rows = []
        y_true = df["isFraud"].values
        y_prob = df["fraud_probability"].values

        for thresh in np.arange(0.1, 1.0, 0.1):
            y_pred = (y_prob >= thresh).astype(int)
            tp = int(((y_pred == 1) & (y_true == 1)).sum())
            fp = int(((y_pred == 1) & (y_true == 0)).sum())
            tn = int(((y_pred == 0) & (y_true == 0)).sum())
            fn = int(((y_pred == 0) & (y_true == 1)).sum())

            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-9)

            perf_rows.append({
                "threshold": round(thresh, 1),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
                "true_positives": tp,
                "false_positives": fp,
                "true_negatives": tn,
                "false_negatives": fn,
            })

        perf_df = pd.DataFrame(perf_rows)
        path_perf = os.path.join(OUTPUT_DIR, "model_performance.csv")
        perf_df.to_csv(path_perf, index=False)
        print(f"    ✓ model_performance.csv: {len(perf_df)} rows")

        # Also export overall model summary with AUC scores
        from sklearn.metrics import roc_auc_score, average_precision_score
        try:
            auc_roc = roc_auc_score(y_true, y_prob)
            auc_pr = average_precision_score(y_true, y_prob)
        except Exception:
            auc_roc = 0
            auc_pr = 0

        model_summary = pd.DataFrame([{
            "metric": "AUC-ROC", "value": round(auc_roc, 4)
        }, {
            "metric": "AUC-PR", "value": round(auc_pr, 4)
        }, {
            "metric": "Total Transactions", "value": len(df)
        }, {
            "metric": "Fraud Count", "value": int(y_true.sum())
        }, {
            "metric": "Fraud Rate", "value": round(y_true.mean() * 100, 2)
        }])
        path_summary = os.path.join(OUTPUT_DIR, "model_summary.csv")
        model_summary.to_csv(path_summary, index=False)
        print(f"    ✓ model_summary.csv: {len(model_summary)} metrics (AUC-ROC={auc_roc:.4f})")
    else:
        print("    ⚠ isFraud column not found, skipping model_performance.csv")

    return path_pri


def main():
    print("=" * 60)
    print("  POWER BI DATA EXPORT")
    print("  Adaptive Fraud Investigation Prioritization System")
    print("=" * 60)

    # Load data
    val_path = os.path.join(PROCESSED_DIR, "val_with_predictions.pkl")
    if not os.path.exists(val_path):
        print("\n  ❌ No processed data found!")
        print("  Run: python -m src.model_training")
        sys.exit(1)

    print("\n  Loading data ...")
    df = pd.read_pickle(val_path)
    print(f"    Loaded {len(df):,} rows, {len(df.columns)} columns")

    # Ensure priority scores are computed
    if "priority_score" not in df.columns:
        df = compute_priority_scores(df)

    # Export all tables
    p1 = export_transactions(df)
    p2, p3, p4 = export_network(df)
    p5 = export_priority_summary(df)

    # Final summary
    print("\n" + "=" * 60)
    print("  ✓ EXPORT COMPLETE!")
    print("=" * 60)
    print(f"\n  Output directory: {OUTPUT_DIR}")
    print(f"\n  Files exported:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        fpath = os.path.join(OUTPUT_DIR, f)
        size = os.path.getsize(fpath) / 1024
        unit = "KB"
        if size > 1024:
            size /= 1024
            unit = "MB"
        print(f"    📄 {f:<30} {size:>8.1f} {unit}")

    print(f"\n  Next steps:")
    print(f"    1. Open Power BI Desktop")
    print(f"    2. Click 'Get Data' → 'Text/CSV'")
    print(f"    3. Navigate to: {OUTPUT_DIR}")
    print(f"    4. Load all 6 CSV files")
    print(f"    5. Start building your dashboard!")
    print()


if __name__ == "__main__":
    main()
