"""
SQLite Database Operations for Fraud Investigation System.

Stores:
  - Processed fraud cases with priority scores
  - Investigation status and analyst decisions
  - Audit trail of actions taken
"""

import sqlite3
import pandas as pd
import os
import json
from datetime import datetime

from src.config import DB_PATH


def get_connection():
    """Get SQLite database connection."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database():
    """Create database tables if they don't exist."""
    conn = get_connection()
    cursor = conn.cursor()

    # Fraud cases table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS fraud_cases (
            case_id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id INTEGER UNIQUE,
            transaction_amt REAL,
            fraud_probability REAL,
            priority_score REAL,
            priority_level TEXT,
            priority_label TEXT,
            recommended_action TEXT,
            estimated_loss REAL,
            customer_tier TEXT,
            customer_trust_score REAL,
            merchant_fraud_rate REAL,
            velocity_score REAL,
            device_risk_score REAL,
            network_risk_score REAL,
            shap_reasons TEXT,
            investigator_summary TEXT,
            investigation_status TEXT DEFAULT 'pending',
            assigned_analyst TEXT,
            analyst_decision TEXT,
            analyst_notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Investigation actions audit trail
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS investigation_actions (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER,
            action_type TEXT,
            action_by TEXT,
            notes TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (case_id) REFERENCES fraud_cases(case_id)
        )
    """)

    # System metrics table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS system_metrics (
            metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
            metric_name TEXT,
            metric_value REAL,
            recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()
    print(f"  ✓ Database initialized at {DB_PATH}")


def insert_fraud_cases(df: pd.DataFrame):
    """
    Insert fraud cases into the database.
    
    Args:
        df: DataFrame with prioritized fraud cases
    """
    conn = get_connection()

    cases_inserted = 0
    for _, row in df.iterrows():
        try:
            conn.execute("""
                INSERT OR REPLACE INTO fraud_cases (
                    transaction_id, transaction_amt, fraud_probability,
                    priority_score, priority_level, priority_label,
                    recommended_action, estimated_loss, customer_tier,
                    customer_trust_score, velocity_score,
                    investigation_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
            """, (
                int(row.get("TransactionID", 0)),
                float(row.get("TransactionAmt", 0)),
                float(row.get("fraud_probability", 0)),
                float(row.get("priority_score", 0)),
                str(row.get("priority_level", "low")),
                str(row.get("priority_label", "★★ Low")),
                str(row.get("recommended_action", "✅ Approve")),
                float(row.get("estimated_financial_loss", 0)),
                str(row.get("customer_tier", "Bronze Member")),
                float(row.get("customer_trust_score", 100)),
                float(row.get("velocity_score", 0)),
            ))
            cases_inserted += 1
        except Exception as e:
            continue

    conn.commit()
    conn.close()
    print(f"  ✓ Inserted {cases_inserted} cases into database")


def get_fraud_cases(
    priority_level: str = None,
    status: str = None,
    limit: int = 100,
    offset: int = 0
) -> pd.DataFrame:
    """Query fraud cases with optional filters."""
    conn = get_connection()

    query = "SELECT * FROM fraud_cases WHERE 1=1"
    params = []

    if priority_level:
        query += " AND priority_level = ?"
        params.append(priority_level)

    if status:
        query += " AND investigation_status = ?"
        params.append(status)

    query += " ORDER BY priority_score DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    return df


def update_case_status(
    case_id: int,
    status: str,
    analyst: str = "System",
    decision: str = None,
    notes: str = None
):
    """Update investigation status for a case."""
    conn = get_connection()

    conn.execute("""
        UPDATE fraud_cases
        SET investigation_status = ?,
            assigned_analyst = ?,
            analyst_decision = ?,
            analyst_notes = ?,
            updated_at = CURRENT_TIMESTAMP
        WHERE case_id = ?
    """, (status, analyst, decision, notes, case_id))

    # Log action
    conn.execute("""
        INSERT INTO investigation_actions (case_id, action_type, action_by, notes)
        VALUES (?, ?, ?, ?)
    """, (case_id, status, analyst, notes))

    conn.commit()
    conn.close()


def get_dashboard_stats() -> dict:
    """Get aggregate statistics for the dashboard overview."""
    conn = get_connection()

    stats = {}

    # Total cases
    result = conn.execute("SELECT COUNT(*) FROM fraud_cases").fetchone()
    stats["total_cases"] = result[0]

    # By priority
    for level in ["critical", "high", "medium", "low"]:
        result = conn.execute(
            "SELECT COUNT(*) FROM fraud_cases WHERE priority_level = ?",
            (level,)
        ).fetchone()
        stats[f"{level}_count"] = result[0]

    # By status
    for status in ["pending", "investigating", "resolved", "dismissed"]:
        result = conn.execute(
            "SELECT COUNT(*) FROM fraud_cases WHERE investigation_status = ?",
            (status,)
        ).fetchone()
        stats[f"status_{status}"] = result[0]

    # Financial metrics
    result = conn.execute(
        "SELECT SUM(estimated_loss), AVG(fraud_probability), AVG(priority_score) "
        "FROM fraud_cases"
    ).fetchone()
    stats["total_estimated_loss"] = result[0] or 0
    stats["avg_fraud_probability"] = result[1] or 0
    stats["avg_priority_score"] = result[2] or 0

    conn.close()
    return stats


def get_case_by_id(transaction_id: int) -> dict:
    """Get a single case by transaction ID."""
    conn = get_connection()
    result = conn.execute(
        "SELECT * FROM fraud_cases WHERE transaction_id = ?",
        (transaction_id,)
    ).fetchone()
    conn.close()

    if result:
        return dict(result)
    return None


if __name__ == "__main__":
    print("\n=== Database Test ===\n")
    initialize_database()
    print(f"Database created at: {DB_PATH}")
