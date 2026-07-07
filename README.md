# 🛡️ Adaptive Fraud Investigation Prioritization System

> **AI-powered fraud case prioritization that goes beyond simple fraud scores.**  
> Multi-factor business priority engine for fraud analysts, built with XGBoost, SHAP, NetworkX, and Streamlit.

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-FF6600?logo=xgboost)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)](https://shap.readthedocs.io)

---

## 🎯 Problem Statement

Every day, thousands of transactions are flagged by fraud detection systems. Investigators cannot manually review all of them — many alerts are false positives, and some high-risk fraud gets reviewed too late. **Current systems often prioritize only by fraud score.**

## 💡 Solution

An AI system that decides **which fraud cases should investigators review first**, considering:

| Factor | Description |
|:---|:---|
| 💰 Transaction Amount | Higher amounts = higher priority |
| 👤 Customer Lifetime Value | Protect valuable customers first |
| 📊 Previous Fraud History | Repeat offenders get escalated |
| 🏪 Merchant Risk | High-risk merchant categories |
| 🌍 Geographic Anomaly | Impossible travel, foreign IPs |
| ⚡ Velocity | Rapid successive transactions |
| 🕸️ Fraud Network | Connected to known fraudsters |
| 🔍 Explainability | SHAP-based human-readable reasons |

## 📋 Sample Output

```
Case #19234
Fraud Risk: 84%
Business Impact: High
Customer Value: Platinum Member

Reason:
  • Device never seen before
  • Rapid successive transactions detected
  • Transaction from a different country than usual
  • Merchant has high historical fraud rate

Priority: ★★★★★ Critical
Recommended Action: 🚫 Block Card
```

---

## 🏗️ Architecture

```
Raw Transactions → Data Cleaning → Feature Engineering → Fraud Model → Priority Engine → Dashboard
                                          │                    │              │
                                    11 Feature               XGBoost        Multi-factor
                                    Categories               + SHAP         Business Score
```

### 3-Tier Enterprise Feature Architecture

| Tier | Category | Source |
|:---|:---|:---|
| **Tier 1** | Data-Derived | Computed from IEEE-CIS dataset |
| **Tier 2** | Business-Rule | Configurable assumptions & thresholds |
| **Tier 3** | ML-Generated | XGBoost predictions + SHAP explanations |

---

## 🧠 Priority Engine (Main Innovation)

```
Priority Score =
    0.50 × Fraud Probability +
    0.20 × Estimated Financial Loss +
    0.10 × Merchant Risk Score +
    0.10 × Customer Value Score +
    0.05 × Velocity Score +
    0.05 × Device Risk Score
```

| Score | Priority | Action |
|:---|:---|:---|
| 90+ | ★★★★★ Critical | 🚫 Block Card |
| 75-90 | ★★★★ High | 🔍 Immediate Investigation |
| 55-75 | ★★★ Medium | 🔐 OTP Verification |
| <55 | ★★ Low | ✅ Approve |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- IEEE-CIS Fraud Detection Dataset (place in `dataset/` folder)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/fraud-detection.git
cd fraud-detection

# Install dependencies
pip install -r requirements.txt
```

### Run EDA Report
```bash
python eda_report.py
```

### Train the Model
```bash
python -m src.model_training
```

### Launch Dashboard
```bash
streamlit run app.py
```

---

## 📊 Dashboard Pages

1. **📊 Dashboard Overview** — KPIs, priority distribution, investigation queue
2. **🔍 Case Investigation** — Deep-dive with SHAP explanations
3. **🕸️ Fraud Network** — NetworkX graph visualization
4. **📈 Model Performance** — ROC/PR curves, feature importance

---

## 📁 Project Structure

```
Fraud Detection/
├── dataset/                      # IEEE-CIS CSV files
├── data/processed/               # Engineered features
├── models/                       # Saved XGBoost model
├── src/
│   ├── config.py                 # All constants & business rules
│   ├── data_loader.py            # Load & merge datasets
│   ├── feature_engineering.py    # 11 feature categories
│   ├── model_training.py         # XGBoost training pipeline
│   ├── priority_engine.py        # Business priority scoring
│   ├── explainability.py         # SHAP explanations
│   ├── fraud_network.py          # NetworkX analysis
│   └── database.py               # SQLite operations
├── pages/                        # Streamlit dashboard pages
├── app.py                        # Main Streamlit entry point
├── eda_report.py                 # EDA report script
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

| Component | Technology |
|:---|:---|
| **Language** | Python 3.9+ |
| **ML Model** | XGBoost |
| **Explainability** | SHAP (TreeExplainer) |
| **Network Analysis** | NetworkX + Louvain |
| **Dashboard** | Streamlit |
| **Visualization** | Plotly |
| **Database** | SQLite |
| **Data Processing** | Pandas, NumPy, Scikit-learn |

---

## 📄 Dataset

**IEEE-CIS Fraud Detection Dataset** from Kaggle

| File | Rows | Columns |
|:---|:---|:---|
| train_transaction.csv | 590,540 | 394 |
| train_identity.csv | 144,233 | 41 |
| test_transaction.csv | ~506,691 | 393 |
| test_identity.csv | ~141,907 | 41 |

---

## 🤝 Why Companies Use This

> Fraud detection teams care more about **which alerts deserve attention** than simply predicting fraud.

This system mirrors how enterprise fraud platforms work at banks like American Express, JPMorgan, and PayPal — prioritizing by business impact, not just model confidence.

---

## 📜 License

MIT License
