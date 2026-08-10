# 🛡️ Adaptive Fraud Investigation Prioritization System

> **AI-powered fraud case prioritization that goes beyond simple fraud scores.**  
> Multi-factor business priority engine for fraud analysts, built with XGBoost, SHAP, NetworkX, Streamlit & Power BI.

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-FF6600?logo=xgboost)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-F2C811?logo=powerbi&logoColor=black)](https://powerbi.microsoft.com)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)](https://shap.readthedocs.io)
[![NetworkX](https://img.shields.io/badge/NetworkX-Graph%20Analysis-orange)](https://networkx.org)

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

## 🧠 Priority Engine (Core Innovation)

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
| 80+ | 🔴 Critical | Block Card |
| 65-80 | 🟠 High | Immediate Investigation |
| 45-65 | 🟡 Medium | OTP Verification |
| <45 | 🟢 Low | Approve |

---

## 📊 Power BI Executive Dashboard

A 5-page interactive Power BI dashboard built for executive-level fraud monitoring and analyst decision-making.

| Page | Purpose |
|:---|:---|
| **Executive Summary** | High-level KPIs, priority distribution, fraud rate trends |
| **Transaction Analysis** | Scatter plots, risk breakdowns by product code & email domain |
| **Priority & Investigation** | Investigation queue table sorted by priority score |
| **Network Intelligence** | Graph-based community fraud detection visualization |
| **Model Performance** | ROC/AUC curves, confusion matrix, top 15 feature importance |

### Key Features
- **Dark premium theme** with gold accent navigation
- **AI-powered tooltips** — hover over any transaction to see *"Why Was This Flagged?"* with a full 6-factor score decomposition
- **Sentence-based tooltip explanations** on all charts for business-friendly context
- **Interactive cross-filtering** — click any bar, slice, or data point to filter the entire page
- **Info overlay** — built-in help panel accessible from every page

> 📥 The `.pbit` Power BI template is included in this repository. Download it and connect to your own data to explore the dashboard.

### Dashboard Screenshots

<p align="center">
  <img src="img/page1_executive_summary_1786032678015.jpg" width="48%" alt="Executive Summary"/>
  <img src="img/page2_transaction_analysis_1786032718498.jpg" width="48%" alt="Transaction Analysis"/>
</p>
<p align="center">
  <img src="img/page3_priority_investigation_1786032732152.jpg" width="48%" alt="Priority & Investigation"/>
  <img src="img/page4_network_intelligence_1786032743785.jpg" width="48%" alt="Network Intelligence"/>
</p>
<p align="center">
  <img src="img/page5_model_performance_1786032755052.jpg" width="48%" alt="Model Performance"/>
</p>

---

## 🖥️ Streamlit Interactive Dashboard

A 4-page Streamlit web app for real-time fraud investigation with live SHAP explanations and network graph exploration.

| Page | Purpose |
|:---|:---|
| 📊 **Dashboard Overview** | KPIs, priority distribution, investigation queue |
| 🔍 **Case Investigation** | Deep-dive into individual cases with SHAP explainability |
| 🕸️ **Fraud Network** | Interactive NetworkX graph visualization |
| 📈 **Model Performance** | ROC/PR curves, confusion matrix, feature importance |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- IEEE-CIS Fraud Detection Dataset ([Download from Kaggle](https://www.kaggle.com/c/ieee-fraud-detection/data)) — place files in `Dataset/` folder

### Installation

```bash
# Clone the repository
git clone https://github.com/yshubh12/Adaptive-Fraud-Investigation-Prioritization-System.git
cd Adaptive-Fraud-Investigation-Prioritization-System

# Install dependencies
pip install -r requirements.txt
```

### Run EDA Report
```bash
python scripts/eda_report.py
```

### Train the Model
```bash
python -m src.model_training
```

### Export Data for Power BI
```bash
python scripts/export_powerbi.py
```

### Launch Streamlit Dashboard
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
Fraud Detection/
├── app.py                        # Streamlit main entry point
├── pages/                        # Streamlit multi-page app
│   ├── 1_📊_Dashboard_Overview.py
│   ├── 2_🔍_Case_Investigation.py
│   ├── 3_🕸️_Fraud_Network.py
│   └── 4_📈_Model_Performance.py
├── src/                          # Core ML pipeline
│   ├── config.py                 # All constants & business rules
│   ├── data_loader.py            # Load & merge datasets
│   ├── feature_engineering.py    # 11 feature categories
│   ├── model_training.py         # XGBoost training pipeline
│   ├── priority_engine.py        # Business priority scoring
│   ├── explainability.py         # SHAP explanations
│   ├── fraud_network.py          # NetworkX graph analysis
│   └── database.py               # SQLite operations
├── scripts/                      # Utility scripts
│   ├── eda_report.py             # Exploratory data analysis
│   └── export_powerbi.py         # Export CSVs for Power BI
├── img/                          # Dashboard screenshots
├── Fraud_Investigation_Dashboard.pbit  # Power BI template
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note:** Large files like `Dataset/` (1.3GB), `models/` (trained XGBoost), and `data/processed/` (engineered features) are gitignored. Run the training pipeline to regenerate them locally.

---

## 🛠️ Tech Stack

| Component | Technology |
|:---|:---|
| **Language** | Python 3.9+ |
| **ML Model** | XGBoost (AUC-ROC: 87.51%) |
| **Explainability** | SHAP (TreeExplainer) |
| **Network Analysis** | NetworkX + Louvain Community Detection |
| **Web Dashboard** | Streamlit |
| **BI Dashboard** | Power BI (5-page dark theme) |
| **Visualization** | Plotly, Power BI DAX |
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

## 🔬 Model Performance

| Metric | Value |
|:---|:---|
| AUC-ROC | 87.51% |
| Precision (at 0.5) | 53.94% |
| Recall (at 0.5) | 40.06% |
| F1 Score (at 0.5) | 45.98% |

---

## 🤝 Why Companies Use This

> Fraud detection teams care more about **which alerts deserve attention** than simply predicting fraud.

This system mirrors how enterprise fraud platforms work at banks like American Express, JPMorgan, and PayPal — prioritizing by business impact, not just model confidence.

---

## 📜 License

MIT License
