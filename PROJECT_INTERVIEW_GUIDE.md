# 🛡️ Adaptive Fraud Investigation Prioritization System
## Comprehensive Project & Interview Guide

This document is designed to give you an in-depth understanding of every component in the Fraud Detection project. It serves as both a reference guide for your resume and a preparation cheat sheet for technical interviews.

---

## 1. Project Overview & Business Value

### The Core Problem
In enterprise fraud detection (like at banks or payment processors), ML models flag thousands of transactions daily. However, human investigation teams are small. They cannot review 10,000 cases a day. 
**Traditional approach:** Sort by fraud probability (e.g., 99% fraud score first).
**The flaw:** A 99% chance of a $5 fraud is less important than an 85% chance of a $50,000 fraud from a high-value client.

### The Solution
This project shifts from **Fraud Detection** to **Fraud Prioritization**. We built an engine that combines the ML fraud probability with business rules (transaction amount, customer lifetime value, network risk, velocity) to generate a **Priority Score (0-100)**. This tells the human investigator exactly *what* to look at first and *why*.

---

## 2. System Architecture (The 3-Tier Approach)

When an interviewer asks about your architecture, describe the **3-Tier Enterprise Feature Architecture**:

1. **Tier 1: Data-Derived Features (Raw Data)**
   - Extracted directly from the IEEE-CIS dataset.
   - Includes transaction amounts, timestamps, card types, and device information.
2. **Tier 2: Business-Rule Features (Context)**
   - Engineered rules based on business logic.
   - Includes Customer Lifetime Value (CLV), Trust Scores, Velocity metrics (e.g., transactions in the last hour), and Merchant Risk profiles.
3. **Tier 3: ML-Generated Features (Intelligence)**
   - **XGBoost:** Outputs the base `fraud_probability`.
   - **SHAP (SHapley Additive exPlanations):** Outputs the human-readable reasons *why* the model flagged it.
   - **NetworkX:** Outputs the `fraud_neighbor_ratio` (is this person connected to a known fraud ring?).

---

## 3. The Priority Engine (The Main Innovation)

This is the crown jewel of your project. If asked what makes this project unique, explain the weighted Priority Score formula:

```text
Priority Score = 
    (0.50 * Fraud Probability) + 
    (0.20 * Financial Loss Impact) + 
    (0.10 * Merchant Risk) + 
    (0.10 * Customer Value) + 
    (0.05 * Velocity Risk) + 
    (0.05 * Device Risk)
```

**Why these weights?**
- **50% Fraud Prob:** It still needs to be highly likely to be fraud.
- **20% Financial Loss:** Protect the bottom line.
- **10% Customer Value:** If a Platinum member is experiencing fraud, prioritize it to prevent customer churn.

---

## 4. Machine Learning: XGBoost & Imbalanced Data

**The Model:** `XGBClassifier`
**The Challenge:** Highly imbalanced data (only ~3.5% of the IEEE-CIS dataset is fraud).

### How we handled imbalance:
Instead of using SMOTE (which generates synthetic data that can distort real-world distributions), we used **Algorithm-Level Cost-Sensitive Learning**.
Specifically, we set the `scale_pos_weight` parameter in XGBoost.
`scale_pos_weight = Number of Negative Class / Number of Positive Class` (approx. 27.6).
This tells the algorithm to penalize misclassifying a fraud case 27 times more heavily than misclassifying a legitimate transaction.

### Cross-Validation:
We used **Time-Based Splitting** (80% train, 20% validation) based on the `TransactionDT` column. In fraud detection, you *never* use random K-Fold cross-validation because future data can leak into past training sets (data leakage). You must always predict the future using the past.

---

## 5. Explainable AI (XAI) with SHAP

Black-box models are useless to fraud investigators. If the system says "Block this card," the investigator needs to know why.

We used **SHAP `TreeExplainer`**:
1. It calculates the exact contribution (positive or negative) of every feature to the final prediction.
2. We map these SHAP values to human-readable text in `src/explainability.py`.
3. **Example Output:** Instead of showing `V313 = 45.2 (SHAP: +2.1)`, our system translates this to `🔴 Rapid successive transactions detected`.

---

## 6. Graph Analytics with NetworkX (Fraud Rings)

Fraudsters rarely act alone; they use shared devices, IPs, and cards.
We built a network graph where:
- **Nodes** = Entities (Cards, Devices, Emails)
- **Edges** = Transactions connecting them

**Algorithms used:**
- **Louvain Community Detection:** Groups nodes into clusters (communities) to identify fraud rings.
- **Degree Centrality:** Finds the most heavily used devices/cards.
- **Fraud Neighbor Ratio:** Calculates the percentage of a node's connections that have committed fraud.

---

## 7. Tech Stack Overview

- **Python:** Core language.
- **Pandas / NumPy:** Fast, vectorized data manipulation and memory downcasting (using `int8`/`float32` to fit 1.5GB of data in RAM).
- **XGBoost:** Gradient boosting framework for tabular data.
- **SHAP:** Model interpretability.
- **NetworkX:** Graph building and community detection.
- **Streamlit:** Rapid UI prototyping for the dashboard.
- **Plotly:** Interactive charts (Network graphs, SHAP waterfalls, ROC curves).

---

## 8. Common Interview Questions & Answers

### Q1: "Why did you choose XGBoost over Random Forest or Deep Learning?"
**Answer:** Deep Learning is often overkill for tabular data and requires massive amounts of tuning and data. Random Forest is good, but XGBoost (Gradient Boosting) sequentially builds trees to correct the errors of previous trees, leading to higher accuracy. XGBoost also natively handles missing values (which the IEEE dataset has a lot of) and has the `scale_pos_weight` parameter which perfectly solves our class imbalance issue.

### Q2: "How did you prevent data leakage?"
**Answer:** Two ways. First, I used Time-Based splitting (predicting the last 20% of time using the first 80%) rather than random train_test_split. Second, when engineering features like "Merchant Fraud Rate" or "Velocity", I ensured these were calculated strictly up to the point of the transaction, never looking ahead into the future.

### Q3: "What happens if a feature is missing in production?"
**Answer:** XGBoost natively handles missing values by learning a default direction in the tree splits. However, for our Priority Engine math, we fill missing values with the median from the training set to ensure the score calculation doesn't fail.

### Q4: "How does SHAP actually work?"
**Answer:** SHAP is based on game theory (Shapley values). It evaluates the model's prediction by looking at all possible combinations of features. It essentially asks, "What was the prediction with feature X, compared to the average prediction without feature X?" to assign a specific numerical contribution to every single feature for a specific transaction.

### Q5: "How does your NetworkX implementation find fraud rings?"
**Answer:** It builds a bipartite-style graph connecting transactions to devices, cards, and emails. We run the Louvain community detection algorithm to partition the network into dense subgraphs. If a community has a high average fraud rate, any new transaction connecting to that community is immediately flagged as high risk via the `fraud_neighbor_ratio` feature.

---

## 9. How to Train the Model Yourself

You can now train the model while watching its progress. The script has been updated with checkpoints.

**Command to run:**
```powershell
.\venv\Scripts\python.exe -m src.model_training
```

**What to expect:**
1. **Steps 1-3 (Data Loading & Feature Engineering):** This takes a few minutes. 
2. **Checkpointing:** Once Step 3 finishes, it saves a checkpoint file (`data/processed/train_features_checkpoint.pkl`). If you ever need to re-run the script, it will load this file in 5 seconds instead of re-calculating everything!
3. **Step 6 (Training):** You will see XGBoost output progress every 50 trees.
4. **Step 7:** Model saves, and you can immediately run `streamlit run app.py` to view the dashboard!
