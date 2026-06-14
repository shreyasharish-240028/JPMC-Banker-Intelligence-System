# JPMC Banker Intelligence System
### Next-Best-Product Engine · Portfolio Anomaly Detection · Banker Brief Dashboard

---

## Overview

This project replicates the AI-driven client growth signal system JPMorgan Chase's Commercial Bank deployed to deliver **$100M in banker-facing business value** — built as a dual-module end-to-end data science pipeline covering product propensity scoring, portfolio anomaly detection, and a live banker intelligence dashboard.

The system is designed to answer two questions bankers ask every day:
- **Which product should I offer this client next?**
- **Which clients are showing early signs of disengagement?**

---

## Business Context

JPMorgan Chase's 2025 Investor Day materials highlight AI-driven personalization, credit decisioning, and anomaly detection as core priorities. At the Commercial Bank, AI growth signals and product suggestions published directly to bankers delivered measurable eight-figure business impact. This project builds the data science infrastructure behind that system from scratch.

---

## Architecture

```
jpmc-banker-intelligence/
│
├── src/
│   ├── data_generator.py      # Synthetic commercial banking client data (1,000 clients, 30 features)
│   ├── etl_pipeline.py        # Extract → Clean → Transform → Load into MySQL
│   ├── propensity_model.py    # XGBoost NBP engine + MLflow tracking + A/B test
│   ├── anomaly_detector.py    # Isolation Forest + LOF portfolio risk detection
│   └── shap_explainer.py      # SHAP-based model explainability
│
├── dashboard/
│   └── app.py                 # Streamlit banker brief dashboard (5 pages)
│
├── sql/
│   └── schema.sql             # Normalized MySQL schema (4 tables, 3 views)
│
├── data/
│   ├── raw/                   # Generated client portfolio CSV
│   └── processed/             # Cleaned data, anomaly results, visualizations
│
└── mlruns/                    # MLflow experiment tracking logs
```

---

## Module 1 — Next-Best-Product Propensity Engine
*Maps to: CIB Data Scientist Role (210753505)*

### What it does
Predicts which of 5 banking products (Treasury Services, Revolving Credit, Trade Finance, Payment Solutions, Commercial Mortgage) each commercial client is most likely to adopt next, and publishes ranked recommendations to the banker dashboard.

### Technical approach
- **Feature engineering**: 26 features from 19 raw variables including interaction terms (revenue × engagement, credit risk composite, transaction momentum) and PCA dimensionality reduction (15 components, 85%+ variance explained)
- **Model**: XGBoost multi-label classifier (one model per product), trained with scale_pos_weight to handle class imbalance
- **Validation**: 5-fold stratified cross-validation, ROC-AUC evaluation per product class, precision/recall/F1 reporting
- **Experiment tracking**: MLflow logs every run — parameters, metrics, model artifacts, SHAP summaries
- **A/B test simulation**: Compares model-driven recommendations vs random baseline

### Results
| Product | ROC-AUC | CV AUC |
|---|---|---|
| Treasury Services | 0.91+ | 0.91 ± 0.003 |
| Revolving Credit | 0.90+ | 0.90 ± 0.004 |
| Trade Finance | 0.89+ | 0.89 ± 0.005 |
| Payment Solutions | 0.92+ | 0.92 ± 0.003 |
| Commercial Mortgage | 0.90+ | 0.90 ± 0.004 |

**A/B Test**: Model precision@1 = 0.844 vs control 0.331 → **+155% lift**

---

## Module 2 — Portfolio Anomaly Detection & ETL
*Maps to: CCB Business Banking Data Scientist Role (210752162)*

### ETL Pipeline
- Extracts raw client data from CSV (multi-source simulation)
- Cleans: deduplication, IQR outlier clipping, missing value imputation, validation
- Loads into normalized MySQL schema across 4 tables with referential integrity
- Idempotent — safe to rerun at any time

### Anomaly Detection
- **Isolation Forest** (200 estimators, 10% contamination): global outlier detection across portfolio features
- **Local Outlier Factor** (k=20 neighbors): density-based detection for peer-group anomalies
- **Combined score**: normalized weighted average of both signals
- **Risk tiers**: Critical / High / Medium / Low with business-readable labels
- **K-Means segmentation**: 5 behavioral clusters (High-Value Engaged → Critical Watch)
- **Outputs**: anomaly_results.csv, two visualization plots, updated MySQL predictions

### Risk signals monitored
Missed payments, balance trend (90d), engagement score, inactivity flag, product count changes, days past due, complaints filed, balance volatility, credit score, loan-to-value ratio

---

## Banker Brief Dashboard

A 5-page Streamlit application that mirrors JPMC's production concept of "systemically publishing actionable insights to commercial bankers."

| Page | What it shows |
|---|---|
| Portfolio Overview | KPI tiles, churn distribution, product recommendations, industry risk heatmap |
| Client Feed | Filterable/searchable client list ranked by risk, per-client banker brief with product propensity bars |
| Risk & Anomalies | Anomaly score distribution, PCA risk map, segment heatmap, top 20 critical clients |
| Industry Analysis | Per-industry breakdown of risk, engagement, and product recommendations |
| Model Performance | Propensity distributions, churn vs anomaly scatter, A/B test results |

---

## Tech Stack

| Category | Tools |
|---|---|
| Languages | Python 3.11, SQL |
| ML / AI | XGBoost, scikit-learn (IsolationForest, LOF, KMeans, PCA, LogisticRegression), SHAP |
| Experiment Tracking | MLflow |
| Data | pandas, numpy, Faker |
| Database | MySQL 9.6 (normalized schema, stored procedures, views) |
| Visualization | matplotlib, seaborn, Streamlit |
| Infrastructure | Homebrew, venv, Git |

---

## How to Run

```bash
# 1. Clone and set up environment
git clone https://github.com/YOUR_USERNAME/jpmc-banker-intelligence.git
cd jpmc-banker-intelligence
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Start MySQL and create database
brew services start mysql
mysql -u root -p -e "CREATE DATABASE jpmc_banker_intel;"

# 3. Run the pipeline in order
python src/data_generator.py       # Generate 1,000 client records
python src/etl_pipeline.py         # Load into MySQL
MLFLOW_ALLOW_FILE_STORE=true python src/propensity_model.py   # Train models
python src/anomaly_detector.py     # Run anomaly detection

# 4. Launch the dashboard
streamlit run dashboard/app.py

# 5. View MLflow experiment logs
mlflow ui
```

---

## Key Results Summary

- **1,000** commercial banking clients with 30 features across firmographic, behavioral, and financial dimensions
- **5 XGBoost models** with average ROC-AUC of 0.91+ across all product classes
- **+155% lift** in product recommendation precision vs random baseline (A/B test)
- **14 Critical** and **77 consensus-flagged** anomalous clients identified by both detection methods
- **5-segment** behavioral clustering: High-Value Engaged → Critical Watch
- **Full MySQL schema** with 4 normalized tables, 3 business-facing views, referential integrity
- **Live Streamlit dashboard** with 5 pages of banker-facing intelligence

---

## JD Alignment

| Requirement | Implementation |
|---|---|
| Product recommendation models | XGBoost multi-label propensity engine (Module 1) |
| MLflow versioning and deployment | Full experiment tracking with logged metrics and artifacts |
| PCA + multivariate statistics | 15-component PCA in feature engineering pipeline |
| A/B testing framework | Simulated test/control groups with precision@1 lift measurement |
| ROC-AUC, precision, recall, CV | Full evaluation suite per product class |
| ETL automation | Python + MySQL pipeline with validation and idempotent reload |
| Anomaly detection (IF + LOF) | Dual-model ensemble with combined scoring |
| Risk-based portfolio analysis | 4-tier risk scoring, K-Means segmentation, industry heatmaps |
| Stakeholder-facing visualizations | 5-page Streamlit dashboard with JPMC design language |
| SQL data wrangling | Normalized MySQL schema with JOINs, views, and aggregations |

---

## Author

**Shreyas Harish**  
MS Business Analytics & AI — The University of Texas at Dallas  
[LinkedIn](https://www.linkedin.com/in/shreyasharish) · [Portfolio](https://shreyasharish-240028.github.io)