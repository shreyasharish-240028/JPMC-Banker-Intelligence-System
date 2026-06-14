"""
propensity_model.py
Module 1 — CIB Predictive Science (Role 210753505)

Next-Best-Product propensity engine that:
  1. Engineers features including PCA dimensionality reduction
  2. Trains XGBoost multi-label classifiers (one per product)
  3. Tracks all experiments with MLflow (versioning, metrics, artifacts)
  4. Evaluates with ROC-AUC, precision, recall, cross-validation
  5. Simulates an A/B test to measure model lift vs random baseline
  6. Writes predictions back to MySQL for the banker dashboard
"""

import pandas as pd
import numpy as np
import os
import json
import warnings
import mysql.connector
from datetime import date

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (roc_auc_score, precision_score,
                             recall_score, f1_score, classification_report)
from sklearn.linear_model import LogisticRegression

import xgboost as xgb
import mlflow
import mlflow.xgboost
import shap

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH     = "data/processed/client_portfolio_clean.csv"
MLFLOW_DIR    = "mlruns"
EXPERIMENT    = "jpmc_nbp_propensity"
MODEL_VERSION = "v1.0"

PRODUCTS = [
    "treasury_services",
    "revolving_credit",
    "trade_finance",
    "payment_solutions",
    "commercial_mortgage"
]

LABEL_COLS   = [f"label_{p}" for p in PRODUCTS]

FEATURE_COLS = [
    "years_in_operation", "annual_revenue", "num_employees",
    "years_as_client", "engagement_score", "banker_meetings_yr",
    "complaints_filed", "avg_monthly_balance", "balance_volatility",
    "balance_trend_90d", "monthly_txn_volume", "txn_growth_rate",
    "credit_score", "days_past_due_90", "loan_to_value",
    "product_count_change", "missed_payments_6m", "inactivity_flag",
    "n_products_held"
]

DB_CONFIG = {
    "unix_socket" : "/tmp/mysql.sock",
    "user"        : "root",
    "password"    : "JPMCproject1!",
    "database"    : "jpmc_banker_intel"
}


# ── Step 1: Load and prepare data ─────────────────────────────────────────────

def load_data():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)

    # Encode industry as numeric
    le = LabelEncoder()
    df["industry_enc"] = le.fit_transform(df["industry"])

    feature_cols = FEATURE_COLS + ["industry_enc"]
    X = df[feature_cols].copy()
    Y = df[LABEL_COLS].copy()

    print(f"  Features: {X.shape[1]}, Samples: {len(X)}")
    print(f"  Label distribution:")
    for col in LABEL_COLS:
        print(f"    {col}: {Y[col].sum()} positives ({Y[col].mean()*100:.1f}%)")

    return df, X, Y, feature_cols


# ── Step 2: Feature engineering ───────────────────────────────────────────────

def engineer_features(X: pd.DataFrame):
    print("\nEngineering features...")

    X = X.copy()

    # Interaction features — mirror JPMC's internal feature creation
    X["revenue_per_employee"]    = X["annual_revenue"] / (X["num_employees"] + 1)
    X["balance_to_revenue"]      = X["avg_monthly_balance"] / (X["annual_revenue"] + 1)
    X["engagement_x_meetings"]   = X["engagement_score"] * X["banker_meetings_yr"]
    X["credit_risk_score"]       = X["credit_score"] - (X["days_past_due_90"] * 50) - (X["missed_payments_6m"] * 30)
    X["txn_momentum"]            = X["monthly_txn_volume"] * (1 + X["txn_growth_rate"])
    X["relationship_depth"]      = X["years_as_client"] * X["n_products_held"]
    X["churn_signal"]            = X["inactivity_flag"] + (X["balance_trend_90d"] < -0.1).astype(int) + (X["product_count_change"] < 0).astype(int)

    print(f"  Features after engineering: {X.shape[1]}")

    # Standardize for PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA — reduce to 15 principal components
    # Captures ~85% variance while removing multicollinearity
    pca = PCA(n_components=15, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_.cumsum()[-1]
    print(f"  PCA: 15 components explain {explained*100:.1f}% of variance")

    # Combine original + PCA features
    pca_cols = [f"pca_{i+1}" for i in range(15)]
    X_pca_df = pd.DataFrame(X_pca, columns=pca_cols, index=X.index)
    X_final  = pd.concat([X.reset_index(drop=True), X_pca_df.reset_index(drop=True)], axis=1)

    return X_final, scaler, pca


# ── Step 3: Train XGBoost per product ─────────────────────────────────────────

def train_product_model(X_train, y_train, X_test, y_test, product: str):
    """Train one XGBoost binary classifier per product."""

    scale_pos = max(1, (y_train == 0).sum() / max(1, (y_train == 1).sum()))

    model = xgb.XGBClassifier(
        n_estimators      = 300,
        max_depth         = 5,
        learning_rate     = 0.05,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        scale_pos_weight  = scale_pos,
        use_label_encoder = False,
        eval_metric       = "auc",
        random_state      = 42,
        verbosity         = 0
    )

    model.fit(
        X_train, y_train,
        eval_set     = [(X_test, y_test)],
        verbose      = False
    )

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.45).astype(int)

    metrics = {
        "roc_auc"  : round(roc_auc_score(y_test, y_prob), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall"   : round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1"       : round(f1_score(y_test, y_pred, zero_division=0), 4),
    }

    return model, y_prob, metrics


# ── Step 4: Cross-validation ──────────────────────────────────────────────────

def cross_validate_model(X, y, product: str):
    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        use_label_encoder=False, eval_metric="auc",
        random_state=42, verbosity=0
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    return round(scores.mean(), 4), round(scores.std(), 4)


# ── Step 5: A/B test simulation ───────────────────────────────────────────────

def run_ab_test(df: pd.DataFrame, product_probs: dict):
    """
    Simulates a JPMC-style A/B test:
      Control  (group A): random product recommendation
      Treatment(group B): model-driven recommendation
    Measures lift in correct product matches.
    """
    print("\nRunning A/B test simulation...")

    n = len(df)
    np.random.seed(42)

    # Control: random product assignment
    control_recs  = np.random.choice(PRODUCTS, size=n)

    # Treatment: top model recommendation per client
    prob_matrix   = np.column_stack([product_probs[p] for p in PRODUCTS])
    treatment_idx = prob_matrix.argmax(axis=1)
    treatment_recs = np.array(PRODUCTS)[treatment_idx]

    # Ground truth: actual product labels
    label_matrix = df[LABEL_COLS].values

    def precision_at_1(recommendations):
        hits = 0
        for i, rec in enumerate(recommendations):
            prod_idx = PRODUCTS.index(rec)
            if label_matrix[i, prod_idx] == 1:
                hits += 1
        return hits / n

    control_p1   = precision_at_1(control_recs)
    treatment_p1 = precision_at_1(treatment_recs)
    lift         = (treatment_p1 - control_p1) / max(control_p1, 0.001) * 100

    print(f"  Control  precision@1 : {control_p1:.3f}")
    print(f"  Treatment precision@1: {treatment_p1:.3f}")
    print(f"  Lift                 : +{lift:.1f}%")

    return {
        "control_precision_at_1"  : round(control_p1, 4),
        "treatment_precision_at_1": round(treatment_p1, 4),
        "lift_pct"                : round(lift, 2)
    }


# ── Step 6: SHAP explainability ───────────────────────────────────────────────

def compute_shap(model, X_test, product: str):
    """Compute SHAP values for top product model."""
    print(f"\nComputing SHAP values for {product}...")
    explainer  = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(X_test.iloc[:100])  # sample 100 for speed
    mean_shap  = np.abs(shap_vals).mean(axis=0)
    top_idx    = mean_shap.argsort()[-5:][::-1]
    top_feats  = [(X_test.columns[i], round(float(mean_shap[i]), 4)) for i in top_idx]
    print(f"  Top 5 features for {product}:")
    for feat, val in top_feats:
        print(f"    {feat}: {val}")
    return top_feats


# ── Step 7: Write predictions to MySQL ────────────────────────────────────────

def write_predictions(df: pd.DataFrame, product_probs: dict, churn_probs: np.ndarray):
    print("\nWriting predictions to MySQL...")

    prob_matrix   = np.column_stack([product_probs[p] for p in PRODUCTS])
    top_idx       = prob_matrix.argmax(axis=1)
    top_products  = np.array(PRODUCTS)[top_idx]

    # Churn risk tier
    def tier(p):
        if p >= 0.6: return "High"
        elif p >= 0.35: return "Medium"
        else: return "Low"

    churn_tiers = [tier(p) for p in churn_probs]

    # Anomaly score: composite of churn prob + inactivity + balance trend
    anomaly_scores = (
        churn_probs * 0.5
        + df["inactivity_flag"].values * 0.3
        + (df["balance_trend_90d"].values < -0.1).astype(float) * 0.2
    )

    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM ml_predictions")

        sql = """
            INSERT INTO ml_predictions
                (client_id,
                 pred_treasury_services, pred_revolving_credit,
                 pred_trade_finance, pred_payment_solutions,
                 pred_commercial_mortgage, top_recommended_product,
                 churn_risk_tier, churn_probability, anomaly_score, model_version)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        rows = []
        for i, row in enumerate(df.itertuples()):
            rows.append((
                row.client_id,
                round(float(product_probs["treasury_services"][i]), 4),
                round(float(product_probs["revolving_credit"][i]), 4),
                round(float(product_probs["trade_finance"][i]), 4),
                round(float(product_probs["payment_solutions"][i]), 4),
                round(float(product_probs["commercial_mortgage"][i]), 4),
                top_products[i],
                churn_tiers[i],
                round(float(churn_probs[i]), 4),
                round(float(anomaly_scores[i]), 4),
                MODEL_VERSION
            ))

        cursor.executemany(sql, rows)
        conn.commit()
        cursor.close()
        conn.close()
        print(f"  Written {len(rows):,} prediction rows to MySQL ✓")

    except Exception as e:
        print(f"  MySQL write error: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    os.makedirs(MLFLOW_DIR, exist_ok=True)
    mlflow.set_tracking_uri(f"file://{os.path.abspath(MLFLOW_DIR)}")
    mlflow.set_experiment(EXPERIMENT)

    # Load
    df, X, Y, feature_cols = load_data()

    # Feature engineering
    X_eng, scaler, pca = engineer_features(X)

    # Train/test split
    X_train, X_test, Y_train, Y_test, idx_train, idx_test = train_test_split(
        X_eng, Y, df.index, test_size=0.2, random_state=42
    )

    product_probs  = {}
    all_metrics    = {}
    best_model     = None
    best_product   = None

    print("\n" + "="*55)
    print("Training XGBoost models per product")
    print("="*55)

    with mlflow.start_run(run_name=f"nbp_xgboost_{MODEL_VERSION}"):

        mlflow.log_param("model_type",     "XGBoostClassifier")
        mlflow.log_param("n_products",     len(PRODUCTS))
        mlflow.log_param("train_samples",  len(X_train))
        mlflow.log_param("test_samples",   len(X_test))
        mlflow.log_param("n_features",     X_eng.shape[1])
        mlflow.log_param("pca_components", 15)
        mlflow.log_param("model_version",  MODEL_VERSION)

        for product in PRODUCTS:
            label_col = f"label_{product}"
            y_train   = Y_train[label_col]
            y_test    = Y_test[label_col]

            model, y_prob, metrics = train_product_model(
                X_train, y_train, X_test, y_test, product
            )

            # Cross-validation
            cv_mean, cv_std = cross_validate_model(X_eng, Y[label_col], product)
            metrics["cv_auc_mean"] = cv_mean
            metrics["cv_auc_std"]  = cv_std

            all_metrics[product]    = metrics
            product_probs[product]  = model.predict_proba(X_eng)[:, 1]

            # Log to MLflow
            for k, v in metrics.items():
                mlflow.log_metric(f"{product}_{k}", v)

            print(f"\n  {product}:")
            print(f"    ROC-AUC  : {metrics['roc_auc']}")
            print(f"    Precision: {metrics['precision']}")
            print(f"    Recall   : {metrics['recall']}")
            print(f"    CV AUC   : {metrics['cv_auc_mean']} ± {metrics['cv_auc_std']}")

            if best_model is None or metrics["roc_auc"] > all_metrics.get(best_product, {}).get("roc_auc", 0):
                best_model   = model
                best_product = product

        # A/B test
        ab_results = run_ab_test(df, product_probs)
        for k, v in ab_results.items():
            mlflow.log_metric(k, v)

        # SHAP on best model
        shap_feats = compute_shap(best_model, X_test, best_product)
        mlflow.log_dict({"top_shap_features": dict(shap_feats)}, "shap_summary.json")

        # Log all metrics summary
        mlflow.log_dict(all_metrics, "all_metrics.json")

        # Simple churn probability using logistic regression on risk features
        churn_features = ["missed_payments_6m", "balance_trend_90d",
                          "engagement_score", "inactivity_flag",
                          "product_count_change", "days_past_due_90"]
        # Churn probability using logistic regression on risk features
        # Churn probability using logistic regression on risk features
        churn_target = df["churn_flag"].values
        X_churn = X_eng[churn_features].copy()
        lr2 = LogisticRegression(random_state=42, max_iter=1000)
        lr2.fit(X_churn, churn_target)
        churn_probs = lr2.predict_proba(X_churn)[:, 1]

        # Write to MySQL
        write_predictions(df, product_probs, churn_probs)

        print("\n" + "="*55)
        print("MLflow run complete. View with: mlflow ui")
        print("="*55)


if __name__ == "__main__":
    run()