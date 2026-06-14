"""
anomaly_detector.py
Module 2 — CCB Business Banking (Role 210752162)

Portfolio anomaly detection pipeline that:
  1. Loads the cleaned client portfolio
  2. Applies Isolation Forest for global outlier detection
  3. Applies Local Outlier Factor for density-based anomaly scoring
  4. Combines scores into a unified risk signal
  5. Performs client segmentation using K-Means clustering
  6. Exports anomaly results to CSV for dashboard visualization
  7. Updates anomaly scores in MySQL

Mirrors JPMC CCB's stated use of anomaly detection to:
"ensure data integrity and drive decision making efforts"
"perform risk-based analyses to identify trends within client portfolios"
"""

import pandas as pd
import numpy as np
import os
import mysql.connector
from mysql.connector import Error

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH  = "data/processed/client_portfolio_clean.csv"
OUTPUT_DIR = "data/processed"

DB_CONFIG = {
    "unix_socket" : "/tmp/mysql.sock",
    "user"        : "root",
    "password"    : "JPMCproject1!",
    "database"    : "jpmc_banker_intel"
}

# Features most predictive of portfolio-level anomalies
ANOMALY_FEATURES = [
    "engagement_score",
    "balance_trend_90d",
    "txn_growth_rate",
    "missed_payments_6m",
    "product_count_change",
    "days_past_due_90",
    "inactivity_flag",
    "complaints_filed",
    "balance_volatility",
    "credit_score",
    "loan_to_value",
    "monthly_txn_volume"
]


# ── Step 1: Load data ─────────────────────────────────────────────────────────

def load_data():
    print("Loading cleaned portfolio data...")
    df = pd.read_csv(DATA_PATH)
    print(f"  {len(df):,} clients loaded")
    return df


# ── Step 2: Isolation Forest ──────────────────────────────────────────────────

def run_isolation_forest(X_scaled: np.ndarray) -> np.ndarray:
    """
    Isolation Forest: isolates anomalies by randomly partitioning the feature
    space. Anomalies require fewer splits to isolate — they score closer to -1.
    contamination=0.10 means we expect ~10% of clients to show anomalous behavior.
    """
    print("\nRunning Isolation Forest...")
    iso = IsolationForest(
        n_estimators  = 200,
        contamination = 0.10,
        random_state  = 42,
        n_jobs        = -1
    )
    iso_labels  = iso.fit_predict(X_scaled)     # -1 = anomaly, 1 = normal
    iso_scores  = iso.decision_function(X_scaled)  # lower = more anomalous

    n_anomalies = (iso_labels == -1).sum()
    print(f"  Isolation Forest flagged {n_anomalies} anomalies ({n_anomalies/len(X_scaled)*100:.1f}%)")

    return iso_labels, iso_scores


# ── Step 3: Local Outlier Factor ──────────────────────────────────────────────

def run_lof(X_scaled: np.ndarray) -> np.ndarray:
    """
    LOF measures the local density deviation of a data point
    relative to its neighbors. Clients in sparse regions of the
    feature space (unusual behavior for their peer group) get high LOF scores.
    """
    print("\nRunning Local Outlier Factor...")
    lof = LocalOutlierFactor(
        n_neighbors   = 20,
        contamination = 0.10,
        n_jobs        = -1
    )
    lof_labels = lof.fit_predict(X_scaled)        # -1 = anomaly
    lof_scores = lof.negative_outlier_factor_     # more negative = more anomalous

    n_anomalies = (lof_labels == -1).sum()
    print(f"  LOF flagged {n_anomalies} anomalies ({n_anomalies/len(X_scaled)*100:.1f}%)")

    return lof_labels, lof_scores


# ── Step 4: Combine scores ────────────────────────────────────────────────────

def combine_scores(df: pd.DataFrame,
                   iso_labels, iso_scores,
                   lof_labels, lof_scores) -> pd.DataFrame:
    """
    Combine Isolation Forest and LOF into a unified anomaly signal.
    Normalize each score to [0, 1] then average them.
    Higher combined score = more anomalous.
    """
    print("\nCombining anomaly scores...")

    # Normalize: flip sign so higher = more anomalous, then scale 0-1
    iso_norm = 1 - (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min() + 1e-9)
    lof_norm = 1 - (lof_scores - lof_scores.min()) / (lof_scores.max() - lof_scores.min() + 1e-9)

    df["iso_score"]       = iso_norm
    df["lof_score"]       = lof_norm
    df["iso_flag"]        = (iso_labels == -1).astype(int)
    df["lof_flag"]        = (lof_labels == -1).astype(int)
    df["combined_anomaly_score"] = (iso_norm * 0.5 + lof_norm * 0.5).round(4)
    df["both_flagged"]    = ((iso_labels == -1) & (lof_labels == -1)).astype(int)

    # Final anomaly tier
    def anomaly_tier(score):
        if score >= 0.70: return "Critical"
        elif score >= 0.55: return "High"
        elif score >= 0.40: return "Medium"
        else: return "Low"

    df["anomaly_tier"] = df["combined_anomaly_score"].apply(anomaly_tier)

    print(f"  Anomaly tier distribution:")
    print(df["anomaly_tier"].value_counts().to_string())
    print(f"\n  Clients flagged by BOTH methods (highest confidence): {df['both_flagged'].sum()}")

    return df


# ── Step 5: K-Means client segmentation ──────────────────────────────────────

def segment_clients(df: pd.DataFrame, X_scaled: np.ndarray) -> pd.DataFrame:
    """
    Segment clients into behavioral clusters.
    Each cluster represents a distinct client risk/engagement profile.
    This mirrors JPMC's cluster analysis for consumer segmentation.
    """
    print("\nRunning K-Means client segmentation...")

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df["segment"] = kmeans.fit_predict(X_scaled)

    segment_names = {
        0: "High-Value Engaged",
        1: "At-Risk Declining",
        2: "Growth Potential",
        3: "Stable Low-Touch",
        4: "Critical Watch"
    }

    # Assign names based on mean anomaly score per cluster
    seg_anomaly = df.groupby("segment")["combined_anomaly_score"].mean().sort_values()
    name_map = {}
    labels   = ["High-Value Engaged", "Stable Low-Touch", "Growth Potential",
                 "At-Risk Declining", "Critical Watch"]
    for i, seg in enumerate(seg_anomaly.index):
        name_map[seg] = labels[i]

    df["segment_name"] = df["segment"].map(name_map)

    print("  Segment distribution:")
    print(df["segment_name"].value_counts().to_string())

    return df


# ── Step 6: Visualizations ────────────────────────────────────────────────────

def create_visualizations(df: pd.DataFrame, X_scaled: np.ndarray):
    print("\nGenerating visualizations...")
    os.makedirs("data/processed/plots", exist_ok=True)

    # PCA for 2D visualization
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)
    df["pca_x"] = X_2d[:, 0]
    df["pca_y"] = X_2d[:, 1]

    # Plot 1: Anomaly score distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(df["combined_anomaly_score"], bins=40,
                 color="#003087", edgecolor="white", alpha=0.8)
    axes[0].set_title("Combined Anomaly Score Distribution", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Anomaly Score")
    axes[0].set_ylabel("Count")
    axes[0].axvline(0.55, color="red", linestyle="--", label="High threshold")
    axes[0].axvline(0.70, color="darkred", linestyle="--", label="Critical threshold")
    axes[0].legend()

    # Plot 2: PCA scatter colored by anomaly tier
    colors = {"Low": "#003087", "Medium": "#ffd700",
               "High": "#ff6b00", "Critical": "#cc0000"}
    for tier, grp in df.groupby("anomaly_tier"):
        axes[1].scatter(grp["pca_x"], grp["pca_y"],
                        c=colors.get(tier, "gray"), label=tier,
                        alpha=0.6, s=15)
    axes[1].set_title("Client Portfolio — PCA Anomaly Map", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(title="Anomaly Tier")

    plt.tight_layout()
    plt.savefig("data/processed/plots/anomaly_overview.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 3: Segment heatmap
    seg_features = ["engagement_score", "credit_score", "balance_trend_90d",
                     "missed_payments_6m", "txn_growth_rate", "combined_anomaly_score"]
    seg_profile = df.groupby("segment_name")[seg_features].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    seg_norm = (seg_profile - seg_profile.min()) / (seg_profile.max() - seg_profile.min() + 1e-9)
    sns.heatmap(seg_norm, annot=seg_profile.round(2), fmt=".2f",
                cmap="RdYlGn_r", ax=ax, linewidths=0.5)
    ax.set_title("Client Segment Profiles", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("data/processed/plots/segment_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("  Saved plots to data/processed/plots/")
    return df


# ── Step 7: Export results ────────────────────────────────────────────────────

def export_results(df: pd.DataFrame):
    out_path = os.path.join(OUTPUT_DIR, "anomaly_results.csv")
    cols = ["client_id", "client_name", "industry",
            "combined_anomaly_score", "anomaly_tier", "both_flagged",
            "iso_score", "lof_score", "segment_name",
            "churn_risk_tier", "engagement_score",
            "balance_trend_90d", "missed_payments_6m"]
    df[cols].to_csv(out_path, index=False)
    print(f"\n  Exported anomaly results to {out_path}")


# ── Step 8: Update MySQL ──────────────────────────────────────────────────────

def update_mysql(df: pd.DataFrame):
    print("\nUpdating anomaly scores in MySQL...")
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()

        sql = """
            UPDATE ml_predictions
            SET anomaly_score = %s
            WHERE client_id = %s
        """
        rows = [
            (round(float(r.combined_anomaly_score), 4), r.client_id)
            for r in df.itertuples()
        ]
        cursor.executemany(sql, rows)
        conn.commit()
        cursor.close()
        conn.close()
        print(f"  Updated {len(rows):,} anomaly scores in MySQL ✓")

    except Error as e:
        print(f"  MySQL update error: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    print("=" * 55)
    print("JPMC Banker Intelligence — Anomaly Detection")
    print("=" * 55)

    # Load
    df = load_data()

    # Scale features
    X = df[ANOMALY_FEATURES].fillna(0)
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Isolation Forest
    iso_labels, iso_scores = run_isolation_forest(X_scaled)

    # LOF
    lof_labels, lof_scores = run_lof(X_scaled)

    # Combine
    df = combine_scores(df, iso_labels, iso_scores, lof_labels, lof_scores)

    # Segment
    df = segment_clients(df, X_scaled)

    # Visualize
    df = create_visualizations(df, X_scaled)

    # Export
    export_results(df)

    # Update MySQL
    update_mysql(df)

    print("\n" + "=" * 55)
    print("Anomaly detection complete ✓")
    print(f"  Critical clients : {(df['anomaly_tier'] == 'Critical').sum()}")
    print(f"  High risk        : {(df['anomaly_tier'] == 'High').sum()}")
    print(f"  Both models agree: {df['both_flagged'].sum()}")
    print("=" * 55)


if __name__ == "__main__":
    run()