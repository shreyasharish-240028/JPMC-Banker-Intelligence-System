import pandas as pd
import numpy as np
from faker import Faker
import random
import os

fake = Faker()
np.random.seed(42)
random.seed(42)

# ── Configuration ──────────────────────────────────────────────────────────────
N_CLIENTS = 1000

INDUSTRIES = [
    "Manufacturing", "Healthcare", "Retail", "Technology",
    "Real Estate", "Construction", "Logistics", "Financial Services",
    "Energy", "Agriculture"
]

PRODUCTS = [
    "treasury_services",
    "revolving_credit",
    "trade_finance",
    "payment_solutions",
    "commercial_mortgage"
]

RISK_TIERS = ["Low", "Medium", "High"]


# ── Helper functions ───────────────────────────────────────────────────────────

def generate_client_base(n: int) -> pd.DataFrame:
    """
    Generate firmographic features for n commercial banking clients.
    Mirrors the kind of internal + external data JPMC uses for its
    growth-signal engine (industry, revenue, years in operation, etc.)
    """
    records = []
    for i in range(n):
        industry       = random.choice(INDUSTRIES)
        years_in_op    = np.random.randint(1, 50)
        annual_revenue = round(np.random.lognormal(mean=13.5, sigma=1.8), 2)  # ~$500K–$500M range
        num_employees  = max(5, int(annual_revenue / np.random.uniform(80_000, 200_000)))

        # Products currently held (0-2 at baseline)
        n_products_held     = np.random.randint(0, 3)
        products_held       = random.sample(PRODUCTS, n_products_held)

        # Engagement score (0-100): how actively the client interacts with bankers
        engagement_score    = round(np.random.beta(a=2, b=5) * 100, 1)

        # Balance and transaction features
        avg_monthly_balance = round(annual_revenue * np.random.uniform(0.05, 0.25), 2)
        balance_volatility  = round(np.random.uniform(0.05, 0.60), 3)   # std/mean ratio
        monthly_txn_volume  = np.random.randint(10, 5000)
        txn_growth_rate     = round(np.random.uniform(-0.20, 0.40), 3)  # YoY

        # Credit and risk indicators
        credit_score        = np.random.randint(450, 850)
        days_past_due_90    = np.random.randint(0, 5)                   # times in last 2 yrs
        loan_to_value       = round(np.random.uniform(0.10, 0.95), 2)

        # Relationship features
        years_as_client     = min(years_in_op, np.random.randint(0, 15))
        banker_meetings_yr  = np.random.randint(0, 20)
        complaints_filed    = np.random.randint(0, 4)

        # Anomaly indicators (used by Module 2)
        product_count_change   = np.random.randint(-2, 3)   # negative = declining
        balance_trend_90d      = round(np.random.uniform(-0.30, 0.30), 3)
        missed_payments_6m     = np.random.randint(0, 6)
        inactivity_flag        = int(banker_meetings_yr == 0 and engagement_score < 15)

        records.append({
            "client_id"             : f"CLT{i+1:05d}",
            "client_name"           : fake.company(),
            "industry"              : industry,
            "years_in_operation"    : years_in_op,
            "annual_revenue"        : annual_revenue,
            "num_employees"         : num_employees,
            "years_as_client"       : years_as_client,
            "engagement_score"      : engagement_score,
            "banker_meetings_yr"    : banker_meetings_yr,
            "complaints_filed"      : complaints_filed,
            "avg_monthly_balance"   : avg_monthly_balance,
            "balance_volatility"    : balance_volatility,
            "balance_trend_90d"     : balance_trend_90d,
            "monthly_txn_volume"    : monthly_txn_volume,
            "txn_growth_rate"       : txn_growth_rate,
            "credit_score"          : credit_score,
            "days_past_due_90"      : days_past_due_90,
            "loan_to_value"         : loan_to_value,
            "product_count_change"  : product_count_change,
            "missed_payments_6m"    : missed_payments_6m,
            "inactivity_flag"       : inactivity_flag,
            "n_products_held"       : n_products_held,
            "products_held"         : "|".join(products_held),   # pipe-delimited list
        })

    return pd.DataFrame(records)


def generate_product_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate multi-label next-best-product targets for each client.
    Uses business logic that mirrors real propensity drivers:
      - High revenue + low products → likely treasury or revolving credit
      - High txn volume + growth    → likely payment solutions
      - Real estate / construction  → likely commercial mortgage
      - International industry      → likely trade finance
    Adds controlled randomness so the model has something meaningful to learn.
    """
    labels = []
    for _, row in df.iterrows():
        probs = {}

        # Treasury services: revenue-driven, relationship-driven
        probs["treasury_services"] = (
            0.35 * (row["annual_revenue"] > 5_000_000)
            + 0.20 * (row["engagement_score"] > 50)
            + 0.15 * (row["years_as_client"] > 3)
            + 0.10 * (row["n_products_held"] < 2)
            + np.random.uniform(0, 0.20)
        )

        # Revolving credit: credit-quality + growth signal
        probs["revolving_credit"] = (
            0.30 * (row["credit_score"] > 650)
            + 0.25 * (row["txn_growth_rate"] > 0.10)
            + 0.20 * (row["annual_revenue"] > 2_000_000)
            + 0.10 * (row["days_past_due_90"] == 0)
            + np.random.uniform(0, 0.15)
        )

        # Trade finance: industry and international exposure
        probs["trade_finance"] = (
            0.40 * (row["industry"] in ["Manufacturing", "Agriculture", "Logistics"])
            + 0.25 * (row["monthly_txn_volume"] > 500)
            + 0.15 * (row["annual_revenue"] > 10_000_000)
            + np.random.uniform(0, 0.20)
        )

        # Payment solutions: transaction-volume driven
        probs["payment_solutions"] = (
            0.35 * (row["monthly_txn_volume"] > 1000)
            + 0.25 * (row["txn_growth_rate"] > 0.05)
            + 0.20 * (row["industry"] in ["Retail", "Healthcare", "Technology"])
            + np.random.uniform(0, 0.20)
        )

        # Commercial mortgage: real estate / construction + LTV
        probs["commercial_mortgage"] = (
            0.45 * (row["industry"] in ["Real Estate", "Construction"])
            + 0.20 * (row["loan_to_value"] < 0.70)
            + 0.15 * (row["annual_revenue"] > 1_000_000)
            + np.random.uniform(0, 0.20)
        )

        # Convert probabilities to binary labels (threshold 0.45)
        # Also exclude products the client already holds
        held = row["products_held"].split("|") if row["products_held"] else []
        row_labels = {
            f"label_{prod}": int(prob > 0.45 and prod not in held)
            for prod, prob in probs.items()
        }
        labels.append(row_labels)

    return df.join(pd.DataFrame(labels))


def generate_churn_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate churn risk labels for Module 2 (CCB anomaly detection).
    Risk is driven by declining engagement, missed payments, and inactivity.
    """
    def assign_risk(row):
        score = (
            2.0 * (row["missed_payments_6m"] >= 2)
            + 1.5 * (row["product_count_change"] < 0)
            + 1.5 * (row["balance_trend_90d"] < -0.10)
            + 1.0 * (row["engagement_score"] < 20)
            + 1.0 * (row["inactivity_flag"] == 1)
            + 0.5 * (row["complaints_filed"] >= 2)
            + 0.5 * (row["days_past_due_90"] >= 2)
            + np.random.uniform(0, 1.0)   # noise
        )
        if score >= 4.5:
            return "High"
        elif score >= 2.5:
            return "Medium"
        else:
            return "Low"

    df["churn_risk_tier"] = df.apply(assign_risk, axis=1)
    df["churn_flag"]      = (df["churn_risk_tier"] == "High").astype(int)
    return df


def save_data(df: pd.DataFrame, output_dir: str = "data/raw") -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "client_portfolio.csv")
    df.to_csv(path, index=False)
    print(f"✓ Saved {len(df):,} client records to {path}")
    print(f"\nClass distribution — churn risk:")
    print(df["churn_risk_tier"].value_counts())
    print(f"\nProduct label counts:")
    label_cols = [c for c in df.columns if c.startswith("label_")]
    print(df[label_cols].sum().to_string())


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating client portfolio data...")
    df = generate_client_base(N_CLIENTS)
    df = generate_product_labels(df)
    df = generate_churn_labels(df)
    save_data(df)
    print(f"\nDataset shape: {df.shape}")
    print(df.head(3).to_string())