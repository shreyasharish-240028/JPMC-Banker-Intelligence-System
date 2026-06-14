"""
etl_pipeline.py
Module 2 — CCB Business Banking (Role 210752162)

Automates data extraction, cleaning, transformation and loading (ETL)
from the raw CSV into the MySQL jpmc_banker_intel database.
Mirrors JPMC's standardized ETL pipeline pattern:
  standardize disparate datasets → validate → load → confirm
"""

import pandas as pd
import numpy as np
import mysql.connector
from mysql.connector import Error
import logging
import os
from datetime import date

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ── DB config ──────────────────────────────────────────────────────────────────
# Using unix_socket for Mac Homebrew MySQL 9.x compatibility
DB_CONFIG = {
    "unix_socket" : "/tmp/mysql.sock",
    "user"        : "root",
    "password"    : "JPMCproject1!",
    "database"    : "jpmc_banker_intel"
}

RAW_DATA_PATH = "data/raw/client_portfolio.csv"
SCHEMA_PATH   = "sql/schema.sql"
RECORD_DATE   = date.today()


# ── Step 1: Extract ────────────────────────────────────────────────────────────

def extract(path: str) -> pd.DataFrame:
    log.info(f"Extracting data from {path}")
    df = pd.read_csv(path)
    log.info(f"  Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


# ── Step 2: Transform / Clean ─────────────────────────────────────────────────

def transform(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Transforming data...")

    original_len = len(df)

    # 2a. Drop duplicates on client_id
    df = df.drop_duplicates(subset="client_id")
    log.info(f"  Dropped {original_len - len(df)} duplicate rows")

    # 2b. Fill missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    df["industry"]       = df["industry"].fillna("Unknown")
    df["products_held"]  = df["products_held"].fillna("")

    # 2c. Clip outliers using IQR (key financial columns)
    for col in ["annual_revenue", "avg_monthly_balance", "monthly_txn_volume"]:
        q1, q3 = df[col].quantile([0.01, 0.99])
        before = df[col].copy()
        df[col] = df[col].clip(lower=q1, upper=q3)
        clipped = (before != df[col]).sum()
        if clipped:
            log.info(f"  Clipped {clipped} outliers in '{col}'")

    # 2d. Validate credit score range
    invalid_credit = df["credit_score"].lt(300) | df["credit_score"].gt(850)
    df.loc[invalid_credit, "credit_score"] = df["credit_score"].median()
    if invalid_credit.sum():
        log.info(f"  Fixed {invalid_credit.sum()} invalid credit scores")

    # 2e. Validate engagement score
    df["engagement_score"] = df["engagement_score"].clip(0, 100)

    # 2f. Flag validation (binary columns)
    for col in ["inactivity_flag", "churn_flag"]:
        df[col] = df[col].clip(0, 1).astype(int)

    # 2g. Ensure loan_to_value is a ratio (0–1)
    df["loan_to_value"] = df["loan_to_value"].clip(0, 1)

    log.info(f"  Transform complete. Final shape: {df.shape}")
    return df


# ── Step 3: Load ──────────────────────────────────────────────────────────────

def get_connection():
    try:
        # Try unix socket first (Mac Homebrew MySQL)
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except Error:
        # Fallback to TCP
        fallback = {
            "host"    : "127.0.0.1",
            "port"    : 3306,
            "user"    : "root",
            "password": "JPMCproject1!",
            "database": "jpmc_banker_intel"
        }
        conn = mysql.connector.connect(**fallback)
        return conn


def run_schema(conn):
    """Create database tables from schema.sql if they don't exist."""
    log.info("Running schema setup...")
    cursor = conn.cursor()
    with open(SCHEMA_PATH, "r") as f:
        sql = f.read()

    # Remove the CREATE DATABASE and USE statements
    # since we already connected to the database
    lines = sql.split("\n")
    filtered = [l for l in lines if not l.strip().upper().startswith("CREATE DATABASE")
                and not l.strip().upper().startswith("USE ")]
    sql = "\n".join(filtered)

    # Split on semicolons and run each statement
    statements = [s.strip() for s in sql.split(";") if s.strip()]
    for stmt in statements:
        try:
            cursor.execute(stmt)
        except Error as e:
            if "already exists" in str(e).lower():
                pass
            else:
                log.warning(f"  Schema warning: {e}")
    conn.commit()
    cursor.close()
    log.info("  Schema ready.")


def load_clients(conn, df: pd.DataFrame):
    log.info("Loading clients table...")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM clients")

    sql = """
        INSERT INTO clients
            (client_id, client_name, industry, years_in_operation,
             annual_revenue, num_employees, years_as_client)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
    """
    rows = [
        (r.client_id, r.client_name, r.industry, int(r.years_in_operation),
         float(r.annual_revenue), int(r.num_employees), int(r.years_as_client))
        for r in df.itertuples()
    ]
    cursor.executemany(sql, rows)
    conn.commit()
    cursor.close()
    log.info(f"  Inserted {len(rows):,} client rows.")


def load_engagement(conn, df: pd.DataFrame):
    log.info("Loading client_engagement table...")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM client_engagement")

    sql = """
        INSERT INTO client_engagement
            (client_id, engagement_score, banker_meetings_yr,
             complaints_filed, inactivity_flag, recorded_date)
        VALUES (%s, %s, %s, %s, %s, %s)
    """
    rows = [
        (r.client_id, float(r.engagement_score), int(r.banker_meetings_yr),
         int(r.complaints_filed), int(r.inactivity_flag), RECORD_DATE)
        for r in df.itertuples()
    ]
    cursor.executemany(sql, rows)
    conn.commit()
    cursor.close()
    log.info(f"  Inserted {len(rows):,} engagement rows.")


def load_financials(conn, df: pd.DataFrame):
    log.info("Loading client_financials table...")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM client_financials")

    sql = """
        INSERT INTO client_financials
            (client_id, avg_monthly_balance, balance_volatility, balance_trend_90d,
             monthly_txn_volume, txn_growth_rate, credit_score, days_past_due_90,
             loan_to_value, missed_payments_6m, recorded_date)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    rows = [
        (r.client_id, float(r.avg_monthly_balance), float(r.balance_volatility),
         float(r.balance_trend_90d), int(r.monthly_txn_volume), float(r.txn_growth_rate),
         int(r.credit_score), int(r.days_past_due_90), float(r.loan_to_value),
         int(r.missed_payments_6m), RECORD_DATE)
        for r in df.itertuples()
    ]
    cursor.executemany(sql, rows)
    conn.commit()
    cursor.close()
    log.info(f"  Inserted {len(rows):,} financial rows.")


def load_product_holdings(conn, df: pd.DataFrame):
    log.info("Loading product_holdings table...")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM product_holdings")

    rows = []
    for r in df.itertuples():
        if r.products_held:
            for product in r.products_held.split("|"):
                if product.strip():
                    rows.append((r.client_id, product.strip(), RECORD_DATE, 1))

    if rows:
        sql = """
            INSERT INTO product_holdings
                (client_id, product_name, date_acquired, is_active)
            VALUES (%s, %s, %s, %s)
        """
        cursor.executemany(sql, rows)
        conn.commit()
    cursor.close()
    log.info(f"  Inserted {len(rows):,} product holding rows.")


# ── Step 4: Validate load ─────────────────────────────────────────────────────

def validate_load(conn):
    log.info("Validating load...")
    cursor = conn.cursor()
    tables = ["clients", "client_engagement", "client_financials", "product_holdings"]
    for table in tables:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        count = cursor.fetchone()[0]
        log.info(f"  {table}: {count:,} rows ✓")
    cursor.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def run_etl():
    log.info("=" * 55)
    log.info("JPMC Banker Intelligence — ETL Pipeline starting")
    log.info("=" * 55)

    # Extract
    df = extract(RAW_DATA_PATH)

    # Transform
    df = transform(df)

    # Save processed copy
    os.makedirs("data/processed", exist_ok=True)
    processed_path = "data/processed/client_portfolio_clean.csv"
    df.to_csv(processed_path, index=False)
    log.info(f"Saved cleaned data to {processed_path}")

    # Load
    try:
        conn = get_connection()
        log.info("Connected to MySQL ✓")

        run_schema(conn)
        load_clients(conn, df)
        load_engagement(conn, df)
        load_financials(conn, df)
        load_product_holdings(conn, df)
        validate_load(conn)

        conn.close()
        log.info("=" * 55)
        log.info("ETL complete — all tables loaded successfully ✓")
        log.info("=" * 55)

    except Error as e:
        log.error(f"MySQL error: {e}")
        raise


if __name__ == "__main__":
    run_etl()