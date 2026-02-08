"""
Data loading, validation, and preprocessing for the SkyGeni sales dataset.

This module handles:
- Loading raw CSV data with proper type casting
- Validation checks (schema, nulls, value ranges)
- Date parsing and derived temporal features
- Data quality reporting
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


# Expected schema definition
EXPECTED_COLUMNS = {
    "deal_id": "object",
    "created_date": "object",
    "closed_date": "object",
    "sales_rep_id": "object",
    "industry": "object",
    "region": "object",
    "product_type": "object",
    "lead_source": "object",
    "deal_stage": "object",
    "deal_amount": "int64",
    "sales_cycle_days": "int64",
    "outcome": "object",
}

VALID_OUTCOMES = {"Won", "Lost"}
VALID_STAGES = {"Qualified", "Demo", "Proposal", "Negotiation", "Closed"}
DEAL_STAGE_ORDER = ["Qualified", "Demo", "Proposal", "Negotiation", "Closed"]


def load_data(filepath: str = "data/skygeni_sales_data.csv") -> pd.DataFrame:
    """
    Load the sales dataset from CSV with proper type handling.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with parsed dates.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")

    df = pd.read_csv(filepath)
    df["created_date"] = pd.to_datetime(df["created_date"])
    df["closed_date"] = pd.to_datetime(df["closed_date"])
    return df


def validate_data(df: pd.DataFrame) -> dict:
    """
    Run validation checks on the loaded dataset.

    Returns a dict with validation results: pass/fail for each check
    and any warnings.
    """
    results = {"passed": [], "failed": [], "warnings": []}

    # Check required columns
    missing_cols = set(EXPECTED_COLUMNS.keys()) - set(df.columns)
    if missing_cols:
        results["failed"].append(f"Missing columns: {missing_cols}")
    else:
        results["passed"].append("All required columns present")

    # Check for nulls
    null_counts = df.isnull().sum()
    null_cols = null_counts[null_counts > 0]
    if len(null_cols) > 0:
        results["warnings"].append(f"Columns with nulls: {dict(null_cols)}")
    else:
        results["passed"].append("No null values found")

    # Check outcome values
    invalid_outcomes = set(df["outcome"].unique()) - VALID_OUTCOMES
    if invalid_outcomes:
        results["failed"].append(f"Invalid outcome values: {invalid_outcomes}")
    else:
        results["passed"].append("All outcome values are valid (Won/Lost)")

    # Check deal stages
    invalid_stages = set(df["deal_stage"].unique()) - VALID_STAGES
    if invalid_stages:
        results["warnings"].append(f"Unexpected deal stages: {invalid_stages}")
    else:
        results["passed"].append("All deal stages are valid")

    # Check date ordering (created_date should be before closed_date)
    date_violations = (df["closed_date"] < df["created_date"]).sum()
    if date_violations > 0:
        results["failed"].append(
            f"{date_violations} deals have closed_date before created_date"
        )
    else:
        results["passed"].append("All deals have valid date ordering")

    # Check positive deal amounts
    negative_amounts = (df["deal_amount"] <= 0).sum()
    if negative_amounts > 0:
        results["failed"].append(f"{negative_amounts} deals have non-positive amounts")
    else:
        results["passed"].append("All deal amounts are positive")

    return results


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-based derived features to the dataset.

    Features added:
    - created_quarter, closed_quarter: Calendar quarter (e.g., '2023Q1')
    - created_month: Year-month period
    - created_year: Year as integer
    - deal_age_days: Days from creation to close
    - is_quarter_end_deal: Whether deal was created in last month of quarter
    - day_of_week_created: Day of week (0=Monday)
    """
    df = df.copy()

    df["created_quarter"] = df["created_date"].dt.to_period("Q").astype(str)
    df["closed_quarter"] = df["closed_date"].dt.to_period("Q").astype(str)
    df["created_month"] = df["created_date"].dt.to_period("M").astype(str)
    df["created_year"] = df["created_date"].dt.year

    # Is deal created in the last month of a quarter (quarter-end rush)?
    df["is_quarter_end_deal"] = df["created_date"].dt.month.isin([3, 6, 9, 12])

    df["day_of_week_created"] = df["created_date"].dt.dayofweek

    return df


def encode_deal_stage(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode deal_stage as an ordinal numeric feature reflecting pipeline progression.

    Stage ordering: Qualified(1) -> Demo(2) -> Proposal(3) -> Negotiation(4) -> Closed(5)
    """
    df = df.copy()
    stage_map = {stage: i + 1 for i, stage in enumerate(DEAL_STAGE_ORDER)}
    df["deal_stage_ordinal"] = df["deal_stage"].map(stage_map)
    return df


def prepare_dataset(filepath: str = "data/skygeni_sales_data.csv") -> pd.DataFrame:
    """
    Full data preparation pipeline: load, validate, enrich.

    This is the main entry point for downstream analysis modules.
    """
    df = load_data(filepath)
    validation = validate_data(df)

    # Print validation summary
    print("=== Data Validation ===")
    for item in validation["passed"]:
        print(f"  [PASS] {item}")
    for item in validation["failed"]:
        print(f"  [FAIL] {item}")
    for item in validation["warnings"]:
        print(f"  [WARN] {item}")
    print()

    if validation["failed"]:
        print("WARNING: Data has validation failures. Results may be unreliable.")

    df = add_temporal_features(df)
    df = encode_deal_stage(df)

    # Add binary outcome for modeling
    df["is_won"] = (df["outcome"] == "Won").astype(int)

    return df
