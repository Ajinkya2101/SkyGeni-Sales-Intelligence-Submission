"""
Feature engineering for the Deal Risk Scoring model.

Transforms raw deal data into model-ready features with clear business meaning.
Each feature is documented with its rationale and expected predictive signal.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List


# ---------------------------------------------------------------------------
# Feature definitions with business rationale
# ---------------------------------------------------------------------------
FEATURE_DOCS = {
    "deal_amount_log": (
        "Log-transformed deal amount. Large deals behave differently from small "
        "ones, and log transformation reduces skew while preserving relative ordering."
    ),
    "sales_cycle_days": (
        "Raw sales cycle length. Longer cycles often indicate deal complexity "
        "or buyer hesitation, both risk factors."
    ),
    "deal_stage_ordinal": (
        "Pipeline stage as ordinal (1=Qualified through 5=Closed). Later stages "
        "generally indicate higher commitment from the buyer."
    ),
    "amount_per_cycle_day": (
        "Deal amount divided by cycle days. Measures 'deal intensity' — "
        "high-value deals that drag on may signal negotiation difficulties."
    ),
    "is_large_deal": (
        "Binary flag for deals above the 75th percentile in amount. "
        "Large deals often have different dynamics (more stakeholders, longer cycles)."
    ),
    "is_long_cycle": (
        "Binary flag for deals with cycle time above 75th percentile. "
        "Extended sales cycles are a classic risk indicator."
    ),
    "is_quarter_end_deal": (
        "Whether the deal was created in a quarter-end month (Mar/Jun/Sep/Dec). "
        "Quarter-end pressure can lead to deals that are pushed through without "
        "proper qualification."
    ),
    "rep_historical_win_rate": (
        "The sales rep's historical win rate across all their deals. "
        "Rep capability is a strong predictor of deal outcomes."
    ),
    "rep_avg_deal_size": (
        "Average deal size handled by this rep. Reps assigned larger deals "
        "may face different challenges."
    ),
    "rep_deal_count": (
        "Number of deals handled by this rep. Proxy for experience level."
    ),
    "industry_win_rate": (
        "Historical win rate for deals in this industry. Some industries "
        "have structurally different buying patterns."
    ),
    "region_win_rate": (
        "Historical win rate for deals in this region."
    ),
    "product_win_rate": (
        "Historical win rate for this product type."
    ),
    "lead_source_win_rate": (
        "Historical win rate by lead source. Referrals vs cold outbound "
        "can have very different conversion patterns."
    ),
    "cycle_vs_segment_median": (
        "Ratio of this deal's cycle time to the median cycle time for its "
        "industry-region segment. Deals taking much longer than peers are riskier."
    ),
    "amount_vs_segment_median": (
        "Ratio of this deal's amount to the median for its segment. "
        "Unusually large deals within a segment may face extra scrutiny."
    ),
}


def build_rep_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute sales rep aggregate features using leave-one-out encoding
    to prevent data leakage in the target variable.

    For each deal, the rep's statistics are computed from all OTHER deals
    by that rep, not including the current deal.
    """
    df = df.copy()

    # Global rep stats (used for reps with only 1 deal as fallback)
    global_win_rate = df["is_won"].mean()
    global_avg_amount = df["deal_amount"].mean()

    rep_stats = df.groupby("sales_rep_id").agg(
        rep_total_wins=("is_won", "sum"),
        rep_total_amount=("deal_amount", "sum"),
        rep_deal_count=("deal_id", "count"),
    ).reset_index()

    df = df.merge(rep_stats, on="sales_rep_id", how="left")

    # Leave-one-out: subtract current deal's contribution
    df["rep_historical_win_rate"] = np.where(
        df["rep_deal_count"] > 1,
        (df["rep_total_wins"] - df["is_won"]) / (df["rep_deal_count"] - 1),
        global_win_rate,  # Fallback for single-deal reps
    )
    df["rep_avg_deal_size"] = np.where(
        df["rep_deal_count"] > 1,
        (df["rep_total_amount"] - df["deal_amount"]) / (df["rep_deal_count"] - 1),
        global_avg_amount,
    )

    df.drop(columns=["rep_total_wins", "rep_total_amount"], inplace=True)
    return df


def build_segment_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute segment-level features (industry, region, product, lead source)
    using leave-one-out encoding to prevent leakage.
    """
    df = df.copy()
    global_win_rate = df["is_won"].mean()

    for col, feat_name in [
        ("industry", "industry_win_rate"),
        ("region", "region_win_rate"),
        ("product_type", "product_win_rate"),
        ("lead_source", "lead_source_win_rate"),
    ]:
        group_stats = df.groupby(col).agg(
            _total_wins=("is_won", "sum"),
            _count=("deal_id", "count"),
        ).reset_index()
        group_stats.columns = [col, f"{col}_total_wins", f"{col}_count"]

        df = df.merge(group_stats, on=col, how="left")
        df[feat_name] = np.where(
            df[f"{col}_count"] > 1,
            (df[f"{col}_total_wins"] - df["is_won"]) / (df[f"{col}_count"] - 1),
            global_win_rate,
        )
        df.drop(columns=[f"{col}_total_wins", f"{col}_count"], inplace=True)

    return df


def build_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build features that compare a deal against its segment peers.

    These relative features capture whether a deal is unusually slow
    or unusually large compared to similar deals.
    """
    df = df.copy()

    # Compute segment medians (industry x region)
    segment_medians = df.groupby(["industry", "region"]).agg(
        segment_median_cycle=("sales_cycle_days", "median"),
        segment_median_amount=("deal_amount", "median"),
    ).reset_index()

    df = df.merge(segment_medians, on=["industry", "region"], how="left")

    df["cycle_vs_segment_median"] = (
        df["sales_cycle_days"] / df["segment_median_amount"].clip(lower=1)
    )
    # Fix: use segment_median_cycle for cycle comparison
    df["cycle_vs_segment_median"] = (
        df["sales_cycle_days"] / df["segment_median_cycle"].clip(lower=1)
    )
    df["amount_vs_segment_median"] = (
        df["deal_amount"] / df["segment_median_amount"].clip(lower=1)
    )

    df.drop(columns=["segment_median_cycle", "segment_median_amount"], inplace=True)
    return df


def build_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master feature engineering pipeline.

    Applies all feature transformations and returns the enriched dataset.
    """
    df = df.copy()

    # --- Numerical transforms ---
    df["deal_amount_log"] = np.log1p(df["deal_amount"])

    # --- Deal intensity ---
    df["amount_per_cycle_day"] = df["deal_amount"] / df["sales_cycle_days"].clip(lower=1)

    # --- Threshold-based flags ---
    amount_p75 = df["deal_amount"].quantile(0.75)
    cycle_p75 = df["sales_cycle_days"].quantile(0.75)

    df["is_large_deal"] = (df["deal_amount"] > amount_p75).astype(int)
    df["is_long_cycle"] = (df["sales_cycle_days"] > cycle_p75).astype(int)

    # Ensure is_quarter_end_deal is int
    df["is_quarter_end_deal"] = df["is_quarter_end_deal"].astype(int)

    # --- Rep features ---
    df = build_rep_features(df)

    # --- Segment features ---
    df = build_segment_features(df)

    # --- Relative features ---
    df = build_relative_features(df)

    return df


def get_feature_columns() -> List[str]:
    """Return the list of feature columns used by the model."""
    return [
        "deal_amount_log",
        "sales_cycle_days",
        "deal_stage_ordinal",
        "amount_per_cycle_day",
        "is_large_deal",
        "is_long_cycle",
        "is_quarter_end_deal",
        "rep_historical_win_rate",
        "rep_avg_deal_size",
        "rep_deal_count",
        "industry_win_rate",
        "region_win_rate",
        "product_win_rate",
        "lead_source_win_rate",
        "cycle_vs_segment_median",
        "amount_vs_segment_median",
    ]
