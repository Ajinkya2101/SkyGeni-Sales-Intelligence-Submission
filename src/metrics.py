"""
Custom and standard metrics for sales intelligence analysis.

This module defines two categories of metrics:
1. Standard sales metrics (win rate, avg deal size, etc.)
2. Custom invented metrics designed for deeper business insight:
   - Deal Velocity Index (DVI): Measures revenue efficiency per day of sales effort
   - Pipeline Resilience Score (PRS): Measures how well a segment converts despite adversity
"""

import pandas as pd
import numpy as np
from typing import Dict, Any


# ---------------------------------------------------------------------------
# Standard Metrics
# ---------------------------------------------------------------------------

def win_rate(df: pd.DataFrame) -> float:
    """Overall win rate as a fraction."""
    return (df["outcome"] == "Won").mean()


def avg_deal_size(df: pd.DataFrame, outcome: str = None) -> float:
    """Average deal amount, optionally filtered by outcome."""
    subset = df if outcome is None else df[df["outcome"] == outcome]
    return subset["deal_amount"].mean()


def avg_sales_cycle(df: pd.DataFrame, outcome: str = None) -> float:
    """Average sales cycle in days, optionally filtered by outcome."""
    subset = df if outcome is None else df[df["outcome"] == outcome]
    return subset["sales_cycle_days"].mean()


def pipeline_value(df: pd.DataFrame) -> float:
    """Total pipeline value (sum of all deal amounts)."""
    return df["deal_amount"].sum()


def weighted_pipeline_value(df: pd.DataFrame) -> float:
    """Pipeline value weighted by historical win rate of each deal's segment."""
    return (df["deal_amount"] * df.get("predicted_win_prob", 0.5)).sum()


def win_rate_by_dimension(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """
    Compute win rate grouped by a categorical dimension.

    Returns DataFrame with columns: [dimension, win_rate, deal_count, total_amount]
    """
    grouped = df.groupby(dimension).agg(
        win_rate=("is_won", "mean"),
        deal_count=("deal_id", "count"),
        total_amount=("deal_amount", "sum"),
        avg_amount=("deal_amount", "mean"),
        avg_cycle_days=("sales_cycle_days", "mean"),
    ).reset_index()
    return grouped.sort_values("win_rate", ascending=False)


# ---------------------------------------------------------------------------
# Custom Metric #1: Deal Velocity Index (DVI)
# ---------------------------------------------------------------------------

def deal_velocity_index(df: pd.DataFrame, group_by: str = None) -> pd.DataFrame:
    """
    Deal Velocity Index (DVI) - Custom Metric

    Definition:
        DVI = (Win Rate * Average Won Deal Size) / Average Sales Cycle Days

    Interpretation:
        DVI measures the revenue-generating efficiency of the sales process.
        It captures how much revenue a segment produces per day of sales effort,
        normalized by its win rate. A high DVI means deals close fast, win often,
        and are large — the trifecta of sales efficiency.

    Why it matters:
        Standard metrics look at win rate OR deal size OR cycle time in isolation.
        DVI combines all three into a single actionable number. A segment might
        have a high win rate but tiny deals (low DVI) or huge deals that take
        forever (also potentially low DVI).

    Business action:
        - Compare DVI across reps/regions/industries to find where sales effort
          yields the highest return
        - Low DVI segments need investigation: is the problem cycle time, deal
          size, or win rate?
        - Allocate resources toward high-DVI segments for maximum ROI

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with is_won, deal_amount, sales_cycle_days columns.
    group_by : str, optional
        Column to group by. If None, returns overall DVI.

    Returns
    -------
    pd.DataFrame
        DVI scores with component metrics for interpretability.
    """
    if group_by is None:
        wr = df["is_won"].mean()
        avg_won_size = df.loc[df["is_won"] == 1, "deal_amount"].mean()
        avg_cycle = df["sales_cycle_days"].mean()
        dvi = (wr * avg_won_size) / avg_cycle if avg_cycle > 0 else 0
        return pd.DataFrame([{
            "win_rate": wr,
            "avg_won_deal_size": avg_won_size,
            "avg_cycle_days": avg_cycle,
            "deal_velocity_index": dvi,
            "deal_count": len(df),
        }])

    results = []
    for name, group in df.groupby(group_by):
        wr = group["is_won"].mean()
        won_deals = group[group["is_won"] == 1]
        avg_won_size = won_deals["deal_amount"].mean() if len(won_deals) > 0 else 0
        avg_cycle = group["sales_cycle_days"].mean()
        dvi = (wr * avg_won_size) / avg_cycle if avg_cycle > 0 else 0
        results.append({
            group_by: name,
            "win_rate": wr,
            "avg_won_deal_size": avg_won_size,
            "avg_cycle_days": avg_cycle,
            "deal_velocity_index": dvi,
            "deal_count": len(group),
        })

    return pd.DataFrame(results).sort_values("deal_velocity_index", ascending=False)


# ---------------------------------------------------------------------------
# Custom Metric #2: Pipeline Resilience Score (PRS)
# ---------------------------------------------------------------------------

def pipeline_resilience_score(
    df: pd.DataFrame, group_by: str = None
) -> pd.DataFrame:
    """
    Pipeline Resilience Score (PRS) - Custom Metric

    Definition:
        PRS = (Win Rate / Median Sales Cycle Days) * log(1 + Deal Count)
              * (1 - Coefficient of Variation of Deal Amount)_clipped

    Interpretation:
        PRS measures how consistently and reliably a segment converts deals.
        Unlike raw win rate, PRS penalizes segments that:
        - Take too long to close (high cycle time)
        - Have high variance in deal sizes (unpredictable revenue)
        - Have too few deals to be statistically meaningful

        The log(deal_count) term gives credit for volume without letting it
        dominate. The CV penalty catches segments where a few outlier deals
        inflate averages.

    Why it matters:
        A CRO needs to know which parts of the pipeline are *reliably*
        producing revenue — not just which have the highest peak win rate.
        A segment with 60% win rate but wildly inconsistent deal sizes and
        long cycles is actually riskier than one with 50% win rate and
        predictable, fast-closing deals.

    Business action:
        - High PRS segments are your "reliable revenue engines" — protect them
        - Low PRS despite decent win rate signals process inconsistency
        - Use PRS to identify which segments deserve more pipeline investment
          vs. which need process improvement first

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with is_won, deal_amount, sales_cycle_days columns.
    group_by : str, optional
        Column to group by.

    Returns
    -------
    pd.DataFrame
        PRS scores with component metrics.
    """
    def _compute_prs(group: pd.DataFrame) -> Dict[str, float]:
        wr = group["is_won"].mean()
        median_cycle = group["sales_cycle_days"].median()
        deal_count = len(group)

        # Coefficient of variation of deal amounts (std / mean)
        amount_mean = group["deal_amount"].mean()
        amount_std = group["deal_amount"].std()
        cv = amount_std / amount_mean if amount_mean > 0 else 1.0

        # Clip CV penalty between 0 and 1
        cv_penalty = max(0, min(1, 1 - cv))

        # PRS formula
        volume_factor = np.log1p(deal_count)
        prs = (wr / median_cycle) * volume_factor * (1 + cv_penalty) if median_cycle > 0 else 0

        return {
            "win_rate": wr,
            "median_cycle_days": median_cycle,
            "deal_count": deal_count,
            "amount_cv": cv,
            "cv_penalty": cv_penalty,
            "pipeline_resilience_score": prs,
        }

    if group_by is None:
        return pd.DataFrame([_compute_prs(df)])

    results = []
    for name, group in df.groupby(group_by):
        row = _compute_prs(group)
        row[group_by] = name
        results.append(row)

    return pd.DataFrame(results).sort_values(
        "pipeline_resilience_score", ascending=False
    )


def compute_all_metrics_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute a comprehensive metrics summary for the dataset.

    Returns a dict with all standard and custom metrics.
    """
    summary = {
        "total_deals": len(df),
        "won_deals": (df["outcome"] == "Won").sum(),
        "lost_deals": (df["outcome"] == "Lost").sum(),
        "overall_win_rate": win_rate(df),
        "avg_deal_size_overall": avg_deal_size(df),
        "avg_deal_size_won": avg_deal_size(df, "Won"),
        "avg_deal_size_lost": avg_deal_size(df, "Lost"),
        "avg_cycle_overall": avg_sales_cycle(df),
        "avg_cycle_won": avg_sales_cycle(df, "Won"),
        "avg_cycle_lost": avg_sales_cycle(df, "Lost"),
        "total_pipeline_value": pipeline_value(df),
        "total_won_value": pipeline_value(df[df["outcome"] == "Won"]),
    }
    return summary
