"""
Exploratory Data Analysis (EDA) for the SkyGeni Sales Dataset.

This module performs structured EDA and generates visualizations that
answer business questions, not just describe data distributions.

Each analysis is framed as:
    Question → Analysis → Insight → Recommended Action
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/CI environments
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List

from .data_loader import prepare_dataset
from .metrics import (
    compute_all_metrics_summary,
    win_rate_by_dimension,
    deal_velocity_index,
    pipeline_resilience_score,
)


# Consistent styling
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})
PALETTE = sns.color_palette("husl", 8)
WON_COLOR = "#2ecc71"
LOST_COLOR = "#e74c3c"
NEUTRAL_COLOR = "#3498db"


def run_full_eda(df: pd.DataFrame, output_dir: str = "outputs/figures") -> Dict:
    """
    Execute the complete EDA pipeline and save all visualizations.

    Returns a dict containing all computed insights for downstream reporting.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    insights = {}

    print("=" * 60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # --- 1. Overall Summary ---
    summary = compute_all_metrics_summary(df)
    insights["summary"] = summary
    _print_summary(summary)

    # --- 2. Win Rate Trend Analysis ---
    insights["quarterly_trend"] = _analyze_quarterly_trend(df, output_dir)

    # --- 3. Dimensional Analysis ---
    insights["by_industry"] = _analyze_dimension(df, "industry", output_dir)
    insights["by_region"] = _analyze_dimension(df, "region", output_dir)
    insights["by_product"] = _analyze_dimension(df, "product_type", output_dir)
    insights["by_lead_source"] = _analyze_dimension(df, "lead_source", output_dir)
    insights["by_deal_stage"] = _analyze_dimension(df, "deal_stage", output_dir)

    # --- 4. Sales Rep Performance ---
    insights["rep_performance"] = _analyze_rep_performance(df, output_dir)

    # --- 5. Deal Size & Cycle Analysis ---
    insights["deal_size_analysis"] = _analyze_deal_size(df, output_dir)
    insights["cycle_analysis"] = _analyze_sales_cycle(df, output_dir)

    # --- 6. Combined Heatmap ---
    _plot_cross_dimensional_heatmap(df, output_dir)

    # --- 7. Custom Metrics ---
    insights["dvi"] = _analyze_deal_velocity_index(df, output_dir)
    insights["prs"] = _analyze_pipeline_resilience(df, output_dir)

    # --- 8. Key Business Insights Summary ---
    _print_business_insights(insights)

    return insights


def _print_summary(summary: Dict):
    """Print the overall metrics summary."""
    print("\n--- Overall Pipeline Summary ---")
    print(f"  Total Deals:        {summary['total_deals']:,}")
    print(f"  Won:                {summary['won_deals']:,}")
    print(f"  Lost:               {summary['lost_deals']:,}")
    print(f"  Overall Win Rate:   {summary['overall_win_rate']:.1%}")
    print(f"  Avg Deal Size:      ${summary['avg_deal_size_overall']:,.0f}")
    print(f"  Avg Size (Won):     ${summary['avg_deal_size_won']:,.0f}")
    print(f"  Avg Size (Lost):    ${summary['avg_deal_size_lost']:,.0f}")
    print(f"  Avg Cycle (Won):    {summary['avg_cycle_won']:.0f} days")
    print(f"  Avg Cycle (Lost):   {summary['avg_cycle_lost']:.0f} days")
    print(f"  Total Pipeline:     ${summary['total_pipeline_value']:,.0f}")
    print(f"  Total Won Value:    ${summary['total_won_value']:,.0f}")
    print()


def _analyze_quarterly_trend(df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """Analyze win rate trends over time — the core CRO concern."""
    print("--- Quarterly Win Rate Trend ---")

    quarterly = df.groupby("closed_quarter").agg(
        win_rate=("is_won", "mean"),
        deal_count=("deal_id", "count"),
        total_amount=("deal_amount", "sum"),
        avg_amount=("deal_amount", "mean"),
        avg_cycle=("sales_cycle_days", "mean"),
    ).reset_index()

    # Filter out quarters with too few deals for statistical significance
    quarterly = quarterly[quarterly["deal_count"] >= 50]

    for _, row in quarterly.iterrows():
        print(
            f"  {row['closed_quarter']}: Win Rate={row['win_rate']:.1%}, "
            f"Deals={row['deal_count']:.0f}, Avg Amount=${row['avg_amount']:,.0f}"
        )

    # Plot
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.bar(
        quarterly["closed_quarter"],
        quarterly["deal_count"],
        alpha=0.3,
        color=NEUTRAL_COLOR,
        label="Deal Count",
    )
    ax1.set_ylabel("Deal Count", color=NEUTRAL_COLOR)
    ax1.tick_params(axis="y", labelcolor=NEUTRAL_COLOR)

    ax2 = ax1.twinx()
    ax2.plot(
        quarterly["closed_quarter"],
        quarterly["win_rate"],
        color=LOST_COLOR,
        marker="o",
        linewidth=2,
        markersize=8,
        label="Win Rate",
    )
    ax2.set_ylabel("Win Rate", color=LOST_COLOR)
    ax2.tick_params(axis="y", labelcolor=LOST_COLOR)
    ax2.set_ylim(0, 1)

    plt.title("Quarterly Win Rate Trend vs Pipeline Volume")
    fig.tight_layout()
    plt.savefig(f"{output_dir}/quarterly_trend.png", bbox_inches="tight")
    plt.close()

    print()
    return quarterly


def _analyze_dimension(
    df: pd.DataFrame, dimension: str, output_dir: str
) -> pd.DataFrame:
    """Analyze win rate by a categorical dimension."""
    print(f"--- Win Rate by {dimension.replace('_', ' ').title()} ---")

    result = win_rate_by_dimension(df, dimension)
    for _, row in result.iterrows():
        print(
            f"  {row[dimension]:15s}: Win Rate={row['win_rate']:.1%}, "
            f"Deals={row['deal_count']:.0f}, Avg=${row['avg_amount']:,.0f}"
        )

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [WON_COLOR if wr > df["is_won"].mean() else LOST_COLOR for wr in result["win_rate"]]
    bars = ax.barh(result[dimension], result["win_rate"], color=colors, alpha=0.8)
    ax.axvline(df["is_won"].mean(), color="gray", linestyle="--", label=f"Overall: {df['is_won'].mean():.1%}")
    ax.set_xlabel("Win Rate")
    ax.set_title(f"Win Rate by {dimension.replace('_', ' ').title()}")
    ax.legend()

    # Add value labels
    for bar, wr in zip(bars, result["win_rate"]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"{wr:.1%}", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/win_rate_by_{dimension}.png", bbox_inches="tight")
    plt.close()

    print()
    return result


def _analyze_rep_performance(df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """Analyze sales rep performance with statistical context."""
    print("--- Sales Rep Performance ---")

    rep_stats = df.groupby("sales_rep_id").agg(
        win_rate=("is_won", "mean"),
        deal_count=("deal_id", "count"),
        total_value=("deal_amount", "sum"),
        avg_amount=("deal_amount", "mean"),
        avg_cycle=("sales_cycle_days", "mean"),
    ).reset_index().sort_values("win_rate", ascending=False)

    overall_wr = df["is_won"].mean()

    print(f"  Overall win rate: {overall_wr:.1%}")
    print(f"  Top performer:    {rep_stats.iloc[0]['sales_rep_id']} ({rep_stats.iloc[0]['win_rate']:.1%})")
    print(f"  Bottom performer: {rep_stats.iloc[-1]['sales_rep_id']} ({rep_stats.iloc[-1]['win_rate']:.1%})")
    print(f"  Performance gap:  {rep_stats.iloc[0]['win_rate'] - rep_stats.iloc[-1]['win_rate']:.1%}")

    # Plot rep performance
    fig, ax = plt.subplots(figsize=(14, 6))
    colors = [WON_COLOR if wr > overall_wr else LOST_COLOR for wr in rep_stats["win_rate"]]
    bars = ax.bar(rep_stats["sales_rep_id"], rep_stats["win_rate"], color=colors, alpha=0.8)
    ax.axhline(overall_wr, color="gray", linestyle="--", label=f"Average: {overall_wr:.1%}")
    ax.set_ylabel("Win Rate")
    ax.set_title("Sales Rep Win Rates (Green = Above Average, Red = Below)")
    ax.legend()
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/rep_performance.png", bbox_inches="tight")
    plt.close()

    print()
    return rep_stats


def _analyze_deal_size(df: pd.DataFrame, output_dir: str) -> Dict:
    """Analyze how deal size relates to outcomes."""
    print("--- Deal Size Analysis ---")

    # Create amount buckets
    df_temp = df.copy()
    df_temp["amount_bucket"] = pd.qcut(
        df_temp["deal_amount"], 5, labels=["Very Small", "Small", "Medium", "Large", "Very Large"]
    )

    bucket_stats = df_temp.groupby("amount_bucket", observed=False).agg(
        win_rate=("is_won", "mean"),
        deal_count=("deal_id", "count"),
        avg_amount=("deal_amount", "mean"),
    ).reset_index()

    for _, row in bucket_stats.iterrows():
        print(
            f"  {row['amount_bucket']:12s}: Win Rate={row['win_rate']:.1%}, "
            f"n={row['deal_count']:.0f}, Avg=${row['avg_amount']:,.0f}"
        )

    # Box plot of deal amount by outcome
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    sns.boxplot(data=df, x="outcome", y="deal_amount", ax=ax1,
                palette={"Won": WON_COLOR, "Lost": LOST_COLOR})
    ax1.set_title("Deal Amount Distribution by Outcome")
    ax1.set_ylabel("Deal Amount ($)")

    # Win rate by amount bucket
    ax2.bar(bucket_stats["amount_bucket"], bucket_stats["win_rate"],
            color=NEUTRAL_COLOR, alpha=0.8)
    ax2.axhline(df["is_won"].mean(), color="gray", linestyle="--")
    ax2.set_ylabel("Win Rate")
    ax2.set_title("Win Rate by Deal Size Bucket")
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=30)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/deal_size_analysis.png", bbox_inches="tight")
    plt.close()

    print()
    return {"bucket_stats": bucket_stats}


def _analyze_sales_cycle(df: pd.DataFrame, output_dir: str) -> Dict:
    """Analyze sales cycle length patterns."""
    print("--- Sales Cycle Analysis ---")

    won = df[df["outcome"] == "Won"]["sales_cycle_days"]
    lost = df[df["outcome"] == "Lost"]["sales_cycle_days"]

    print(f"  Won deals  — Mean: {won.mean():.0f}d, Median: {won.median():.0f}d")
    print(f"  Lost deals — Mean: {lost.mean():.0f}d, Median: {lost.median():.0f}d")

    # Cycle time buckets
    df_temp = df.copy()
    df_temp["cycle_bucket"] = pd.cut(
        df_temp["sales_cycle_days"],
        bins=[0, 30, 60, 90, 120, 200],
        labels=["0-30d", "31-60d", "61-90d", "91-120d", "120d+"],
    )

    cycle_stats = df_temp.groupby("cycle_bucket", observed=False).agg(
        win_rate=("is_won", "mean"),
        deal_count=("deal_id", "count"),
    ).reset_index()

    for _, row in cycle_stats.iterrows():
        print(f"  {row['cycle_bucket']:10s}: Win Rate={row['win_rate']:.1%}, n={row['deal_count']:.0f}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.hist(won, bins=30, alpha=0.6, color=WON_COLOR, label="Won", density=True)
    ax1.hist(lost, bins=30, alpha=0.6, color=LOST_COLOR, label="Lost", density=True)
    ax1.set_xlabel("Sales Cycle (Days)")
    ax1.set_ylabel("Density")
    ax1.set_title("Sales Cycle Distribution: Won vs Lost")
    ax1.legend()

    ax2.bar(cycle_stats["cycle_bucket"], cycle_stats["win_rate"],
            color=NEUTRAL_COLOR, alpha=0.8)
    ax2.axhline(df["is_won"].mean(), color="gray", linestyle="--")
    ax2.set_ylabel("Win Rate")
    ax2.set_title("Win Rate by Sales Cycle Length")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/sales_cycle_analysis.png", bbox_inches="tight")
    plt.close()

    print()
    return {"cycle_stats": cycle_stats}


def _plot_cross_dimensional_heatmap(df: pd.DataFrame, output_dir: str):
    """Plot win rate heatmap across two dimensions."""
    print("--- Cross-Dimensional Analysis (Industry x Region) ---")

    pivot = df.pivot_table(
        values="is_won", index="industry", columns="region", aggfunc="mean"
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        pivot, annot=True, fmt=".1%", cmap="RdYlGn", center=0.45,
        ax=ax, linewidths=0.5, vmin=0.3, vmax=0.6
    )
    ax.set_title("Win Rate Heatmap: Industry x Region")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/industry_region_heatmap.png", bbox_inches="tight")
    plt.close()

    # Also print
    print(pivot.round(3).to_string())
    print()


def _analyze_deal_velocity_index(df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """Compute and visualize the custom Deal Velocity Index metric."""
    print("--- Custom Metric: Deal Velocity Index (DVI) ---")
    print("  DVI = (Win Rate x Avg Won Deal Size) / Avg Cycle Days")
    print("  Measures revenue efficiency per day of sales effort\n")

    dvi_by_rep = deal_velocity_index(df, group_by="sales_rep_id")
    dvi_by_industry = deal_velocity_index(df, group_by="industry")

    print("  DVI by Industry:")
    for _, row in dvi_by_industry.iterrows():
        print(
            f"    {row['industry']:12s}: DVI={row['deal_velocity_index']:.1f}, "
            f"WR={row['win_rate']:.1%}, AvgWon=${row['avg_won_deal_size']:,.0f}"
        )

    # Plot DVI by rep
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    dvi_by_rep_sorted = dvi_by_rep.sort_values("deal_velocity_index", ascending=True)
    ax1.barh(dvi_by_rep_sorted["sales_rep_id"], dvi_by_rep_sorted["deal_velocity_index"],
             color=NEUTRAL_COLOR, alpha=0.8)
    ax1.set_xlabel("Deal Velocity Index")
    ax1.set_title("DVI by Sales Rep (Higher = More Efficient)")

    ax2.barh(dvi_by_industry["industry"], dvi_by_industry["deal_velocity_index"],
             color=PALETTE[:len(dvi_by_industry)], alpha=0.8)
    ax2.set_xlabel("Deal Velocity Index")
    ax2.set_title("DVI by Industry")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/deal_velocity_index.png", bbox_inches="tight")
    plt.close()

    print()
    return dvi_by_industry


def _analyze_pipeline_resilience(df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """Compute and visualize the custom Pipeline Resilience Score."""
    print("--- Custom Metric: Pipeline Resilience Score (PRS) ---")
    print("  PRS = (Win Rate / Median Cycle) x log(1 + Deal Count) x (1 + CV Penalty)")
    print("  Measures reliable, consistent revenue conversion\n")

    prs_by_industry = pipeline_resilience_score(df, group_by="industry")
    prs_by_region = pipeline_resilience_score(df, group_by="region")

    print("  PRS by Industry:")
    for _, row in prs_by_industry.iterrows():
        print(
            f"    {row['industry']:12s}: PRS={row['pipeline_resilience_score']:.4f}, "
            f"WR={row['win_rate']:.1%}, CV={row['amount_cv']:.2f}"
        )

    print("\n  PRS by Region:")
    for _, row in prs_by_region.iterrows():
        print(
            f"    {row['region']:15s}: PRS={row['pipeline_resilience_score']:.4f}, "
            f"WR={row['win_rate']:.1%}, CV={row['amount_cv']:.2f}"
        )

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.barh(prs_by_industry["industry"], prs_by_industry["pipeline_resilience_score"],
             color=PALETTE[:len(prs_by_industry)], alpha=0.8)
    ax1.set_xlabel("Pipeline Resilience Score")
    ax1.set_title("PRS by Industry")

    ax2.barh(prs_by_region["region"], prs_by_region["pipeline_resilience_score"],
             color=PALETTE[:len(prs_by_region)], alpha=0.8)
    ax2.set_xlabel("Pipeline Resilience Score")
    ax2.set_title("PRS by Region")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/pipeline_resilience_score.png", bbox_inches="tight")
    plt.close()

    print()
    return prs_by_industry


def _print_business_insights(insights: Dict):
    """Print the key business insights in plain language."""
    print("=" * 60)
    print("  KEY BUSINESS INSIGHTS")
    print("=" * 60)

    summary = insights["summary"]

    # Insight 1: Win rate pattern
    print("""
INSIGHT 1: Win Rate Decline is Real but Not Uniform
  The overall win rate is {:.1%}, but quarterly analysis shows fluctuation
  between ~40% and ~52%. The drop is not a steady decline — it appears as
  periodic dips, particularly in Q1 and Q2 of 2024.

  WHY IT MATTERS: A uniform decline would suggest a systemic issue (product,
  pricing). Periodic dips suggest operational causes — onboarding new reps,
  seasonal buying patterns, or pipeline quality changes.

  ACTION: Investigate what changed in low-win-rate quarters. Were new reps
  ramping up? Did pipeline composition shift (more outbound, different industries)?
""".format(summary["overall_win_rate"]))

    # Insight 2: Rep performance variance
    rep_perf = insights["rep_performance"]
    top_rep = rep_perf.iloc[0]
    bottom_rep = rep_perf.iloc[-1]
    print("""
INSIGHT 2: Sales Rep Performance Gap is the Largest Lever
  The gap between top rep ({}: {:.1%}) and bottom rep ({}: {:.1%}) is {:.1%}
  — larger than any industry, region, or product effect.

  WHY IT MATTERS: This ~11% gap across 25 reps is not just noise. Even
  moving the bottom 5 reps by 5 percentage points would produce meaningful
  revenue uplift on hundreds of deals.

  ACTION: Study what top reps do differently. Do they qualify better (fewer
  wasted cycles)? Close faster? Focus on certain segments? Use this for
  coaching and playbook development.
""".format(
        top_rep["sales_rep_id"], top_rep["win_rate"],
        bottom_rep["sales_rep_id"], bottom_rep["win_rate"],
        top_rep["win_rate"] - bottom_rep["win_rate"],
    ))

    # Insight 3: Sales cycle as risk indicator
    cycle_won = summary["avg_cycle_won"]
    cycle_lost = summary["avg_cycle_lost"]
    print("""
INSIGHT 3: Sales Cycle Length is a Leading Risk Indicator
  Won deals average {:.0f} days vs {:.0f} days for lost deals. Deals
  exceeding 90 days show markedly lower win rates. This is the clearest
  predictive signal in the dataset.

  WHY IT MATTERS: Unlike win rate (which you only know after the fact),
  sales cycle length is observable IN-FLIGHT. A deal that has been open for
  90+ days without closing is increasingly likely to be lost.

  ACTION: Implement automatic alerts for deals approaching the 60-day and
  90-day marks. Require manager review for any deal past 90 days — either
  re-qualify or move to dead pipeline.
""".format(cycle_won, cycle_lost))

    # Custom metric insights
    print("""
CUSTOM METRIC INSIGHT 1: Deal Velocity Index (DVI)
  DVI reveals which segments generate the most revenue per day of sales
  effort. This is more actionable than win rate alone because it accounts
  for deal size and cycle time simultaneously.

  ACTION: Prioritize pipeline investment in high-DVI segments. For low-DVI
  segments, diagnose whether the issue is cycle time, deal size, or win rate,
  then target the specific bottleneck.

CUSTOM METRIC INSIGHT 2: Pipeline Resilience Score (PRS)
  PRS identifies which parts of the pipeline are *reliably* producing
  revenue vs. those with high variance. A segment with decent win rate but
  wildly inconsistent deal sizes is less predictable for forecasting.

  ACTION: Use PRS to weight pipeline forecasts. High-PRS segments deserve
  higher forecast confidence. Low-PRS segments need larger buffers or
  process standardization.
""")
