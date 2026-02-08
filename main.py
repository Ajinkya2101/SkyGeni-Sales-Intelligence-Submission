#!/usr/bin/env python3
"""
SkyGeni Sales Intelligence Challenge — Main Entry Point

Usage:
    python main.py                  # Run full pipeline (EDA + Risk Scoring)
    python main.py --eda-only       # Run only EDA
    python main.py --score-only     # Run only Deal Risk Scoring
    python main.py --help           # Show help

This script orchestrates the complete analysis pipeline:
1. Data loading and validation
2. Exploratory Data Analysis with business insights
3. Deal Risk Scoring model training and evaluation
4. Pipeline risk assessment with actionable outputs
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime

# Ensure src is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np

from src.data_loader import prepare_dataset
from src.eda import run_full_eda
from src.deal_risk_scorer import DealRiskScorer
from src.metrics import compute_all_metrics_summary


def run_eda(df: pd.DataFrame) -> dict:
    """Execute the Exploratory Data Analysis pipeline."""
    print("\n" + "=" * 70)
    print("  PART 2: EXPLORATORY DATA ANALYSIS & INSIGHTS")
    print("=" * 70 + "\n")

    insights = run_full_eda(df, output_dir="outputs/figures")
    return insights


def run_deal_risk_scoring(df: pd.DataFrame) -> pd.DataFrame:
    """
    Execute the Deal Risk Scoring pipeline.

    Strategy:
    1. Train on historical closed deals (known outcomes)
    2. Evaluate using cross-validation (honest out-of-fold predictions)
    3. Score ALL deals to demonstrate the system (in production, only open deals)
    4. Generate pipeline risk summary for executive consumption
    """
    print("\n" + "=" * 70)
    print("  PART 3: DEAL RISK SCORING ENGINE")
    print("=" * 70 + "\n")

    # --- Train ---
    print("Training deal risk model on historical data...")
    print(f"  Dataset: {len(df):,} deals ({(df['outcome']=='Won').sum():,} Won, "
          f"{(df['outcome']=='Lost').sum():,} Lost)\n")

    scorer = DealRiskScorer(regularization_strength=1.0)
    metrics = scorer.train(df)

    # --- Feature Importance ---
    print("\n--- Feature Importance (Top Risk Drivers) ---")
    importance = scorer.get_feature_importance_report()
    for _, row in importance.head(10).iterrows():
        direction = "+" if row["coefficient"] > 0 else "-"
        print(f"  {direction} {row['feature']:30s} coef={row['coefficient']:+.4f}")

    # --- Score deals ---
    print("\n--- Scoring All Deals ---")
    scored = scorer.score_deals(df)

    # --- Risk Distribution ---
    print("\n--- Pipeline Risk Distribution ---")
    risk_summary = scorer.generate_pipeline_risk_summary(scored)

    print(f"  Total Pipeline Value:    ${risk_summary['total_pipeline_value']:>14,.0f}")
    print(f"  Expected Revenue:        ${risk_summary['expected_revenue']:>14,.0f}")
    print(f"  At-Risk Value (Cr+Hi):   ${risk_summary['at_risk_value']:>14,.0f}")
    print()

    for tier in ["Critical", "High", "Medium", "Low"]:
        info = risk_summary["risk_distribution"][tier]
        print(
            f"  {tier:10s}: {info['count']:>5d} deals | "
            f"${info['total_value']:>12,.0f} | "
            f"Avg Loss Prob: {info['avg_loss_probability']:.1%}"
        )

    # --- Sample High-Risk Deals ---
    print("\n--- Top 10 Highest-Risk Deals ---")
    high_risk = scored.head(10)
    for _, deal in high_risk.iterrows():
        print(f"\n  Deal {deal['deal_id']} | {deal['risk_tier']} Risk | "
              f"Loss Prob: {deal['loss_probability']:.1%}")
        print(f"    Amount: ${deal['deal_amount']:,.0f} | "
              f"Industry: {deal['industry']} | Region: {deal['region']}")
        print(f"    Rep: {deal['sales_rep_id']} | Stage: {deal['deal_stage']} | "
              f"Cycle: {deal['sales_cycle_days']}d")
        if deal["risk_factors"]:
            print(f"    Risk Factors:")
            for factor in deal["risk_factors"][:3]:
                print(f"      - {factor}")
        if deal["recommended_actions"]:
            print(f"    Actions:")
            for action in deal["recommended_actions"][:2]:
                print(f"      - {action}")

    # --- Save outputs ---
    _save_outputs(scored, risk_summary, importance, metrics)

    return scored


def _save_outputs(
    scored: pd.DataFrame,
    risk_summary: dict,
    importance: pd.DataFrame,
    metrics: dict,
):
    """Save all outputs to files for downstream consumption."""
    output_dir = Path("outputs/reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Scored deals (full output)
    scored_export = scored.drop(columns=["risk_factors", "recommended_actions"], errors="ignore")
    scored_export.to_csv(output_dir / "scored_deals.csv", index=False)
    print(f"\n  Saved: {output_dir}/scored_deals.csv")

    # Top risk deals with explanations
    top_risk = scored.head(50).copy()
    top_risk["risk_factors_text"] = top_risk["risk_factors"].apply(lambda x: " | ".join(x) if x else "")
    top_risk["actions_text"] = top_risk["recommended_actions"].apply(lambda x: " | ".join(x) if x else "")
    export_cols = [
        "deal_id", "deal_amount", "industry", "region", "product_type",
        "sales_rep_id", "deal_stage", "sales_cycle_days",
        "loss_probability", "risk_tier", "risk_factors_text", "actions_text",
    ]
    top_risk[export_cols].to_csv(output_dir / "top_risk_deals.csv", index=False)
    print(f"  Saved: {output_dir}/top_risk_deals.csv")

    # Feature importance
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    print(f"  Saved: {output_dir}/feature_importance.csv")

    # Risk summary JSON
    # Convert numpy types for JSON serialization
    def _convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable_summary = json.loads(
        json.dumps(risk_summary, default=_convert)
    )
    serializable_metrics = {
        k: v for k, v in metrics.items()
        if k != "classification_report"
    }
    serializable_metrics = json.loads(
        json.dumps(serializable_metrics, default=_convert)
    )

    with open(output_dir / "risk_summary.json", "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pipeline_risk_summary": serializable_summary,
            "model_metrics": serializable_metrics,
        }, f, indent=2)
    print(f"  Saved: {output_dir}/risk_summary.json")


def _generate_model_evaluation_plots(scored: pd.DataFrame, df: pd.DataFrame):
    """Generate model evaluation visualizations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve
    from sklearn.calibration import calibration_curve

    output_dir = "outputs/figures"

    y_true = (df["outcome"] == "Lost").astype(int).values

    # We need to reorder scored to match df's order
    scored_ordered = scored.set_index("deal_id").loc[df["deal_id"]].reset_index()
    y_prob = scored_ordered["loss_probability"].values

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_true, y_prob)
    axes[0].plot(fpr, tpr, color="#3498db", linewidth=2, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    axes[1].plot(recall, precision, color="#e74c3c", linewidth=2)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")

    # Calibration Plot
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    axes[2].plot(prob_pred, prob_true, marker="o", color="#2ecc71", linewidth=2, label="Model")
    axes[2].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Perfectly Calibrated")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Fraction of Positives")
    axes[2].set_title("Calibration Plot")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(f"{output_dir}/model_evaluation.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {output_dir}/model_evaluation.png")

    # Risk tier distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    tier_counts = scored["risk_tier"].value_counts().reindex(["Critical", "High", "Medium", "Low"])
    colors = ["#e74c3c", "#e67e22", "#f39c12", "#2ecc71"]
    ax.bar(tier_counts.index, tier_counts.values, color=colors, alpha=0.85)
    ax.set_ylabel("Number of Deals")
    ax.set_title("Pipeline Risk Distribution")
    for i, (tier, count) in enumerate(tier_counts.items()):
        ax.text(i, count + 10, str(count), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/risk_distribution.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {output_dir}/risk_distribution.png")


def main():
    """Main execution pipeline."""
    print("=" * 70)
    print("  SKYGENI SALES INTELLIGENCE CHALLENGE")
    print("  Deal Risk Scoring System")
    print("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 70)

    # Parse simple args
    eda_only = "--eda-only" in sys.argv
    score_only = "--score-only" in sys.argv

    if "--help" in sys.argv:
        print(__doc__)
        sys.exit(0)

    # --- Data Loading ---
    print("\n--- Loading and Validating Data ---\n")
    df = prepare_dataset("data/skygeni_sales_data.csv")
    print(f"Loaded {len(df):,} deals spanning "
          f"{df['created_date'].min().strftime('%Y-%m-%d')} to "
          f"{df['created_date'].max().strftime('%Y-%m-%d')}\n")

    # --- EDA ---
    if not score_only:
        run_eda(df)

    # --- Deal Risk Scoring ---
    if not eda_only:
        scored = run_deal_risk_scoring(df)
        _generate_model_evaluation_plots(scored, df)

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("  All outputs saved to outputs/ directory")
    print("=" * 70)


if __name__ == "__main__":
    main()
