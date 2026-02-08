"""
Deal Risk Scoring Engine

Scores deals by their probability of loss using a two-layer approach:
1. A trained Logistic Regression model for calibrated probability estimates
2. A rule-based overlay that incorporates business heuristics

Design Philosophy:
    - Interpretability over accuracy: Sales leaders need to understand WHY
      a deal is flagged, not just that it is.
    - Calibrated probabilities: The scores should reflect true loss rates,
      not just ranking. A 70% risk score should mean ~70% of such deals are lost.
    - Actionable output: Each scored deal gets specific risk factors
      explaining what drives the score, enabling targeted intervention.

The model uses Logistic Regression intentionally:
    - Coefficients are directly interpretable as log-odds
    - Probabilities are naturally calibrated
    - Robust with small-to-medium datasets (no overfitting risk of tree ensembles)
    - Fast to train and score (production-friendly)
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    classification_report,
    precision_recall_curve,
    log_loss,
)
from sklearn.calibration import calibration_curve
from typing import Dict, List, Tuple, Optional
import warnings

from .feature_engineering import get_feature_columns, build_all_features


# ---------------------------------------------------------------------------
# Risk tier definitions
# ---------------------------------------------------------------------------
RISK_TIERS = {
    "Critical": (0.75, 1.0),   # 75-100% loss probability
    "High": (0.60, 0.75),      # 60-75% loss probability
    "Medium": (0.45, 0.60),    # 45-60% loss probability
    "Low": (0.0, 0.45),        # 0-45% loss probability
}


def assign_risk_tier(loss_prob: float) -> str:
    """Assign a deal to a risk tier based on its loss probability."""
    for tier, (low, high) in RISK_TIERS.items():
        if low <= loss_prob < high:
            return tier
    return "Critical" if loss_prob >= 0.75 else "Low"


class DealRiskScorer:
    """
    Deal Risk Scoring engine that combines ML predictions with business rules.

    Usage:
        scorer = DealRiskScorer()
        scorer.train(df_historical)
        results = scorer.score_deals(df_open_deals)

    The scorer produces:
        - loss_probability: Calibrated probability (0-1) that the deal will be lost
        - risk_tier: Categorical (Critical / High / Medium / Low)
        - risk_factors: Human-readable list of top contributing risk factors
        - recommended_actions: Suggested next steps for the sales team
    """

    def __init__(self, regularization_strength: float = 1.0):
        """
        Parameters
        ----------
        regularization_strength : float
            Inverse regularization strength (C parameter). Lower = more regularization.
            Default 1.0 provides balanced bias-variance tradeoff.
        """
        self.model = LogisticRegression(
            C=regularization_strength,
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        )
        self.scaler = StandardScaler()
        self.feature_columns = get_feature_columns()
        self.is_trained = False
        self.training_metrics = {}
        self.feature_importances = {}
        self.cv_predictions = None

    def train(self, df: pd.DataFrame, n_folds: int = 5) -> Dict:
        """
        Train the risk scoring model using cross-validated predictions.

        Uses StratifiedKFold to:
        1. Train the model on the full dataset
        2. Generate out-of-fold predictions for honest evaluation
        3. Compute comprehensive evaluation metrics

        Parameters
        ----------
        df : pd.DataFrame
            Historical deal data with known outcomes.
        n_folds : int
            Number of cross-validation folds.

        Returns
        -------
        dict
            Training metrics including AUC, Brier score, calibration stats.
        """
        # Prepare features
        df_features = build_all_features(df)
        X = df_features[self.feature_columns].values
        y = (df_features["outcome"] == "Lost").astype(int).values  # 1 = Lost

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Cross-validated predictions for honest evaluation
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        cv_probs = cross_val_predict(
            self.model, X_scaled, y, cv=cv, method="predict_proba"
        )[:, 1]
        self.cv_predictions = cv_probs

        # Train final model on all data
        self.model.fit(X_scaled, y)
        self.is_trained = True

        # Compute evaluation metrics
        self.training_metrics = self._compute_metrics(y, cv_probs)

        # Extract feature importances (logistic regression coefficients)
        self.feature_importances = dict(
            zip(self.feature_columns, self.model.coef_[0])
        )

        print("=== Deal Risk Scoring Model Training Complete ===")
        print(f"  AUC-ROC:      {self.training_metrics['auc_roc']:.4f}")
        print(f"  Brier Score:  {self.training_metrics['brier_score']:.4f}")
        print(f"  Log Loss:     {self.training_metrics['log_loss']:.4f}")
        print()

        return self.training_metrics

    def _compute_metrics(self, y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
        """Compute comprehensive evaluation metrics."""
        metrics = {
            "auc_roc": roc_auc_score(y_true, y_prob),
            "brier_score": brier_score_loss(y_true, y_prob),
            "log_loss": log_loss(y_true, y_prob),
        }

        # Calibration analysis: how well do predicted probabilities match actual rates?
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
        metrics["calibration_bins"] = {
            "predicted": prob_pred.tolist(),
            "actual": prob_true.tolist(),
        }

        # Classification report at 0.5 threshold
        y_pred = (y_prob >= 0.5).astype(int)
        metrics["classification_report"] = classification_report(
            y_true, y_pred, target_names=["Won", "Lost"], output_dict=True
        )

        return metrics

    def score_deals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score deals with loss probability and generate actionable outputs.

        Parameters
        ----------
        df : pd.DataFrame
            Deals to score (can be open/current pipeline deals).

        Returns
        -------
        pd.DataFrame
            Original deal data augmented with:
            - loss_probability: float (0-1)
            - risk_tier: str (Critical/High/Medium/Low)
            - risk_factors: list of strings
            - recommended_actions: list of strings
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before scoring deals.")

        df_features = build_all_features(df)
        X = df_features[self.feature_columns].values
        X_scaled = self.scaler.transform(X)

        # Predict loss probability
        loss_probs = self.model.predict_proba(X_scaled)[:, 1]

        # Build results
        results = df.copy()
        results["loss_probability"] = loss_probs
        results["risk_tier"] = results["loss_probability"].apply(assign_risk_tier)

        # Generate risk factors for each deal
        risk_factors_list = []
        actions_list = []
        for idx in range(len(results)):
            factors, actions = self._explain_deal_risk(
                df_features.iloc[idx], loss_probs[idx], X_scaled[idx]
            )
            risk_factors_list.append(factors)
            actions_list.append(actions)

        results["risk_factors"] = risk_factors_list
        results["recommended_actions"] = actions_list

        return results.sort_values("loss_probability", ascending=False)

    def _explain_deal_risk(
        self,
        deal_row: pd.Series,
        loss_prob: float,
        scaled_features: np.ndarray,
    ) -> Tuple[List[str], List[str]]:
        """
        Generate human-readable risk factors and recommended actions for a deal.

        Uses the model coefficients and deal feature values to identify
        which features are pushing the risk score up or down.
        """
        risk_factors = []
        actions = []

        # Compute per-feature contribution to risk
        contributions = {}
        for i, feat in enumerate(self.feature_columns):
            contribution = self.model.coef_[0][i] * scaled_features[i]
            contributions[feat] = contribution

        # Sort by absolute contribution (most impactful first)
        sorted_contributions = sorted(
            contributions.items(), key=lambda x: abs(x[1]), reverse=True
        )

        # Generate risk factor explanations for top contributors
        # Use domain-aware direction: for some features, the raw value itself
        # determines whether it's a risk or positive signal, regardless of
        # how the model coefficient splits the signal (multicollinearity).
        for feat, contrib in sorted_contributions[:5]:
            direction = self._determine_explanation_direction(feat, deal_row, contrib)
            if direction:
                factor = self._feature_to_risk_factor(feat, deal_row, direction)
                if factor:
                    risk_factors.append(factor)

        # Business rule overlays
        if deal_row.get("sales_cycle_days", 0) > 90:
            risk_factors.append(
                f"Extended sales cycle ({deal_row['sales_cycle_days']} days) — "
                "deals this long close at significantly lower rates"
            )
            actions.append("Schedule executive-level check-in to re-qualify buyer intent")

        if deal_row.get("is_large_deal", 0) == 1 and deal_row.get("deal_stage_ordinal", 0) <= 2:
            risk_factors.append(
                "High-value deal still in early pipeline stage — "
                "large deals stalling early rarely recover"
            )
            actions.append("Assign senior AE or solution engineer for acceleration")

        if deal_row.get("rep_historical_win_rate", 0.5) < 0.42:
            risk_factors.append(
                f"Assigned rep has below-average win rate "
                f"({deal_row.get('rep_historical_win_rate', 0):.0%})"
            )
            actions.append("Consider pairing with a mentor rep or reassigning")

        # Generate actions based on risk tier
        tier = assign_risk_tier(loss_prob)
        if tier == "Critical":
            actions.append("Escalate to sales leadership for immediate review")
            actions.append("Validate deal qualification criteria are still met")
        elif tier == "High":
            actions.append("Schedule pipeline review with manager within this week")
            actions.append("Re-engage champion or economic buyer")
        elif tier == "Medium":
            actions.append("Monitor closely; consider adding value-add touchpoint")

        if not risk_factors:
            risk_factors.append("No dominant single risk factor — risk is distributed across multiple dimensions")

        return risk_factors, actions

    def _determine_explanation_direction(
        self, feature: str, deal_row: pd.Series, contribution: float
    ) -> Optional[str]:
        """
        Determine whether a feature should be explained as a risk or positive signal.

        For most features, we follow the model contribution sign. But for features
        where the raw value has clear domain meaning (e.g., sales_cycle_days),
        we use domain logic instead to avoid confusing explanations caused by
        multicollinearity between correlated features.
        """
        # Skip very small contributions
        if abs(contribution) < 0.05:
            return None

        # Domain-aware overrides: use raw feature value, not model coefficient
        domain_overrides = {
            "sales_cycle_days": lambda row: "risk" if row.get("sales_cycle_days", 0) > 75 else "positive",
            "rep_historical_win_rate": lambda row: "risk" if row.get("rep_historical_win_rate", 0.5) < 0.44 else "positive",
            "industry_win_rate": lambda row: "risk" if row.get("industry_win_rate", 0.5) < 0.44 else "positive",
            "region_win_rate": lambda row: "risk" if row.get("region_win_rate", 0.5) < 0.44 else "positive",
            "is_long_cycle": lambda row: "risk" if row.get("is_long_cycle", 0) == 1 else None,
            "is_large_deal": lambda row: "risk" if row.get("is_large_deal", 0) == 1 else None,
        }

        if feature in domain_overrides:
            return domain_overrides[feature](deal_row)

        # Default: follow model contribution sign
        return "risk" if contribution > 0 else "positive"

    def _feature_to_risk_factor(
        self, feature: str, deal_row: pd.Series, direction: str
    ) -> Optional[str]:
        """Convert a feature name into a human-readable risk factor."""
        explanations = {
            "sales_cycle_days": {
                "risk": f"Sales cycle ({deal_row.get('sales_cycle_days', '?')} days) is longer than typical won deals",
                "positive": f"Sales cycle ({deal_row.get('sales_cycle_days', '?')} days) is within healthy range",
            },
            "deal_amount_log": {
                "risk": f"Deal size (${deal_row.get('deal_amount', 0):,.0f}) is in a range with historically lower win rates",
                "positive": f"Deal size (${deal_row.get('deal_amount', 0):,.0f}) is in a favorable range",
            },
            "rep_historical_win_rate": {
                "risk": f"Assigned rep has a lower-than-average historical win rate",
                "positive": f"Assigned rep has a strong historical win rate",
            },
            "deal_stage_ordinal": {
                "risk": "Deal is in an earlier pipeline stage than typical won deals at this age",
                "positive": "Deal has progressed well through the pipeline",
            },
            "cycle_vs_segment_median": {
                "risk": "This deal is taking significantly longer than similar deals in its segment",
                "positive": "Deal is progressing faster than similar deals",
            },
            "amount_vs_segment_median": {
                "risk": "Deal amount is unusually high for its segment, which can signal longer decision cycles",
                "positive": "Deal amount is well-matched to the segment norm",
            },
            "industry_win_rate": {
                "risk": f"Industry ({deal_row.get('industry', '?')}) has a below-average historical win rate",
                "positive": f"Industry ({deal_row.get('industry', '?')}) has a favorable win rate history",
            },
            "region_win_rate": {
                "risk": f"Region ({deal_row.get('region', '?')}) tends to have lower conversion rates",
                "positive": f"Region ({deal_row.get('region', '?')}) has strong historical conversion",
            },
            "lead_source_win_rate": {
                "risk": f"Lead source ({deal_row.get('lead_source', '?')}) has lower-than-average conversion",
                "positive": f"Lead source ({deal_row.get('lead_source', '?')}) has strong conversion history",
            },
            "is_long_cycle": {
                "risk": "Deal is flagged as having an extended sales cycle",
                "positive": None,
            },
            "is_large_deal": {
                "risk": "High-value deal with more complex buying dynamics",
                "positive": None,
            },
            "amount_per_cycle_day": {
                "risk": "Low deal intensity (value per day) suggests stalling",
                "positive": "High deal intensity indicates momentum",
            },
            "product_win_rate": {
                "risk": f"Product type ({deal_row.get('product_type', '?')}) has a lower historical win rate",
                "positive": f"Product type ({deal_row.get('product_type', '?')}) converts well historically",
            },
            "rep_avg_deal_size": {
                "risk": "Rep typically handles different-sized deals, potential mismatch",
                "positive": "Deal size aligns with rep's typical portfolio",
            },
            "rep_deal_count": {
                "risk": "Rep has limited deal history (fewer data points for confidence)",
                "positive": "Rep has extensive deal history",
            },
            "is_quarter_end_deal": {
                "risk": "Quarter-end deal may have been rushed through qualification",
                "positive": None,
            },
        }

        feat_explanations = explanations.get(feature, {})
        return feat_explanations.get(direction)

    def get_feature_importance_report(self) -> pd.DataFrame:
        """
        Return feature importances ranked by absolute coefficient magnitude.

        Positive coefficients increase loss probability.
        Negative coefficients decrease loss probability (protective factors).
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained first.")

        report = pd.DataFrame([
            {
                "feature": feat,
                "coefficient": coef,
                "abs_coefficient": abs(coef),
                "direction": "Increases Loss Risk" if coef > 0 else "Decreases Loss Risk",
            }
            for feat, coef in self.feature_importances.items()
        ]).sort_values("abs_coefficient", ascending=False)

        return report

    def generate_pipeline_risk_summary(self, scored_deals: pd.DataFrame) -> Dict:
        """
        Generate an executive-level summary of pipeline risk.

        This is what a CRO would see in their dashboard.
        """
        summary = {
            "total_deals": len(scored_deals),
            "total_pipeline_value": scored_deals["deal_amount"].sum(),
            "risk_distribution": {},
            "at_risk_value": 0,
            "expected_revenue": 0,
        }

        for tier in ["Critical", "High", "Medium", "Low"]:
            tier_deals = scored_deals[scored_deals["risk_tier"] == tier]
            summary["risk_distribution"][tier] = {
                "count": len(tier_deals),
                "total_value": tier_deals["deal_amount"].sum(),
                "avg_loss_probability": tier_deals["loss_probability"].mean()
                if len(tier_deals) > 0
                else 0,
            }

        # At-risk value = deals in Critical + High tiers
        at_risk = scored_deals[scored_deals["risk_tier"].isin(["Critical", "High"])]
        summary["at_risk_value"] = at_risk["deal_amount"].sum()

        # Expected revenue = sum of (deal_amount * win_probability)
        summary["expected_revenue"] = (
            scored_deals["deal_amount"] * (1 - scored_deals["loss_probability"])
        ).sum()

        return summary
