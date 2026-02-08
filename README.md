# SkyGeni Sales Intelligence Challenge — Deal Risk Scoring

A production-grade deal risk scoring system that helps B2B SaaS sales leaders identify at-risk pipeline deals and take targeted action to improve win rates.

**Chosen Option**: Option A — Deal Risk Scoring (Score open deals by probability of loss)

---

## Table of Contents

- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Approach & Key Decisions](#approach--key-decisions)
- [Part 1: Problem Framing](#part-1-problem-framing)
- [Part 2: Data Exploration & Insights](#part-2-data-exploration--insights)
- [Part 3: Deal Risk Scoring Engine](#part-3-deal-risk-scoring-engine)
- [Part 4: System Design](#part-4-system-design)
- [Part 5: Reflection](#part-5-reflection)

---

## Quick Start

### Prerequisites
- Python 3.9+
- pip

### Installation & Running

```bash
# Clone the repository
git clone https://github.com/Ajinkya2101/SkyGeni-Sales-Intelligence-Submission.git
cd SkyGeni-Sales-Intelligence-Challenge

# Install dependencies
pip install -r requirements.txt

# Run the full analysis pipeline (EDA + Risk Scoring)
python main.py

# Run only EDA
python main.py --eda-only

# Run only Deal Risk Scoring
python main.py --score-only

# Run tests
python -m pytest tests/ -v
```

### Outputs

After running, you'll find:
- `outputs/figures/` — All EDA and model evaluation visualizations (PNG)
- `outputs/reports/scored_deals.csv` — All 5,000 deals scored with loss probability
- `outputs/reports/top_risk_deals.csv` — Top 50 highest-risk deals with explanations
- `outputs/reports/feature_importance.csv` — Model feature importance rankings
- `outputs/reports/risk_summary.json` — Executive-level pipeline risk summary

---

## Project Structure

```
SkyGeni-Sales-Intelligence-Challenge/
├── main.py                          # Entry point — orchestrates full pipeline
├── requirements.txt                 # Python dependencies
├── data/
│   └── skygeni_sales_data.csv       # Provided dataset (5,000 deals)
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Data loading, validation, preprocessing
│   ├── eda.py                       # Exploratory data analysis & visualizations
│   ├── feature_engineering.py       # Feature engineering for risk model
│   ├── metrics.py                   # Standard + custom metrics (DVI, PRS)
│   └── deal_risk_scorer.py          # Core deal risk scoring engine
├── tests/
│   └── test_risk_scorer.py          # 27 unit + integration tests
├── docs/
│   ├── part1_problem_framing.md     # Part 1: Business problem framing
│   ├── part4_system_design.md       # Part 4: System architecture design
│   └── part5_reflection.md          # Part 5: Honest reflection
└── outputs/                         # Generated outputs (figures, reports)
```

---

## Approach & Key Decisions

### Why Deal Risk Scoring?

I chose Option A (Deal Risk Scoring) because it directly addresses the CRO's core need: **actionable intelligence on the current pipeline**. Unlike retrospective analysis (win rate drivers) or forward projections (revenue forecasts), risk scoring is immediately actionable — it tells sales leaders *which deals to focus on right now*.

### Design Philosophy

1. **Interpretability over accuracy**: Sales leaders need to understand *why* a deal is flagged, not just that it is. I chose Logistic Regression intentionally because:
   - Coefficients are directly interpretable as log-odds
   - Probabilities are naturally calibrated (a 70% score ≈ 70% actual loss rate)
   - No black-box complexity to explain to non-technical stakeholders

2. **Business usefulness over statistical sophistication**: Every output is designed to answer a question a sales leader would actually ask. Risk scores alone aren't useful — they need risk *factors* (what's driving the score) and *recommended actions* (what to do about it).

3. **Leave-one-out encoding**: All aggregate features (rep win rate, segment win rate) use leave-one-out encoding to prevent data leakage where each deal's features exclude its own outcome.

4. **Two-layer scoring**: The model combines ML predictions with business rule overlays. The ML model handles statistical patterns; the business rules catch domain-specific risks (extended cycles, junior rep + large deal mismatch, quarter-end rush deals).

### What I Didn't Do (and Why)

- **No XGBoost/Random Forest**: These would likely score 2-5% higher AUC but sacrifice interpretability. For a CRO-facing tool, I can't explain "tree split on `cycle_vs_segment_median >= 1.47`". Logistic regression coefficients translate directly to "this feature increases/decreases risk by X%".
- **No neural networks**: Massively overkill for 5,000 deals with 16 features. Would overfit and add deployment complexity for no benefit.
- **No hyperparameter tuning**: With limited feature signal in this dataset, the marginal gain from tuning regularization strength is negligible. I used a reasonable default (C=1.0).

---

## Part 1: Problem Framing

*Full writeup: [docs/part1_problem_framing.md](docs/part1_problem_framing.md)*

### Summary

The CRO's complaint ("win rate dropped but pipeline volume is healthy") describes a **pipeline quality problem, not a pipeline quantity problem**. The real business problem is that the sales organization lacks visibility into *why* deals are being lost, which prevents targeted corrective action.

**Key questions an AI system should answer:**
1. Which active deals are most likely to be lost? (immediate triage)
2. What specific risk factors drive each at-risk deal? (targeted intervention)
3. Which reps/segments are underperforming, and on what dimensions? (coaching + strategy)

**Metrics that matter most:**
- Win rate (segmented, not just overall)
- Sales cycle divergence (won vs. lost)
- Stage conversion rates
- **Custom: Deal Velocity Index** — revenue per day of sales effort
- **Custom: Pipeline Resilience Score** — consistency of revenue conversion

---

## Part 2: Data Exploration & Insights

### Dataset Summary
- **5,000 deals** spanning Jan 2023 – Mar 2024
- **45.3% overall win rate** (2,263 Won / 2,737 Lost)
- 25 sales reps, 5 industries, 4 regions, 3 product types, 4 lead sources
- Deal amounts: $2K – $100K (mean $26K)
- Sales cycles: 7 – 120 days (mean 64 days)

### Business Insight 1: Sales Rep Performance Gap is the Largest Lever

The gap between the top rep (51.0% win rate) and bottom rep (40.1%) is **10.9 percentage points** — larger than any industry, region, or product effect. Even moving the bottom 5 reps by 5pp would yield meaningful revenue uplift.

**Action**: Study what top reps do differently (qualification discipline, cycle speed, segment focus) and build coaching playbooks from those patterns.

### Business Insight 2: Win Rate Decline is Periodic, Not Systemic

Quarterly win rates fluctuate between ~43% and ~48% — dipping in Q3 2023 and Q2 2024 but recovering in other quarters. This is not a steady decline, which rules out systemic causes (product/pricing).

**Action**: Investigate operational factors during low-win-rate quarters (new rep onboarding, pipeline composition shifts, seasonal buyer behavior).

### Business Insight 3: Short Sales Cycles Correlate with Higher Win Rates

Deals closing in 0-30 days win at 49.1% vs. 43-44% for deals exceeding 60 days. This is the clearest predictive signal in the dataset and is observable in-flight.

**Action**: Implement automatic alerts at 60-day and 90-day marks. Require manager review for deals exceeding 90 days.

### Custom Metric 1: Deal Velocity Index (DVI)

```
DVI = (Win Rate × Average Won Deal Size) / Average Sales Cycle Days
```

DVI measures **revenue efficiency per day of sales effort**, combining three metrics typically analyzed in isolation. Ecommerce and FinTech lead on DVI, suggesting the highest ROI for pipeline investment.

### Custom Metric 2: Pipeline Resilience Score (PRS)

```
PRS = (Win Rate / Median Cycle) × log(1 + Deal Count) × (1 + CV Penalty)
```

PRS measures **reliable, consistent revenue conversion**. Unlike raw win rate, PRS penalizes segments with high variance in deal sizes, long cycles, and few deals. India and APAC regions lead on PRS, indicating the most dependable revenue engines.

---

## Part 3: Deal Risk Scoring Engine

### Problem Definition

Given a deal's attributes (amount, industry, region, product, lead source, rep, pipeline stage, cycle time), predict the **probability of loss** and generate:
1. A calibrated loss probability (0-1)
2. A risk tier (Critical / High / Medium / Low)
3. Human-readable risk factors explaining the score
4. Specific recommended actions for the sales team

### Model Architecture

**Two-layer approach:**

| Layer | Method | Purpose |
|-------|--------|---------|
| Statistical Model | Logistic Regression (L2 regularized) | Calibrated probability estimation from 16 engineered features |
| Business Rules | Rule-based overlay | Domain-specific risk flags (extended cycles, rep-deal mismatch, quarter-end deals) |

### Features (16 total)

| Category | Features | Rationale |
|----------|----------|-----------|
| Deal Attributes | `deal_amount_log`, `sales_cycle_days`, `deal_stage_ordinal`, `amount_per_cycle_day` | Core deal characteristics |
| Threshold Flags | `is_large_deal`, `is_long_cycle`, `is_quarter_end_deal` | Binary risk indicators |
| Rep Features | `rep_historical_win_rate`, `rep_avg_deal_size`, `rep_deal_count` | Rep capability signals (leave-one-out encoded) |
| Segment Features | `industry_win_rate`, `region_win_rate`, `product_win_rate`, `lead_source_win_rate` | Segment-level baselines (leave-one-out encoded) |
| Relative Features | `cycle_vs_segment_median`, `amount_vs_segment_median` | Deal vs. peer comparison |

### Model Performance

Evaluated using 5-fold stratified cross-validation (out-of-fold predictions for honest evaluation):

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **AUC-ROC** | 0.588 | Moderate discriminative ability — expected given limited feature signal |
| **Brier Score** | 0.242 | Reasonable probability calibration |
| **Log Loss** | 0.676 | Better than baseline (0.693 for random) |

### Pipeline Risk Summary

| Risk Tier | Deals | Pipeline Value | Avg Loss Probability |
|-----------|-------|---------------|---------------------|
| Critical | 14 | $164K | 75.8% |
| High | 1,498 | $36.1M | 64.9% |
| Medium | 2,740 | $73.0M | 53.0% |
| Low | 748 | $22.2M | 40.4% |

- **Total Pipeline**: $131.4M
- **Risk-Weighted Expected Revenue**: $60.5M
- **At-Risk Value (Critical + High)**: $36.3M (27.6% of pipeline)

### Top Risk Drivers (by model coefficients)

| Feature | Direction | Interpretation |
|---------|-----------|----------------|
| `cycle_vs_segment_median` | + Risk | Deals taking longer than segment peers are significantly riskier |
| `sales_cycle_days` | Important | Absolute cycle time is a strong risk signal |
| `deal_stage_ordinal` | - Protective | More advanced pipeline stages reduce risk |
| `rep_historical_win_rate` | Contextual | Rep track record strongly influences deal outcomes |

### Example Scored Deal

```
Deal D01858 | CRITICAL RISK | Loss Probability: 76.6%
  Amount: $64,069 | Industry: SaaS | Region: India
  Rep: rep_21 | Stage: Qualified | Cycle: 111 days

  Risk Factors:
    - Extended sales cycle (111 days) — deals this long close at significantly lower rates
    - High-value deal still in early pipeline stage — large deals stalling early rarely recover
    - This deal is taking significantly longer than similar deals in its segment

  Recommended Actions:
    - Schedule executive-level check-in to re-qualify buyer intent
    - Assign senior AE or solution engineer for acceleration
    - Escalate to sales leadership for immediate review
```

---

## Part 4: System Design

*Full writeup: [docs/part4_system_design.md](docs/part4_system_design.md)*

### Architecture Summary

A four-layer system: **Ingestion** (CRM sync every 15 min) → **Processing** (feature engineering + model inference + anomaly detection) → **Storage** (PostgreSQL + Redis + S3) → **Delivery** (dashboard + Slack alerts + email digest + CRM sidebar).

### Key Design Choices
- **Event-driven scoring**: Re-score deals on CRM updates, not just batch
- **Role-based delivery**: CRO gets weekly digest, managers get daily alerts, reps get real-time CRM sidebar
- **Weekly model retraining**: Keeps the model current without excessive compute
- **Alert fatigue mitigation**: Rate limiting, change-based alerting, user feedback loops

---

## Part 5: Reflection

*Full writeup: [docs/part5_reflection.md](docs/part5_reflection.md)*

### Weakest Assumptions
1. **Incomplete feature set**: The model uses only structured CRM metadata. The most predictive B2B sales signals (buyer engagement, competitive intelligence, multi-threading) aren't in the data.
2. **Leave-one-out encoding is approximate**: True production encoding would use only temporally preceding deals.

### What Would Break in Production
- CRM data quality (missing fields, inconsistent stages, survivorship bias)
- Cold-start problem for new reps/segments
- Model calibration drift as win rates shift
- Alert fatigue from too many notifications

### What I'd Build Next (1 Month)
1. **Activity-based risk features** from email/calendar/call data
2. **Survival analysis model** to predict when deals close, not just whether
3. **Production scoring API** with model monitoring and automatic retraining

### Least Confident About
The AUC of 0.588 is moderate — expected given limited features, but it means the model's per-deal accuracy is modest. Its value comes from *consistency* and *scale* (scoring 500 deals simultaneously), not superior judgment on any individual deal. The business rule overlay partially compensates by catching domain-specific risks the model can't learn from structured data alone.

---

## Running Tests

```bash
# Run all 27 tests
python -m pytest tests/ -v

# Test categories:
#   TestDataLoading (6 tests) — data loading, validation, schema checks
#   TestFeatureEngineering (6 tests) — feature generation, null checks, value ranges
#   TestDealRiskScorer (9 tests) — training, scoring, tiers, explanations, edge cases
#   TestCustomMetrics (5 tests) — DVI, PRS, standard metrics
#   TestIntegration (1 test) — end-to-end on real dataset
```
