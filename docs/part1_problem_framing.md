# Part 1 — Problem Framing

## 1. What is the Real Business Problem?

The CRO's complaint — "win rate has dropped but pipeline volume looks healthy" — is actually describing **a pipeline quality problem, not a pipeline quantity problem**.

The surface-level problem is a declining win rate. But the real business problem is deeper:

**The sales organization lacks visibility into *why* deals are being lost, which means they cannot take targeted corrective action.**

Healthy pipeline volume with declining win rates typically signals one or more of:
- **Qualification erosion**: Deals are entering the pipeline that shouldn't be there (poor ICP fit, low buyer intent, premature advancement through stages)
- **Process breakdown**: The sales process that worked before is no longer matching how buyers are buying (longer evaluation cycles, more stakeholders, competitive pressure)
- **Segmentation shift**: The mix of deals has changed (different industries, larger deals, new regions) but the team hasn't adapted
- **Rep performance divergence**: New or struggling reps are pulling down the average while top performers mask the problem

The CRO doesn't need "more data" — they need a **decision intelligence system** that translates data into specific, actionable guidance: which deals to save, which reps to coach, and where to focus limited management attention.

## 2. Key Questions an AI System Should Answer for the CRO

Organized by decision urgency:

### Immediate (This Week)
1. **Which active deals are most likely to be lost?** — Prioritize management intervention
2. **What specific risk factors are driving each at-risk deal?** — Enable targeted action (not generic "check in with the customer")
3. **How much pipeline value is at risk?** — Quantify the problem in revenue terms

### Tactical (This Quarter)
4. **Which sales reps are underperforming, and on what dimensions?** — Guide coaching conversations
5. **Which segments (industry, region, product) are seeing the biggest win rate drops?** — Focus process improvement
6. **Are deals stalling at a particular pipeline stage?** — Identify process bottlenecks

### Strategic (Next Quarter+)
7. **What deal characteristics predict wins vs losses?** — Improve qualification criteria
8. **Is our pipeline composition shifting in ways that hurt win rates?** — Adjust go-to-market strategy
9. **What is the expected revenue given current pipeline risk?** — Provide realistic forecasts vs. optimistic pipeline math

## 3. Metrics That Matter Most for Diagnosing Win Rate Issues

### Standard Metrics (Necessary but Insufficient)
| Metric | Why It Matters |
|--------|---------------|
| **Win Rate** (overall + segmented) | The headline metric — but must be decomposed by dimension to be actionable |
| **Average Sales Cycle** (won vs. lost) | Cycle time divergence is a leading indicator: if lost deals are taking much longer, the team is holding dead deals too long |
| **Average Deal Size** (won vs. lost) | If won deals are systematically smaller, the team may be over-reaching on deal size |
| **Stage Conversion Rates** | Where in the pipeline are deals falling out? This shows process vs. qualification problems |

### Custom Metrics (Where Differentiated Insight Lives)

#### Deal Velocity Index (DVI)
```
DVI = (Win Rate × Average Won Deal Size) / Average Sales Cycle Days
```
DVI measures **revenue efficiency per day of sales effort**. It combines three dimensions that are typically analyzed in isolation. A segment with a high win rate but tiny deals and long cycles may actually be less valuable than a segment with a moderate win rate but fast, large deals.

**Action it drives**: Resource allocation — put more reps/effort into high-DVI segments. For low-DVI segments, diagnose the bottleneck (is it win rate, deal size, or cycle time?) and address specifically.

#### Pipeline Resilience Score (PRS)
```
PRS = (Win Rate / Median Cycle Days) × log(1 + Deal Count) × (1 + CV Penalty)
where CV Penalty = max(0, min(1, 1 - StdDev(Deal Amount) / Mean(Deal Amount)))
```
PRS measures **how consistently and reliably a segment converts revenue**. Unlike raw win rate, PRS penalizes segments with high variance in deal sizes (unpredictable revenue), long cycles, and too few deals to be statistically meaningful.

**Action it drives**: Forecast confidence weighting. High-PRS segments deserve higher forecast confidence; low-PRS segments need larger risk buffers. Also identifies where process standardization would have the biggest impact.

## 4. Assumptions About the Data and Business

### Data Assumptions
1. **The dataset represents the complete deal history** — no selection bias from CRM hygiene issues (e.g., reps deleting lost deals, or only logging deals past a certain stage)
2. **Outcome is correctly labeled** — "Lost" means genuinely lost to a competitor or no-decision, not just "deal went dark and was cleaned up"
3. **Deal stages are used consistently** — all reps follow the same stage definitions (in practice, CRM stage discipline varies enormously)
4. **All deals in the dataset have reached a terminal state** (won or lost) — there are no open/in-progress deals mixed in. This matters because our training data assumes known outcomes.
5. **The `sales_cycle_days` field accurately reflects active selling time**, not just elapsed calendar time from creation to close

### Business Assumptions
6. **The company's ICP (Ideal Customer Profile) hasn't fundamentally changed** during the data period — we're analyzing a relatively stable business, not a pivot
7. **Sales reps are assigned deals, not self-selecting** — or if they self-select, we should account for survivorship bias (good reps pick better deals)
8. **External factors (pricing changes, competitive moves, market conditions) are not captured in the data** — our analysis attributes outcomes to internal factors, but external factors matter too
9. **The CRO's perception of "the last two quarters" maps to actual data trends** — sometimes executive perception is anchored on a few high-profile losses, not statistical reality
10. **Deal risk scoring is useful because some at-risk deals are saveable** — if all lost deals were unsaveable (e.g., lost on price alone), risk scoring adds no value. We assume intervention can change outcomes in at least some cases.

### Modeling Assumptions
11. **Historical patterns are predictive of future outcomes** — the stationarity assumption. If the business is changing rapidly, historical models degrade
12. **The features available (industry, region, product, lead source, rep, deal size, cycle time, stage) capture the meaningful variation** — in reality, factors like buyer seniority, competitive presence, champion strength, and multi-threading are often more predictive but aren't in this dataset
13. **A logistic regression model is appropriate** — we prioritize interpretability and calibration over raw discriminative power. For this use case, understanding *why* a deal is at risk matters more than maximizing AUC.
