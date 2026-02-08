# Part 4 — Mini System Design: Sales Insight & Alert System

## Overview

This document describes a lightweight, productizable **Sales Insight & Alert System** — the kind of system SkyGeni would build to deliver continuous deal intelligence to sales leaders.

The system monitors the sales pipeline in real-time, scores deals for risk, detects anomalies, and delivers targeted alerts to the right people at the right time.

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                                 │
│  ┌───────────┐  ┌──────────┐  ┌───────────┐  ┌──────────────────┐ │
│  │ CRM (SFDC/│  │ Calendar │  │ Email/Call│  │ Marketing       │ │
│  │ HubSpot)  │  │ Data     │  │ Logs      │  │ Automation      │ │
│  └─────┬─────┘  └────┬─────┘  └─────┬─────┘  └───────┬──────────┘ │
└────────┼──────────────┼──────────────┼────────────────┼────────────┘
         │              │              │                │
         ▼              ▼              ▼                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    INGESTION LAYER                                   │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │  CDC Stream (Debezium) / Scheduled Sync (Fivetran/Airbyte)    │ │
│  │  - Incremental extraction every 15 minutes                     │ │
│  │  - Schema validation at ingestion                              │ │
│  │  - Dead-letter queue for malformed records                     │ │
│  └────────────────────────────────────────────────────────────────┘ │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    PROCESSING LAYER                                  │
│                                                                      │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐    │
│  │  Feature      │   │  Model       │   │  Anomaly             │    │
│  │  Engineering  │──▶│  Inference   │──▶│  Detection           │    │
│  │  Pipeline     │   │  (Risk Score)│   │  (Pipeline Changes)  │    │
│  └──────────────┘   └──────────────┘   └──────────────────────┘    │
│          │                  │                     │                   │
│          ▼                  ▼                     ▼                   │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │              Alert & Insight Generation Engine                  │ │
│  │  - Rule-based alerts (thresholds, SLA violations)              │ │
│  │  - ML-driven alerts (risk score changes, anomalies)            │ │
│  │  - Insight narratives (natural language explanations)          │ │
│  └────────────────────────────────────────────────────────────────┘ │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    STORAGE LAYER                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐     │
│  │ PostgreSQL    │  │ Redis        │  │ S3 / Blob Storage    │     │
│  │ (Scored Deals,│  │ (Cache,      │  │ (Historical Data,    │     │
│  │  Alerts,      │  │  Real-time   │  │  Model Artifacts,    │     │
│  │  Audit Log)   │  │  Scores)     │  │  Reports)            │     │
│  └──────────────┘  └──────────────┘  └──────────────────────┘     │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    DELIVERY LAYER                                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐     │
│  │ Dashboard     │  │ Slack/Teams  │  │ Email Digest         │     │
│  │ (Web App)     │  │ Alerts       │  │ (Daily/Weekly)       │     │
│  └──────────────┘  └──────────────┘  └──────────────────────┘     │
│  ┌──────────────┐  ┌──────────────┐                                │
│  │ CRM Sidebar   │  │ API          │                                │
│  │ Widget        │  │ (REST/gRPC)  │                                │
│  └──────────────┘  └──────────────┘                                │
└─────────────────────────────────────────────────────────────────────┘
```

## Data Flow

### 1. Ingestion (Every 15 minutes)
```
CRM (Salesforce/HubSpot)
  │
  ├─▶ New deals created → Add to scoring queue
  ├─▶ Deal updates (stage change, amount change) → Re-score immediately
  ├─▶ Deals closed (won/lost) → Update training data, trigger model evaluation
  └─▶ Activity data (calls, emails, meetings) → Update engagement features
```

### 2. Feature Computation (On each scoring event)
```
Raw Deal Data
  │
  ├─▶ Static features: deal amount, industry, region, product, lead source
  ├─▶ Temporal features: cycle time, days since last activity, stage duration
  ├─▶ Rep features: historical win rate, workload, deal portfolio mix
  ├─▶ Segment features: segment-level win rates, conversion benchmarks
  └─▶ Relative features: deal vs segment peers (cycle time ratio, size ratio)
```

### 3. Scoring & Alert Generation
```
Feature Vector
  │
  ├─▶ Risk Model → Loss probability (0-1) → Risk tier (Critical/High/Medium/Low)
  ├─▶ Risk Factor Explainer → Top 3-5 contributing factors with plain-English text
  ├─▶ Anomaly Detector → Unusual changes in pipeline behavior
  └─▶ Action Recommender → Specific next steps for the rep/manager
```

### 4. Delivery (Role-Based)
```
Scored + Explained Deals
  │
  ├─▶ CRO:     Weekly pipeline risk summary, portfolio-level risk distribution
  ├─▶ Manager:  Daily alert for Critical/High risk deals in their team
  ├─▶ Rep:      Real-time CRM sidebar showing risk score + actions for each deal
  └─▶ RevOps:   API access + data exports for custom reporting
```

## Example Alerts & Insights

### Alert Type 1: Deal Risk Escalation
```
🔴 CRITICAL RISK: Deal D04521 — Acme Corp Enterprise ($89,000)

Risk Score: 82% probability of loss (was 55% last week)

What changed:
  - Sales cycle now at 94 days (segment median: 52 days)
  - No buyer activity in last 18 days
  - Deal stage hasn't progressed since 3 weeks ago

Risk factors:
  - Extended sales cycle — deals this long close at 28% win rate
  - Industry (Ecommerce) + Region (Europe) combination has 38% win rate
  - Assigned rep (rep_22) has below-average win rate (40.1%)

Recommended actions:
  1. Schedule executive-level check-in to re-qualify buyer intent
  2. Consider involving solution engineering for technical objection handling
  3. If no progress in 7 days, recommend moving to "at risk" in forecast

Sent to: rep_22, @manager_jones (Sales Manager)
```

### Alert Type 2: Pipeline Anomaly
```
⚠️ PIPELINE ANOMALY: North America Enterprise pipeline dropped 34% week-over-week

Details:
  - Last week: $2.1M in active pipeline (23 deals)
  - This week: $1.4M in active pipeline (18 deals)
  - 5 deals moved to Closed-Lost in the past 7 days

Pattern analysis:
  - 4 of 5 lost deals were in Proposal stage (unusual — typically 1-2 per week)
  - Common factor: all 4 were Outbound-sourced Enterprise deals
  - This is a 2.3 standard deviation event (significant)

Possible causes:
  - Competitive displacement in Enterprise segment
  - Outbound lead quality degradation
  - Pricing issue surfacing at Proposal stage

Sent to: @vp_sales_na, @revops_team
```

### Alert Type 3: Weekly CRO Digest
```
📊 WEEKLY PIPELINE INTELLIGENCE — Week of Jan 15, 2024

Pipeline Health Score: 6.2/10 (down from 6.8 last week)

Key numbers:
  - Total pipeline: $14.2M (312 active deals)
  - Expected revenue (risk-weighted): $6.1M
  - At-risk value: $4.8M (34% of pipeline)
  - Risk distribution: 28 Critical | 45 High | 89 Medium | 150 Low

Top 3 items needing attention:
  1. 🔴 Rep_22 has 8 deals in Critical/High risk — coaching intervention needed
  2. ⚠️ APAC HealthTech win rate dropped to 31% (from 45% last month)
  3. 📈 Referral-sourced deals outperforming: 52% win rate vs 43% overall

Win rate trend: 44.2% (trailing 30 days) vs 46.8% (trailing 90 days)
  ↘ Decline driven by: Outbound Enterprise deals in North America (-8pp)
  ↗ Improving areas: India Core product via Referral channel (+6pp)
```

## System Cadence

| Process | Frequency | Trigger |
|---------|-----------|---------|
| CRM data sync | Every 15 minutes | Scheduled |
| Deal risk scoring | On deal update + daily batch | Event-driven + scheduled |
| Anomaly detection | Hourly | Scheduled |
| Rep performance update | Daily (6 AM) | Scheduled |
| Model retraining | Weekly (Sunday) | Scheduled |
| CRO digest | Weekly (Monday 8 AM) | Scheduled |
| Manager alerts | Daily (8 AM) + real-time for Critical | Scheduled + event |
| Rep notifications | Real-time (CRM sidebar) | On deal view |
| Full model evaluation | Monthly | Scheduled |

## Technology Choices

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Orchestration | Airflow / Dagster | Industry standard, good observability |
| Feature Store | Feast / custom PostgreSQL | Reusable features across models |
| Model Serving | FastAPI + Redis cache | Low latency, simple deployment |
| Storage | PostgreSQL + S3 | Relational for scores, object store for artifacts |
| Alerting | Slack API + SendGrid | Where sales teams already work |
| Dashboard | Streamlit / Retool | Rapid iteration, low maintenance |
| Monitoring | Prometheus + Grafana | Model drift + system health |

## Failure Cases & Limitations

### Data Quality Failures
| Failure Mode | Impact | Mitigation |
|-------------|--------|------------|
| CRM sync fails | Stale scores | Circuit breaker + "last updated" timestamp on all scores. Alert ops team if sync gap > 1 hour |
| CRM data entry inconsistencies (wrong stages, missing fields) | Feature corruption | Input validation layer. Fallback to segment averages for missing values. Data quality dashboard for RevOps |
| Historical data deleted/modified in CRM | Training data drift | Immutable append-only copy of all CRM snapshots. Never train on live CRM data directly |

### Model Failures
| Failure Mode | Impact | Mitigation |
|-------------|--------|------------|
| Model drift (changing market conditions) | Degrading accuracy | Weekly retraining + monthly evaluation against holdout. Alert if AUC drops below 0.55 |
| Cold-start problem (new rep/industry/product) | No historical features | Fall back to segment-level averages. Flag deals with cold-start features as "low confidence" |
| Calibration drift (probabilities no longer match reality) | Risk tiers become meaningless | Monthly calibration check. Re-threshold risk tiers if calibration degrades |
| Extreme deal (far outside training distribution) | Unreliable predictions | Flag deals with features >3 standard deviations from training mean as "out of distribution" |

### Business/Operational Failures
| Failure Mode | Impact | Mitigation |
|-------------|--------|------------|
| Alert fatigue (too many alerts) | Users ignore the system | Rate limiting: max 3 Critical alerts per rep per day. Severity thresholds tuned with user feedback |
| Gaming (reps manipulate CRM data to improve scores) | Scores become unreliable | Monitor for suspicious patterns (stage reversals, last-minute field changes). Use activity data as a second signal |
| Survivorship bias (only good deals make it into CRM) | Biased training data | Include disqualified and abandoned deals in training. Track "dark pipeline" that never enters CRM |
| Misaligned incentives (reps penalized for risk flags) | Resistance to adoption | Frame as coaching tool, not performance evaluation. Show success stories where early intervention saved deals |

### Fundamental Limitations
1. **The model can only use features available in the CRM**. The most predictive factors in B2B sales — champion strength, competitive dynamics, budget authority, internal politics — are rarely captured in structured CRM data. The model's ceiling is limited by the input data.

2. **Correlation ≠ causation**. The model identifies patterns associated with losses, but some of these may be symptoms rather than causes. A long sales cycle might cause losses (buyer fatigue), or it might be an effect of a difficult deal that was always unlikely to close.

3. **The system assumes historical patterns persist**. A major event (new competitor, pricing change, product launch) can invalidate the model overnight. The system needs human oversight and should never be the sole decision-making authority.

4. **Sample size limitations for niche segments**. A rare combination (e.g., EdTech + APAC + Enterprise + Partner) may have too few historical deals for reliable scoring. The system should communicate confidence levels, not just scores.
