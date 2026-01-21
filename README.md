# PROJECT SENTINEL: Aadhaar Biometric Forensic Intelligence System

**UIDAI Data Hackathon 2026 — 4-Pillar Forensic Analysis Framework**

A comprehensive, research-backed system for detecting policy failures, operational bottlenecks, system instability, and forecasting governance interventions in Aadhaar biometric update data.

---

## 🎯 System Overview

Project Sentinel consists of **4 integrated forensic engines** working sequentially on Aadhaar biometric and enrollment data:

| Pillar | Module | Purpose | Key Output |
|--------|--------|---------|------------|
| **P1** | Policy Audit | Detect districts that failed to respond to Oct 2025 policy waiver | `P1_Red_List_Strict.csv` |
| **P2** | BPR Cohort Analysis | Identify "silent backlogs" and "operational surges" | `P2_Backlog_Report_STRICT.csv`, `P2_Surge_Report_STRICT.csv` |
| **P3** | Instability Engine | Detect system instability anomalies and spatial clusters | `P3_Stress_Report.csv`, `P3_ANOMALIES_IIS.csv` |
| **P4** | Reactive Governance | Forecast demand and optimize resource allocation (mobile vans) | `P4_Triage_Report.csv` |

---

## 📦 Installation

### Prerequisites

```bash
pip install -r requirements.txt
```

**Dependencies:**
- pandas, numpy, matplotlib, seaborn
- statsmodels (ITS regression with HAC errors)
- scipy, scikit-learn (Isolation Forest, robust statistics)
- ruptures (change-point detection)
- prophet, lightgbm (forecasting ensemble)
- pulp (linear optimization)
- Optional: torch (LSTM anomaly detection), geopandas (spatial analysis)

### Folder Structure

```
Project-Sentinel/
├── code/
│   ├── policy_audit.py           # P1: Policy Elasticity Audit
│   ├── bpr_cohort.py             # P2: Biometric Pressure Ratio Analysis
│   ├── instability_anomaly.py    # P3: Identity System Instability Detection
│   ├── p3_table.py               # P3 Helper: Top Districts Visualization
│   └── reactive_forecast.py      # P4: Reactive Governance & Forecasting
├── data/
│   ├── api_data_aadhar_biometric/        # Biometric update time series (CSV shards)
│   ├── api_data_aadhar_demographic/      # Demographic updates (optional)
│   └── api_data_aadhar_enrolment/        # New enrollments cohort (ages 0-5, 5-17, 18+)
├── outputs/                      # All generated reports, CSVs, plots, JSON summaries
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start (Windows)

### Run All 4 Pillars (Sequential)

```bash
# Navigate to project directory
cd C:\Users\shant\Documents\ZTFT\Project-Sentinel

# P1: Policy Audit
python code\policy_audit.py

# P2: BPR Cohort Analysis
python code\bpr_cohort.py

# P3: Instability & Anomalies
python code\instability_anomaly.py
python code\p3_table.py

# P4: Forecasting & Resource Optimization
python code\reactive_forecast.py
```

### Individual Modules

**P1 Policy Audit:**
```bash
python code\policy_audit.py --base-dir . --data-subdir data/api_data_aadhar_biometric
```

**P2 BPR Cohort (with custom lag):**
```bash
python code\bpr_cohort.py --lag-months 60 --z-threshold 1.5
```

**P3 Instability:**
```bash
python code\instability_anomaly.py
```

**P4 Reactive Governance:**
```bash
python code\reactive_forecast.py
```

---

## 📊 Output Files

### P1: Policy Audit (`policy_audit.py`)

| File | Description |
|------|-------------|
| `P1_Full_Audit.csv` | Complete audit (state, district, baseline, waiver period, elasticity score, classification) |
| `P1_Red_List_Strict.csv` | **Policy failures only** (AND-logic: dual evidence required) |
| `P1_Final_Scatter.png` | Baseline vs. waiver phase visualization (color-coded by status) |
| `P1_State_Failure.png` | Failure rate by state (horizontal bar chart) |
| `P1_PDF_Numbers.json` | Key metrics for PDF export (strict failure count, estimated loss) |

**Classification Logic:**
- ✅ **POLICY FAILURE**: Data sufficient AND econometric evidence (p_fdr < 0.05) AND elasticity < 0 AND baseline consistent
- ✅ **High Responsiveness**: Growth ≥ 5%
- ⚠️ **Underpowered / Data Gap**: Insufficient baseline days
- ℹ️ **No Significant Change**: Neutral response

### P2: Biometric Pressure Ratio (BPR) (`bpr_cohort.py`)

| File | Description |
|------|-------------|
| `P2_BPR_Master_TimeSeries.csv` | Aggregated monthly (state, district, month, actual_updates, cohort_births, BPR, BPR_Smooth) |
| `P2_Backlog_Report_STRICT.csv` | Districts with BPR < 0.8 (silent backlogs; unmet demand) |
| `P2_Surge_Report_STRICT.csv` | Districts with BPR > surge threshold (operational overwhelm) |
| `P2_BPR_Heatmap.png` | Log-scale heatmap (last 6 months, top surge/backlog districts) |
| `P2_bpr_calibration.json` | BPR percentile thresholds (p66, p90, p95) |
| `P2_summary_for_pdf.json` | Summary metrics (mode, surge count, backlog count) |

**Key Concept:**
- **BPR** = Actual Biometric Updates / Expected Demand (from 60-month lagged cohort)
- **BPR < 1**: Fewer updates than expected (backlog)
- **BPR > 1.5**: More updates than expected (surge; possible data quality issues)

### P3: Instability & Anomalies (`instability_anomaly.py`)

| File | Description |
|------|-------------|
| `P3_ANOMALIES_IIS.csv` | Point-level anomalies (Identity Instability Score, consensus votes, flags) |
| `P3_Stress_Report.csv` | District-level aggregated (stress_score = 0.4×IIS + 0.3×Anomaly + 0.3×Spatial) |
| `P3_Stress_Heatmap_Viz.png` | Sorted heatmap of stress scores (high = red, low = yellow) |
| `P3_districts_id_map.csv` | District ID mapping for SaTScan integration |
| `P3_satscan_case.csv`, `P3_satscan_pop.csv` | Input files for external SaTScan spatial cluster analysis |
| `P3_summary_for_pdf.json` | Quantified instability metrics |
| `UIDAI_MASTER_P3.csv` | Full master data with all P1, P2, P3 features |

**Anomaly Ensemble:**
1. Z-score (> 2.5 SD)
2. Isolation Forest (multivariate outliers)
3. Burst detection (>100% change)
4. Ruptures change-point (Pelt algorithm)
5. LSTM autoencoder (if PyTorch available)
- **Consensus**: ≥1 vote flags anomaly (reduces false positives)

### P4: Reactive Governance & Forecasting (`reactive_forecast.py`)

| File | Description |
|------|-------------|
| `P4_Triage_Report.csv` | Resource allocation (district, excess demand, vans allocated, cost, ROI) |
| `P4_Forecast_Viz.png` | Bar chart (excess demand vs. recovered via vans) |

**Optimization Logic:**
- **Forecast**: Ensemble (Prophet + LightGBM) predicts Q1 2026 demand
- **Excess**: Forecast - (Baseline × 3 months)
- **Allocate**: Linear programming (PuLP) minimizes cost s.t. Coverage ≥ Excess Demand
- **Output**: Actionable "surge list" for District Magistrates with cost/ROI

---

## 🔬 Methodology Highlights

### P1: Interrupted Time Series (ITS) with Robust Inference

- **Design**: Full ITS (time, level shift, time-after-intervention)
- **Errors**: HAC (Newey-West) to handle autocorrelation
- **Multiple Testing**: BH-FDR correction (α = 0.05)
- **Conservative**: Requires dual evidence (econometric + effect-size)

### P2: Cohort Lag & Zero-Inflation Handling

- **Cohort Lag**: 60-month lagged enrollment creates expected demand
- **Calendar Expansion**: Fills zeros for complete coverage (no missing data bias)
- **Smoothing**: 3-month rolling average (de-noise spike outliers)
- **Mode Detection**: Auto-switches from daily → monthly if < 12 months of data

### P3: Multi-Method Anomaly Ensemble

- **IIS (Identity Instability Score)**: Entropy of demographic/biometric changes (volatility proxy)
- **Isolation Forest**: Robust multivariate outlier detection (lag features)
- **Burst Detection**: % change > 100% (sudden policy effects)
- **Ruptures**: Change-point detection (Pelt penalty = 10)
- **Spatial**: SaTScan integration (Kulldorff p < 0.05, Poisson)

### P4: Ensemble Forecasting + Linear Optimization

- **Prophet**: Trend + external regressor (Stress Score)
- **LightGBM**: Lag-based autoregression (recent patterns)
- **Ensemble Weight**: 60% Prophet, 40% LGBM
- **Optimization**: Integer programming (PuLP) → min(Cost) s.t. Capacity ≥ Demand

---

## 📋 CLI Options

### P1: Policy Audit
```
--base-dir           Project root (default: current dir)
--data-subdir        Data folder (default: data/api_data_aadhar_biometric)
--output-subdir      Output folder (default: outputs)
--updates-col        Force column name for biometric updates
```

### P2: BPR Cohort
```
--lag-months         Cohort lag in months (default: 60, use 0 for snapshot)
--min-cohort-vol     Min monthly cohort volume (default: 20)
--smoothing-window   Rolling window (default: 3)
--z-threshold        Robust z score (default: 1.5)
--trend-window       Months for trend (default: 6)
```

### P3: Instability
(No CLI args; reads from P2 output)

### P4: Reactive Governance
(No CLI args; reads from P3 output)

---

## ✅ Data Requirements

- **Biometric Updates**: CSV shards with columns: `date`, `state`, `district`, `<age_5_17_updates>` (auto-detected)
- **Enrollments**: CSV shards with columns: `date`, `state`, `district`, `<cohort_births>` (auto-detected)
- **Date Format**: Flexible (pandas handles dayfirst, timestamps)
- **Granularity**: Daily or monthly (auto-detected)

---

## 🎓 Research References

- **ITS**: Bernal et al. (2017), "An introduction to interrupted time series analysis"
- **Multiple Testing**: Benjamini & Hochberg (1995), "Controlling the false discovery rate"
- **Anomaly Ensemble**: Goldstein & Uchida (2016), "A comparative evaluation of unsupervised anomaly detection algorithms"
- **SaTScan**: Kulldorff (2018), "Information Management and Bioinformatics"
- **Forecasting**: Taylor & Letham (2018), "Prophet: Forecasting at scale"

---

## 📄 License

**Internal use for UIDAI Data Hackathon 2026.**

---

## 👥 Contributors

**Data Forensics Team** — Hackathon 2026
