#!/usr/bin/env python3
"""
P2: Biometric Pressure Ratio (BPR) & Cohort Modeling Engine — FULL FORENSIC RIGOR (PATCHED)
--------------------------------------------------------------------------------
OBJECTIVE: Detect "Silent Backlogs" and "Operational Surges" with zero-inflation correction.
UPDATES:
  - CLAMPED CALENDAR: Jan-Dec 2025 only.
  - SAFE ITERTOOLS: Explicit tuple conversion.
  - LOG-SCALE HEATMAP: Calibrated for print clarity.
--------------------------------------------------------------------------------
"""

import argparse
import glob
import json
import sys
import re
import itertools
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm

plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

# ---------------------------
# Helpers & Configuration
# ---------------------------
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for BPR cohort engine configuration."""
    p = argparse.ArgumentParser(description="P2 BPR Cohort Engine (Full Rigor Patched)")
    p.add_argument("--lag-months", type=int, default=60, help="cohort lag (default 60; use 0 for snapshot)")
    p.add_argument("--min-cohort-vol", type=float, default=20.0, help="min monthly cohort volume")
    p.add_argument("--smoothing-window", type=int, default=3, help="rolling window for smoothing")
    p.add_argument("--z-threshold", type=float, default=1.5, help="robust z threshold")
    p.add_argument("--trend-window", type=int, default=6, help="months for trend calculation")
    p.add_argument("--min-history-months", type=int, default=36, help="min months for longitudinal mode")
    return p.parse_args()

def robust_zscore(arr: np.ndarray) -> np.ndarray:
    """Compute robust z-scores using median absolute deviation (MAD) normalization."""
    arr = np.asarray(arr, dtype=float)
    med = np.nanmedian(arr)
    mad = np.nanmedian(np.abs(arr - med))
    if mad == 0 or np.isnan(mad):
        return np.zeros_like(arr)
    return 0.6745 * (arr - med) / mad

def normalize_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize state and district names (title case, remove invalid entries)."""
    df = df.copy()
    if 'state' in df.columns:
        df['state'] = df['state'].astype(str).str.strip().str.title()
        df = df[~df['state'].str.match(r'^\d+$')].copy()
    if 'district' in df.columns:
        df['district'] = df['district'].astype(str).str.strip().str.title()
        df['district'] = df['district'].str.replace(r'[\*\?]+$', '', regex=True)
        df = df[~df['district'].str.match(r'^\d+$')].copy()
    return df

def detect_column(cols: list[str], patterns: list[str]) -> str | None:
    """Find first column matching any of the provided regex patterns."""
    for pat in patterns:
        regex = re.compile(pat, re.IGNORECASE)
        for c in cols:
            if regex.search(c):
                return c
    return None

# ---------------------------
# Data Loading & Forensic Preparation
# ---------------------------
def smart_load_csvs(folder: Path) -> pd.DataFrame:
    """Load and aggregate CSV shards with flexible column detection."""
    files = sorted(glob.glob(str(folder / "*.csv")))
    dfs = []
    print(f"[*] Scanning {len(files)} shards in {folder.name}...")
    for f in files:
        try:
            tmp = pd.read_csv(f, low_memory=False)
            tmp.columns = [c.strip() for c in tmp.columns]
            
            date_col = None
            for c in tmp.columns:
                if re.search(r'(date|month|timestamp|ts)$', c, re.IGNORECASE):
                    date_col = c; break
            
            if date_col:
                tmp['date_parsed'] = pd.to_datetime(tmp[date_col], errors='coerce', dayfirst=True)
                tmp = tmp.dropna(subset=['date_parsed'])
                tmp['month'] = tmp['date_parsed'].dt.to_period('M').dt.to_timestamp()
                dfs.append(tmp)
        except Exception as e:
            continue
            
    if not dfs: return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)

def expand_calendar_forensic(df: pd.DataFrame) -> pd.DataFrame:
    """Fill zero-inflation gaps in time series by creating complete calendar.
    
    Creates complete state-district-month combinations to prevent bias
    from missing data points. Fills gaps with zeros.
    """
    if df.empty: return df
    
    print("[*] Running Zero-Inflation Correction (Calendar Expansion)...")
    
    # 1. Force Forensic Range (Jan-Dec 2025)
    drill_start = pd.Timestamp("2025-01-01")
    drill_end   = pd.Timestamp("2025-12-01")
    min_date = max(df['month'].min(), drill_start)
    max_date = min(df['month'].max(), drill_end)
    all_months = pd.date_range(start=min_date, end=max_date, freq='MS')
    
    # 2. Get All Unique Districts (Safe Tuple Conversion)
    districts = [tuple(x) for x in df[['state', 'district']].drop_duplicates().values]
    
    # 3. Create Skeleton
    skeleton = pd.DataFrame(
        list(itertools.product(districts, all_months)),
        columns=['state_dist', 'month']
    )
    skeleton[['state', 'district']] = pd.DataFrame(skeleton['state_dist'].tolist(), index=skeleton.index)
    skeleton = skeleton.drop(columns=['state_dist'])
    
    # 4. Merge
    merged = pd.merge(skeleton, df, on=['state', 'district', 'month'], how='left')
    
    # 5. Fill Zeros Safely
    for c in ['actual_updates','cohort_births']:
        if c not in merged.columns:
            merged[c] = 0.0
    merged[['actual_updates','cohort_births']] = merged[['actual_updates','cohort_births']].fillna(0.0)
    
    print(f"    -> Expanded rows from {len(df)} to {len(merged)} (Full Coverage).")
    return merged

def load_and_prepare(data_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Load biometric and enrollment data, aggregate, and prepare for BPR analysis."""
    bio_folder = data_dir / "api_data_aadhar_biometric"
    enrol_folder = data_dir / "api_data_aadhar_enrolment"
    
    if not bio_folder.exists():
         bio_folder = data_dir.parent / "data" / "api_data_aadhar_biometric"
         enrol_folder = data_dir.parent / "data" / "api_data_aadhar_enrolment"

    df_bio = smart_load_csvs(bio_folder)
    df_enrol = smart_load_csvs(enrol_folder)

    if df_bio.empty or df_enrol.empty:
        sys.exit("CRITICAL ERROR: No readable CSV data found.")

    df_bio = normalize_names(df_bio)
    df_enrol = normalize_names(df_enrol)

    bio_col = detect_column(df_bio.columns.tolist(), [r'bio.*5.*17', r'5.*17.*bio', r'bio_age_5_17'])
    enrol_col = detect_column(df_enrol.columns.tolist(), [r'enrol.*0.*5', r'0.*5.*enrol', r'age.*0.*5'])

    if not bio_col or not enrol_col:
        sys.exit("CRITICAL ERROR: Could not identify metrics.")

    print(f"[*] Metric Mapping: Updates='{bio_col}' | Cohort='{enrol_col}'")

    df_bio[bio_col] = pd.to_numeric(df_bio[bio_col], errors='coerce').fillna(0)
    df_enrol[enrol_col] = pd.to_numeric(df_enrol[enrol_col], errors='coerce').fillna(0)

    bio_agg = df_bio.groupby(['state', 'district', 'month'])[bio_col].sum().reset_index().rename(columns={bio_col: 'actual_updates'})
    enrol_agg = df_enrol.groupby(['state', 'district', 'month'])[enrol_col].sum().reset_index().rename(columns={enrol_col: 'cohort_births'})

    master = pd.merge(bio_agg, enrol_agg, on=['state', 'district', 'month'], how='outer')
    master = expand_calendar_forensic(master)
    
    return master

# ---------------------------
# Core Analysis Engine
# ---------------------------
def compute_bpr(master: pd.DataFrame, lag_months: int, min_cohort_vol: float, smooth_w: int) -> pd.DataFrame:
    """Compute Biometric Pressure Ratio (BPR) with smoothing and trend analysis."""
    df = master.copy()
    df = df.sort_values(['state', 'district', 'month']).reset_index(drop=True)

    if lag_months > 0:
        df['expected_demand'] = df.groupby(['state', 'district'])['cohort_births'].shift(lag_months)
    else:
        df['expected_demand'] = df['cohort_births'] 

    df['valid_demand'] = df['expected_demand'].fillna(0) >= min_cohort_vol
    df['expected_demand_safe'] = df['expected_demand'].replace({0: np.nan})
    df['BPR'] = df['actual_updates'] / df['expected_demand_safe']
    df['BPR'] = df['BPR'].fillna(0.0)

    df['BPR_Smooth'] = df.groupby(['state', 'district'])['BPR'].transform(
        lambda x: x.rolling(window=smooth_w, min_periods=1, center=False).mean())

    return df

def compute_trend(series_months: pd.DatetimeIndex, series_vals: list[float]) -> float:
    """Compute linear trend slope for time series values."""
    if len(series_months) < 2: return 0.0
    months = pd.to_datetime(series_months)
    min_month = months.min()
    x = (months.year - min_month.year) * 12 + (months.month - min_month.month)
    y = np.array(series_vals, dtype=float)
    if np.all(np.isnan(y)) or np.nanstd(y) == 0: return 0.0
    try:
        A = np.vstack([x, np.ones(len(x))]).T
        slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
        return float(slope)
    except:
        return 0.0

def detect_risks_and_surges(df: pd.DataFrame, z_threshold: float, trend_window_months: int, strict_min_demand: int = 1, surge_threshold: float = 1.5) -> dict[str, pd.DataFrame]:
    """Detect operational backlogs (BPR < 0.8) and surges (BPR > threshold)."""
    latest = df['month'].max()
    cross = df[df['month'] == latest].copy()
    
    trends = []
    grouped = df.groupby(['state', 'district'])
    for (st, dist), g in grouped:
        g = g.sort_values('month')
        recent = g[g['month'] >= (latest - pd.DateOffset(months=trend_window_months))]
        slope = compute_trend(recent['month'].values, recent['BPR_Smooth'].values)
        trends.append({'state': st, 'district': dist, 'slope': slope})
    
    cross = cross.merge(pd.DataFrame(trends), on=['state', 'district'], how='left')
    cross['valid_demand'] = cross['expected_demand'].fillna(0) >= strict_min_demand

    strict_surge = cross[
        (cross['BPR_Smooth'] > surge_threshold) &
        (cross['slope'] > 0)
    ].copy()

    strict_backlog = cross[
        (cross['BPR_Smooth'] < 0.8) &
        (cross['valid_demand'] == True)
    ].copy()

    return {'strict_backlog': strict_backlog, 'strict_surge': strict_surge, 'cross': cross}

# ---------------------------
# Main Execution
# ---------------------------
def main() -> None:
    """Execute P2 BPR Cohort Analysis pipeline (load, compute, visualize)."""
    args = parse_args()
    BASE_DIR = Path(__file__).resolve().parents[1]
    DATA_DIR = BASE_DIR / "data"
    OUT_DIR = BASE_DIR / "outputs"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    master = load_and_prepare(DATA_DIR, OUT_DIR)
    total_months = master['month'].nunique()
    
    lag_used = args.lag_months
    if total_months < args.min_history_months:
        print(f"[*] Data Span: {total_months} months. Switching to SNAPSHOT MODE (Lag=0).")
        lag_used = 0

    df_bpr = compute_bpr(master, lag_used, args.min_cohort_vol, args.smoothing_window)
    df_bpr.to_csv(OUT_DIR / "P2_BPR_Master_TimeSeries.csv", index=False)
    
    # CALIBRATION
    bpr_vals = df_bpr['BPR_Smooth'].replace(0, np.nan).dropna()
    if len(bpr_vals) >= 50:
        p66, p90, p95 = np.percentile(bpr_vals, [66, 90, 95])
    else:
        p66, p90, p95 = 1.5, 3.0, 4.0
    
    calibration = {"p66": float(p66), "p90": float(p90), "p95": float(p95), "default_threshold": 1.5}
    with open(OUT_DIR / "P2_bpr_calibration.json", "w") as fh:
        json.dump(calibration, fh, indent=2)

    surge_threshold = max(1.5, p66)

    results = detect_risks_and_surges(df_bpr, args.z_threshold, args.trend_window, surge_threshold=surge_threshold)
    strict_backlog = results['strict_backlog']
    strict_surge = results['strict_surge']
    
    top_surge = strict_surge.sort_values("BPR_Smooth", ascending=False).head(20)
    top_backlog = strict_backlog.sort_values("BPR_Smooth").head(20)
    
    top_surge.to_csv(OUT_DIR / "P2_Surge_Report_STRICT.csv", index=False)
    top_backlog.to_csv(OUT_DIR / "P2_Backlog_Report_STRICT.csv", index=False)

    summary = {
        "mode": "snapshot" if lag_used==0 else "longitudinal",
        "total_months": int(total_months),
        "strict_surges_count": int(len(strict_surge)),
        "strict_backlogs_count": int(len(strict_backlog)),
        "surge_threshold_used": float(surge_threshold),
        "peak_bpr": float(df_bpr['BPR_Smooth'].max())
    }
    with open(OUT_DIR / "P2_summary_for_pdf.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    # VISUALIZATION (CALIBRATED LOGNORM PATCH)
    if len(strict_surge) > 0:
        top_d = strict_surge.head(30)['district'].tolist()
        title_main = "Top Operational Surge Districts"
    else:
        top_d = strict_backlog.head(30)['district'].tolist()
        title_main = "Critical Silent Backlogs"

    viz = df_bpr[df_bpr['district'].isin(top_d)].copy()
    
    if not viz.empty:
        pivot = viz.pivot_table(index='district', columns='month', values='BPR_Smooth')
        order = pivot.max(axis=1).sort_values(ascending=False).index
        pivot = pivot.reindex(order)

        # Apply Calibrated Settings
        vmax = max(p95, 10.0)
        vmin = 1.0
        
        # Limit to Last 6 Months
        last_month = pivot.columns.max()
        six_months_start = last_month - pd.DateOffset(months=5)
        pivot = pivot.loc[:, pivot.columns >= six_months_start]

        plt.figure(figsize=(14,10))
        norm = LogNorm(vmin=vmin, vmax=vmax)
        ax = sns.heatmap(pivot, cmap="Greens", annot=True, fmt=".1f", linewidths=0.35,
                        norm=norm, cbar_kws={'label':'Biometric Pressure Ratio (BPR; log scale)'},
                        vmax=vmax)
        
        xt = [d.strftime('%Y-%m') for d in pivot.columns]
        ax.set_xticklabels(xt, rotation=45, ha='right')
        
        # Annotate Top 6
        district_max = pivot.max(axis=1).sort_values(ascending=False)
        top6 = list(district_max.head(6).index)
        for d in top6:
            try:
                y = list(pivot.index).index(d)
                x = pivot.shape[1] - 1
                val = pivot.iloc[y, x]
                if not pd.isna(val):
                    ax.annotate(f"{val:.1f}x", xy=(x+0.25, y+0.5), xytext=(x+0.6, y+0.5),
                                fontsize=10, weight='bold', color='black', va='center')
            except: pass

        plt.title(f"P2: {title_main} — Last 6 months", fontsize=14, weight='bold')
        plt.xlabel("Timeline (Year 2025)", fontsize=12)
        plt.ylabel("District (Sorted by Intensity)", fontsize=12)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "P2_BPR_Heatmap.png", dpi=300)
        print(f"[*] Visualization Saved: {OUT_DIR}/P2_BPR_Heatmap.png")

if __name__ == "__main__":
    main()