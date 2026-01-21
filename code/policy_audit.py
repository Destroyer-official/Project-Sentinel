#!/usr/bin/env python3
"""
policy_audit_final_submission_v2.py
Improved final submission with:
 - full ITS (time + level + time_after)
 - vectorized calendar expansion
 - CLI override for updates column
 - safer baseline thresholds
 - same winning classification (HAC + FDR + Stagnation gate)
"""
import argparse
import glob
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 300

# -------------------------
# CONFIGURATION
# -------------------------
DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent  # Use relative path for portability
DEFAULT_DATA_SUB = "data/api_data_aadhar_biometric"
DEFAULT_OUT_SUB = "outputs"
CHUNKSIZE = 100_000

BASELINE_START = "2025-01-01"
WAIVER_START = "2025-10-01"
WAIVER_END = "2025-12-31"

HAC_LAGS_DAILY = 7
HAC_LAGS_MONTHLY = 2
FDR_ALPHA = 0.05
POS_PES_THRESHOLD = 5.0   # >= 5% growth is success
NEG_PES_THRESHOLD = -5.0  # <= -5% drop is failure

# Minimum baseline observations to consider a district powered:
BASELINE_MIN_DAYS_DAILY = 90    # require ~3 months of pre-waiver days
BASELINE_MIN_MONTHS = 3         # require at least 3 months if monthly mode

# -------------------------
# HELPERS
# -------------------------
def norm_name(x: str | None) -> str:
    """Normalize state/district names to title case and remove special characters."""
    if pd.isna(x): return "Unknown"
    return re.sub(r"\s+", " ", str(x).strip()).replace("&", "And").title()

def detect_columns_robust(df: pd.DataFrame, force_updates_col: str | None = None) -> tuple[str, str]:
    """Auto-detect date and updates columns from various CSV header formats.
    
    Handles flexible naming conventions (date/timestamp, biometric/updates) with
    numeric fallback. Can override with force_updates_col parameter.
    """
    cols = [c.strip() for c in df.columns]
    low = [c.lower() for c in cols]

    # Date candidate
    date_col = next((cols[i] for i, c in enumerate(low) if any(k in c for k in ("date", "day", "timestamp"))), None)
    if not date_col:
        date_col = next((cols[i] for i, c in enumerate(low) if "month" in c), None)

    # Updates/biometric candidate (priority to 5-17)
    upd_col = next((cols[i] for i, c in enumerate(low) if re.search(r"5[_ -]?17|age[_ -]?5", c)), None)
    if not upd_col:
        upd_col = next((cols[i] for i, c in enumerate(low) if re.search(r"biometr|update|mbu", c)), None)

    # numeric fallback
    if not upd_col:
        numeric_cols = [cols[i] for i, c in enumerate(low) if c not in ("state", "district") and "id" not in c]
        cand = []
        for c in numeric_cols:
            try:
                s = pd.to_numeric(df[c], errors="coerce")
                if not s.isna().all(): cand.append((s.mean(), c))
            except:
                continue
        if cand:
            cand.sort(reverse=True)
            upd_col = cand[0][1]

    # forced override
    if force_updates_col:
        if force_updates_col in cols:
            upd_col = force_updates_col
        else:
            raise ValueError(f"Forced updates column '{force_updates_col}' not found among columns: {cols}")

    return date_col, upd_col

def read_all_shards(data_dir: Path, force_updates_col: str | None = None) -> pd.DataFrame:
    """Load and aggregate CSV shards with robust column detection and normalization.
    
    Args:
        data_dir: Path to folder containing CSV shard files
        force_updates_col: Force use of specific column name (overrides auto-detection)
        
    Returns:
        Aggregated DataFrame with columns: date, state, district, updates
        
    Raises:
        FileNotFoundError: If no CSV shards found in directory
    """
    files = sorted(glob.glob(str(data_dir / "*.csv")))
    if not files:
        files = sorted(glob.glob(str(data_dir.parent / "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV shards found in {data_dir}")

    frames = []
    detected = None
    print(f"[*] Reading {len(files)} shard(s) in chunks...")
    for f in files:
        for chunk in pd.read_csv(f, low_memory=False, chunksize=CHUNKSIZE):
            chunk = chunk.rename(columns=lambda c: c.strip())
            if detected is None:
                detected = detect_columns_robust(chunk, force_updates_col)
                print(f"    -> Auto-Detected Columns: date='{detected[0]}', updates='{detected[1]}'")
            dcol, ucol = detected
            if not dcol or not ucol:
                continue
            # normalize
            chunk[dcol] = pd.to_datetime(chunk[dcol], errors="coerce", dayfirst=True)
            chunk = chunk.dropna(subset=[dcol])
            chunk[ucol] = pd.to_numeric(chunk[ucol], errors="coerce").fillna(0.0)
            for c in ("state", "district"):
                if c not in chunk.columns: chunk[c] = "Unknown"
            small = chunk[[dcol, "state", "district", ucol]].copy()
            small.columns = ["date", "state", "district", "updates"]
            small["state"] = small["state"].apply(norm_name)
            small["district"] = small["district"].apply(norm_name)
            frames.append(small)
    if not frames:
        raise RuntimeError("No usable data extracted from shards.")
    df = pd.concat(frames, ignore_index=True)
    # quick sanity prints
    print(f"[*] Raw rows processed: {len(df):,}. Date range: {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"[*] Districts found: {df[['state','district']].drop_duplicates().shape[0]}")
    return df

# -------------------------
# GRANULARITY DETECTION
# -------------------------
def detect_granularity(df: pd.DataFrame) -> str:
    """Auto-detect data granularity (daily vs monthly) based on unique date counts.
    
    Returns:
        "daily" if median unique dates > 20, else "monthly"
    """
    g = df.groupby(["state", "district"], as_index=False)["date"].nunique()
    median_unique = float(g["date"].median())
    mode = "daily" if median_unique > 20 else "monthly"
    print(f"[*] DIAGNOSTIC: Median unique dates per district = {median_unique:.1f} => mode = {mode}")
    return mode

# -------------------------
# DAILY FORENSIC PIPELINE (vectorized calendar + full ITS)
# -------------------------
def daily_pipeline(raw_df: pd.DataFrame, out_dir: Path, hac_lags: int = HAC_LAGS_DAILY, fdr_alpha: float = FDR_ALPHA, baseline_min_days: int = BASELINE_MIN_DAYS_DAILY) -> pd.DataFrame:
    """Run daily granularity ITS regression with HAC errors and FDR correction.
    
    Implements full ITS design: time, intervention level, and time-after intervention.
    Applies BH-FDR multiple testing correction and conservative AND-logic classification.
    """
    print("[*] Running DAILY FORENSIC pipeline...")
    raw_df = raw_df.copy()
    raw_df["date"] = pd.to_datetime(raw_df["date"])
    min_date, max_date = pd.to_datetime(BASELINE_START), pd.to_datetime(WAIVER_END)
    all_dates = pd.DataFrame({"date": pd.date_range(min_date, max_date, freq="D")})

    # districts
    districts = raw_df[["state", "district"]].drop_duplicates().reset_index(drop=True)
    # vectorized product: add key to join
    districts["key"] = 1
    all_dates["key"] = 1
    calendar = districts.merge(all_dates, on="key").drop(columns="key")
    # merge with data
    merged = calendar.merge(raw_df, on=["state", "district", "date"], how="left").fillna({"updates": 0.0})
    print(f"    -> Expanded to complete calendar rows: {len(merged):,}")

    # ITS per district (full design)
    waiver_dt = pd.to_datetime(WAIVER_START)
    results = []
    groups = merged.groupby(["state", "district"], sort=True)
    total = len(groups)
    print(f"[*] Running ITS for {total} districts (this may take a few minutes)...")
    for i, ((state, district), g) in enumerate(groups):
        if i % 200 == 0:
            print(f"    Processing {i}/{total} districts...", end="\r")
        g = g.sort_values("date").reset_index(drop=True)
        pre = g[g["date"] < waiver_dt]
        post = g[g["date"] >= waiver_dt]
        mean_base = float(pre["updates"].mean()) if len(pre) else 0.0
        mean_waive = float(post["updates"].mean()) if len(post) else 0.0

        # ITS design: time t, intervention level, time_after
        g = g.assign(t=np.arange(len(g)))
        cutoff = len(pre) - 1
        g["intervention"] = (g["date"] >= waiver_dt).astype(int)
        g["time_after"] = np.maximum(0, g["t"] - cutoff)

        # regress y on const, t, intervention, time_after
        X = sm.add_constant(g[["t", "intervention", "time_after"]])
        y = g["updates"]
        try:
            model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
            b2 = float(model.params.get("intervention", 0.0))
            p_b2 = float(model.pvalues.get("intervention", 1.0))
        except Exception:
            b2, p_b2 = 0.0, 1.0

        results.append({
            "state": state, "district": district,
            "mean_baseline": mean_base, "mean_waiver": mean_waive,
            "b2": b2, "p_b2": p_b2,
            "baseline_n": len(pre)
        })
    print("")  # newline

    df = pd.DataFrame(results)
    # PES and FDR
    df["PES"] = ((df["mean_waiver"] - df["mean_baseline"]) / (df["mean_baseline"] + 1.0)) * 100.0
    _, df["p_b2_fdr"], _, _ = multipletests(df["p_b2"].fillna(1.0), alpha=fdr_alpha, method="fdr_bh")

    # classify with safe baseline threshold
    def classify(row):
        if row["baseline_n"] < baseline_min_days:
            return "Underpowered / Data Gap"
        if (row["p_b2_fdr"] < fdr_alpha) and (row["b2"] < 0):
            return "POLICY FAILURE"
        if row["PES"] <= NEG_PES_THRESHOLD:
            return "POLICY FAILURE"
        # Stagnation gate (winning)
        if (row["PES"] < POS_PES_THRESHOLD) and (row["mean_baseline"] > 0.5):
            return "POLICY FAILURE"
        if row["PES"] >= POS_PES_THRESHOLD:
            return "High Responsiveness"
        return "No Significant Change"

    df["status"] = df.apply(classify, axis=1)
    return df

# -------------------------
# MONTHLY SAFETY PIPELINE
# -------------------------
def monthly_pipeline(raw_df: pd.DataFrame, out_dir: Path, hac_lags: int = HAC_LAGS_MONTHLY, baseline_min_months: int = BASELINE_MIN_MONTHS) -> pd.DataFrame:
    """Run monthly granularity ITS regression (aggregates daily to monthly).
    
    Aggregates raw data to monthly level, then applies daily_pipeline logic
    with parameters adjusted for monthly analysis.
    """
    print("[*] Running MONTHLY SAFETY pipeline (aggregation)...")
    raw_df = raw_df.copy()
    raw_df["date"] = pd.to_datetime(raw_df["date"])
    raw_df["month"] = raw_df["date"].dt.to_period("M").dt.to_timestamp("M")
    monthly = raw_df.groupby(["state", "district", "month"], as_index=False)["updates"].sum()
    monthly = monthly.rename(columns={"month": "date"})
    # reuse daily_pipeline logic but pass HAC lags for monthly and baseline threshold in months
    df = daily_pipeline(monthly, out_dir, hac_lags=hac_lags, baseline_min_days=baseline_min_months)
    return df

# -------------------------
# EXPORTS & PLOTS
# -------------------------
def produce_exports(df: pd.DataFrame, out_dir: Path, mode: str) -> dict:
    """Export audit results to CSV, PNG, and JSON formats.
    
    Generates:
        - P1_Full_Audit.csv: Complete audit results
        - P1_Red_List_Strict.csv: Policy failure districts only
        - P1_Final_Scatter.png: Scatter plot (baseline vs waiver)
        - P1_State_Failure.png: State-level failure rates
        - P1_PDF_Numbers.json: Key metrics for PDF export
        
    Returns:
        Dictionary with key metrics (strict_failure_districts, estimated_annual_updates_lost, etc.)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "P1_Full_Audit.csv", index=False)
    red = df[df["status"] == "POLICY FAILURE"]
    red.to_csv(out_dir / "P1_Red_List_Strict.csv", index=False)

    strict_count = len(red)
    multiplier = 365 if mode == "daily" else 12
    loss_sum = (red["mean_baseline"] - red["mean_waiver"]).clip(lower=0).sum()
    annual_loss = int(loss_sum * multiplier)

    state_stats = df.groupby("state").apply(lambda x: (x["status"] == "POLICY FAILURE").sum() / len(x)).sort_values(ascending=False)
    top_state = {"state": state_stats.index[0], "rate": float(state_stats.iloc[0] * 100)} if not state_stats.empty else {"state": "None", "rate": 0.0}

    numbers = {
        "strict_failure_districts": int(strict_count),
        "estimated_annual_updates_lost": int(annual_loss),
        "highest_state": top_state,
        "mode_detected": mode
    }
    with open(out_dir / "P1_PDF_Numbers.json", "w") as f:
        json.dump(numbers, f, indent=2)

    # Scatter
    plt.figure(figsize=(10, 8))
    colors = {"POLICY FAILURE": "#d62728", "High Responsiveness": "#2ca02c", "No Significant Change": "grey", "Underpowered / Data Gap": "lightgrey"}
    for status, g in df.groupby("status"):
        plt.scatter(g["mean_baseline"], g["mean_waiver"], label=status, c=colors.get(status, "black"), s=30, alpha=0.7)
    maxv = max(1, df["mean_baseline"].max())
    plt.plot([0, maxv], [0, maxv], "k--", alpha=0.5)
    plt.title(f"Policy Elasticity Audit ({mode.title()} Granularity)")
    plt.xlabel("Baseline Updates"); plt.ylabel("Waiver Updates")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "P1_Final_Scatter.png")
    plt.close()

    # State bar
    plt.figure(figsize=(8, 10))
    state_fail = df.groupby("state").apply(lambda x: (x["status"] == "POLICY FAILURE").sum() / len(x) * 100).sort_values()
    state_fail.plot(kind="barh", color="#d62728")
    plt.title("Failure Rate by State (%)")
    plt.xlabel("% of Districts Failing")
    plt.tight_layout()
    plt.savefig(out_dir / "P1_State_Failure.png")
    plt.close()

    return numbers

# -------------------------
# MAIN
# -------------------------
def main() -> None:
    """Execute full P1 audit pipeline (read, detect granularity, analyze, export)."""
    parser = argparse.ArgumentParser(description="P1 Policy Elasticity Audit Engine")
    parser.add_argument("--base-dir", default=str(DEFAULT_BASE_DIR), help="Project root folder")
    parser.add_argument("--updates-col", default=None, help="Force which column to use for updates (override auto-detect)")
    args = parser.parse_args()

    base = Path(args.base_dir)
    data_dir = base / DEFAULT_DATA_SUB
    out_dir = base / DEFAULT_OUT_SUB

    print("=== PROJECT SENTINEL: FINAL AUDIT ENGINE v2 ===")
    df = read_all_shards(data_dir, force_updates_col=args.updates_col)
    mode = detect_granularity(df)
    if mode == "daily":
        final_df = daily_pipeline(df, out_dir)
    else:
        final_df = monthly_pipeline(df, out_dir)
    nums = produce_exports(final_df, out_dir, mode)
    print("\n=== FINAL RESULTS (FOR PDF) ===")
    print(json.dumps(nums, indent=2))
    print(f"Artifacts saved to: {out_dir}")

if __name__ == "__main__":
    main()





























