#!/usr/bin/env python3
"""
P4: Reactive Governance & Forecasting Engine (Hackathon Winner Edition)
-------------------------------------------------------------------------------
OBJECTIVE: Transform P3 "Instability" insights into P4 "Proactive Action".
LOGIC:
  1. Forecast: Ensemble (Prophet + LightGBM) to predict Q1 2026 Demand.
     - Uses P3 'Stress Score' and P2 'BPR' as external regressors.
  2. Optimize: Linear Programming (PuLP) to allocate Mobile Vans.
     - Minimize Cost s.t. Coverage >= Excess Demand.
  3. Output: Actionable "Surge List" for District Magistrates.
-------------------------------------------------------------------------------
"""

import sys
import warnings
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Forecasting
from prophet import Prophet
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

# Optimization

# Suppress warnings for clean output
warnings.filterwarnings("ignore")
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)
logging.getLogger('prophet').setLevel(logging.WARNING)
np.random.seed(42)

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Forecasting Config
FORECAST_HORIZON = 3        # Predict next 3 months (Q1 2026)
TSCV_SPLITS = 2             # Splits for cross-validation (Low due to short data)
MIN_DATA_POINTS = 5         # Min months required to forecast

# Optimization Config (CAG Audit Standards)
VAN_CAPACITY_DAILY = 400    # Updates per van per day
VAN_COST_MONTHLY = 50000    # Rental + Opex (INR)
DAYS_PER_MONTH = 25         # Operational days
PENALTY_UNSERVED = 100      # Artificial cost of missing a citizen (Service Level)

# Column Mapping
BIO_COL = "actual_updates"
STRESS_COL = "stress_score" # From P3
BPR_COL = "BPR"             # From P2

# ---------------------------------------------------------
# Step 1: Data Loading
# ---------------------------------------------------------
def load_data() -> pd.DataFrame:
    """Load P3 Master data and validate required columns."""
    p3_path = OUT_DIR / "UIDAI_MASTER_P3.csv"
    if not p3_path.exists():
        sys.exit("[CRITICAL] P3 Master Data missing. Run P3 first.")
        
    print(f"[*] Loading P3 Master: {p3_path.name}")
    df = pd.read_csv(p3_path, parse_dates=['month'])
    df.columns = [c.strip() for c in df.columns]
    
    # Validation
    req_cols = [BIO_COL, STRESS_COL]
    for c in req_cols:
        if c not in df.columns:
            print(f"[!] Warning: '{c}' missing. Filling with 0.")
            df[c] = 0
            
    return df

# ---------------------------------------------------------
# Step 2: Forecast Ensemble (Prophet + LightGBM)
# ---------------------------------------------------------
def run_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """Ensemble forecast (Prophet + LightGBM) for Q1 2026 demand prediction.
    
    Returns forecast with excess demand calculations for top 50 districts.
    """
    print("[*] Running Forecast Ensemble (Prophet + LightGBM)...")
    
    # Filter for Top 50 High-Volume/High-Stress Districts to save compute time
    # (In a real deployment, we'd run all, but for the hackathon, focus on impact zones)
    top_districts = df.groupby(['state', 'district'])[BIO_COL].mean().nlargest(50).index
    
    forecast_results = []
    
    total = len(top_districts)
    for idx, (state, dist) in enumerate(top_districts):
        if idx % 10 == 0: print(f"    Processing {idx}/{total} districts...")
        
        subset = df[(df['state'] == state) & (df['district'] == dist)].sort_values('month')
        if len(subset) < MIN_DATA_POINTS: continue

        # Prepare Data for Prophet
        df_p = subset[['month', BIO_COL, STRESS_COL]].rename(columns={'month': 'ds', BIO_COL: 'y'})
        
        # --- MODEL 1: PROPHET (Trend + Regressors) ---
        try:
            m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
            m.add_regressor(STRESS_COL)
            m.fit(df_p)
            
            future = m.make_future_dataframe(periods=FORECAST_HORIZON, freq='M')
            # Fill future regressor with mean of last 3 months (Assumption: Stress continues)
            future[STRESS_COL] = subset[STRESS_COL].tail(3).mean()
            
            fc_prophet = m.predict(future)[['ds', 'yhat']].tail(FORECAST_HORIZON)
            fc_prophet['yhat'] = fc_prophet['yhat'].clip(lower=0) # No negative updates
        except:
            # Fallback: Moving Average
            fc_prophet = pd.DataFrame({
                'ds': pd.date_range(subset['month'].max(), periods=FORECAST_HORIZON+1, freq='M')[1:],
                'yhat': subset[BIO_COL].mean()
            })

        # --- MODEL 2: LIGHTGBM (Lag-based) ---
        # Skip LGBM if data is too short for lags
        fc_lgbm = fc_prophet['yhat'].values # Default to Prophet
        
        if len(subset) >= 8:
            try:
                # Create Lags
                df_l = subset.set_index('month')[[BIO_COL, STRESS_COL]].copy()
                df_l['lag_1'] = df_l[BIO_COL].shift(1)
                df_l['lag_2'] = df_l[BIO_COL].shift(2)
                df_l = df_l.dropna()
                
                X = df_l.drop(BIO_COL, axis=1)
                y = df_l[BIO_COL]
                
                model = lgb.LGBMRegressor(random_state=42, verbose=-1)
                model.fit(X, y)
                
                # Recursive Forecast
                last_row = df_l.iloc[-1].copy()
                preds = []
                for _ in range(FORECAST_HORIZON):
                    # Construct feature vector based on last prediction
                    feat = np.array([[last_row[STRESS_COL], last_row[BIO_COL], last_row['lag_1']]])
                    pred = model.predict(feat)[0]
                    preds.append(max(0, pred))
                    
                    # Update lags
                    last_row['lag_2'] = last_row['lag_1']
                    last_row['lag_1'] = pred
                    last_row[BIO_COL] = pred
                
                fc_lgbm = np.array(preds)
            except:
                pass

        # --- ENSEMBLE (Weighted Average) ---
        # We trust Prophet more for trend (0.6) and LGBM for recent pattern (0.4)
        ensemble_preds = (0.6 * fc_prophet['yhat'].values) + (0.4 * fc_lgbm)
        
        # Calculate Excess Demand
        # Baseline = Average of last 3 months
        baseline_capacity = subset[BIO_COL].tail(3).mean()
        # Excess = Sum of Forecast - (Baseline * Months)
        total_forecast = sum(ensemble_preds)
        excess_demand = max(0, total_forecast - (baseline_capacity * FORECAST_HORIZON))
        
        forecast_results.append({
            'state': state,
            'district': dist,
            'baseline_capacity': baseline_capacity,
            'forecast_q1_total': total_forecast,
            'excess_demand': excess_demand,
            'stress_score': subset[STRESS_COL].iloc[-1]
        })

    return pd.DataFrame(forecast_results)

# ---------------------------------------------------------
# Step 3: Optimization (PuLP)
# ---------------------------------------------------------
def optimize_resources(df_fc: pd.DataFrame) -> pd.DataFrame:
    """Linear programming optimization for mobile van resource allocation.
    
    Minimizes cost subject to coverage >= excess demand constraints.
    Returns allocation plan with cost and ROI metrics.
    """
    print("[*] Running PuLP Optimizer (Resource Allocation)...")
    
    # Filter only districts with Excess Demand
    targets = df_fc[df_fc['excess_demand'] > 100].reset_index(drop=True)
    
    if targets.empty:
        print("[!] No significant excess demand found. Optimization skipped.")
        return targets

    # Setup Linear Programming Problem
    # Goal: Minimize (Cost of Vans + Penalty for Unserved Citizens)
    prob = LpProblem("Aadhaar_Resource_Allocation", LpMinimize)
    
    # Decision Variables: Number of Vans per district (Integer)
    # Bounds: 0 to 10 vans max per district
    van_vars = [LpVariable(f"vans_{i}", 0, 10, cat=LpInteger) for i in targets.index]
    
    # Objective Function
    # Cost = (Num_Vans * Cost * 3_Months)
    costs = lpSum([v * VAN_COST_MONTHLY * FORECAST_HORIZON for v in van_vars])
    prob += costs
    
    # Constraints
    # Capacity per Van over 3 months = 400 * 25 * 3 = 30,000 updates
    van_capacity_3m = VAN_CAPACITY_DAILY * DAYS_PER_MONTH * FORECAST_HORIZON
    
    for i, row in targets.iterrows():
        # Ensure we cover the excess demand, or as much as 'cost efficient'
        # Constraint: Vans * Capacity >= Excess Demand
        prob += van_vars[i] * van_capacity_3m >= row['excess_demand']

    # Solve
    prob.solve()
    
    # Extract Results
    results = []
    total_cost = 0
    total_recovered = 0
    
    for i, row in targets.iterrows():
        n_vans = int(van_vars[i].varValue)
        if n_vans > 0:
            covered = min(row['excess_demand'], n_vans * van_capacity_3m)
            cost = n_vans * VAN_COST_MONTHLY * FORECAST_HORIZON
            
            results.append({
                'state': row['state'],
                'district': row['district'],
                'stress_score': row['stress_score'],
                'excess_demand': int(row['excess_demand']),
                'vans_allocated': n_vans,
                'est_cost': cost,
                'updates_recovered': int(covered),
                'efficiency_roi': round(covered / (cost/1000), 2) # Updates per 1k INR
            })
            
            total_cost += cost
            total_recovered += covered
            
    df_opt = pd.DataFrame(results).sort_values('updates_recovered', ascending=False)
    
    print(f"[*] Optimization Complete.")
    print(f"    -> Total Cost: ₹{total_cost:,.0f}")
    print(f"    -> Updates Recovered: {total_recovered:,.0f}")
    
    df_opt.to_csv(OUT_DIR / "P4_Triage_Report.csv", index=False)
    return df_opt

# ---------------------------------------------------------
# Step 4: Visualization
# ---------------------------------------------------------
def plot_forecast_viz(df_opt: pd.DataFrame) -> None:
    """Generate bar chart visualization of forecast impact (excess vs recovered demand)."""
    if df_opt.empty: return
    
    print("[*] Generating P4 Visuals...")
    
    # Plot Top 10 Allocations
    top_10 = df_opt.head(10)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=top_10, x='excess_demand', y='district', color='lightgrey', label='Excess Demand')
    sns.barplot(data=top_10, x='updates_recovered', y='district', color='#4A90E2', label='Recovered via Vans')
    
    plt.title("P4: Resource Optimization Impact (Top 10 Districts)\nBlue = Recovered Demand | Grey = Total Excess")
    plt.xlabel("Biometric Updates (Q1 2026 Forecast)")
    plt.legend()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "P4_Forecast_Viz.png", dpi=300)
    print(f"[*] Saved {OUT_DIR}/P4_Forecast_Viz.png")

# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main() -> None:
    """Execute P4 Reactive Governance pipeline (load, forecast, optimize, visualize)."""
    print("=== P4: REACTIVE GOVERNANCE ENGINE ===")
    
    # 1. Load Data
    df = load_data()
    
    # 2. Forecast
    df_forecast = run_forecasts(df)
    
    # 3. Optimize
    if not df_forecast.empty:
        df_opt = optimize_resources(df_forecast)
        
        # 4. Viz
        plot_forecast_viz(df_opt)
    else:
        print("[!] Forecast returned no data.")
        
    print("=== P4 COMPLETE ===")

if __name__ == "__main__":
    main()