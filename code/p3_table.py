#!/usr/bin/env python3
"""P3 Helper: Generate publication-ready visualization of top instability districts.

Input: P3_Stress_Report.csv (from instability_anomaly.py)
Output: P3_Top5_Instability.png

This script creates a styled matplotlib table showing the top 5 districts
with highest identity system instability scores for executive reporting.
"""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
stress_path = OUT_DIR / "P3_Stress_Report.csv"

# Load Data
try:
    df: pd.DataFrame = pd.read_csv(stress_path)
    # Select Top 5 for the visual
    top5 = df.head(5)[['district', 'state', 'stress_score', 'is_anomaly']].copy()
    top5['stress_score'] = top5['stress_score'].round(3)
    top5.rename(columns={'district': 'District', 'state': 'State', 'stress_score': 'Stress Score', 'is_anomaly': 'Flags'}, inplace=True)
    
    # Create Table Plot
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = [top5.columns.tolist()] + top5.values.tolist()
    table = ax.table(cellText=table_data, colLabels=None, cellLoc='center', loc='center')
    
    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Color Header
    for (i, j), cell in table.get_celld().items():
        if i == 0:
            cell.set_text_props(weight='bold', color='white')
            cell.set_facecolor('#D0021B')  # Forensic Red
        else:
            cell.set_facecolor('#F9F9F9')

    plt.title("P3: Top 'Hidden Instability' Districts (Forensic Audit)", fontsize=12, weight='bold', pad=10)
    plt.savefig(OUT_DIR / "P3_Top5_Instability.png", dpi=300, bbox_inches='tight')
    print(f"[*] Table saved to {OUT_DIR}/P3_Top5_Instability.png")

except Exception as e:
    print(f"[ERROR] Could not generate table: {e}")