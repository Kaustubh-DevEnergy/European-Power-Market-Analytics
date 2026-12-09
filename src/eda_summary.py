"""
EDA Summary Script for European Power Market Analytics 2024.
Loads the master dataset and prints core statistical insights.
"""

import pandas as pd
from pathlib import Path

def main():
    master_path = Path("Data/Clean_data/master_2024.csv")
    if not master_path.exists():
        print(f"Master dataset not found at {master_path}.")
        return

    print("Loading master dataset...")
    df = pd.read_csv(master_path, parse_dates=["time"])

    print("\n--- Dataset Overview ---")
    print(f"Total Records: {len(df):,}")
    print(f"Date Range: {df['time'].min()} to {df['time'].max()}")
    print(f"Total Columns: {len(df.columns)}")

    print("\n--- Summary Statistics (DE/LU Day-Ahead Price & Load) ---")
    cols_to_summarize = [c for c in ["da_price_de_eur_mwh", "total_load_kw", "temperature_c", "ghi_w_m2"] if c in df.columns]
    if cols_to_summarize:
        print(df[cols_to_summarize].describe())

    print("\nData check complete. Ready for modeling and analysis!")

if __name__ == "__main__":
    main()
