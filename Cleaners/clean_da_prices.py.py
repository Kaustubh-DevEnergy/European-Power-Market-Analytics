import pandas as pd
import os

# ── FOLDER PATHS ─────────────────────────────────────────
raw_folder   = r"C:\Users\kaust\Utility_Project\Data\Raw_data" + "\\"
clean_folder = r"C:\Users\kaust\Utility_Project\Data\Clean_data" + "\\"
os.makedirs(clean_folder, exist_ok=True)

# ── IMPORT ───────────────────────────────────────────────
df = pd.read_csv(raw_folder + "da_prices_2024.csv", sep=";")

# ── CONVERT TIMESTAMPS ───────────────────────────────────
df["Start date"] = pd.to_datetime(df["Start date"], format="%b %d, %Y %I:%M %p")
df["End date"]   = pd.to_datetime(df["End date"],   format="%b %d, %Y %I:%M %p")

# ── FIX STR COLUMNS ──────────────────────────────────────
df["DE/AT/LU [€/MWh] Calculated resolutions"] = pd.to_numeric(
    df["DE/AT/LU [€/MWh] Calculated resolutions"], errors="coerce")
df["Slovenia [€/MWh] Calculated resolutions"]  = pd.to_numeric(
    df["Slovenia [€/MWh] Calculated resolutions"],  errors="coerce")

# ── DROP EMPTY COLUMN ─────────────────────────────────────
df = df.drop(columns=["DE/AT/LU [€/MWh] Calculated resolutions"])

# ── FILL 1 MISSING SLOVENIA VALUE ────────────────────────
df["Slovenia [€/MWh] Calculated resolutions"] = (
    df["Slovenia [€/MWh] Calculated resolutions"].ffill())

# ── FINAL CHECK ──────────────────────────────────────────
print(df.dtypes)
print(f"\nNaN count:\n{df.isna().sum()}")
print(f"\nShape: {df.shape}")

# ── EXPORT ───────────────────────────────────────────────
df.to_csv(clean_folder + "da_prices_2024_clean.csv", index=False)
print("\n✅ DA Prices — fully clean and saved!")