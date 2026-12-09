import pandas as pd
import os

# ── FOLDER PATHS ─────────────────────────────────────────
raw_folder   = r"C:\Users\kaust\Utility_Project\Data\Raw_data" + "\\"
clean_folder = r"C:\Users\kaust\Utility_Project\Data\Clean_data" + "\\"
os.makedirs(clean_folder, exist_ok=True)

# ── IMPORT — read everything, no settings ────────────────
df = pd.read_csv(raw_folder + "weather_2024.csv", header=None)

# ── SLICE — keep only from row 3 onwards ─────────────────
df = df.iloc[3:, 0:4].reset_index(drop=True)

# ── RENAME COLUMNS ───────────────────────────────────────
df.columns = ["time", "ghi_w_m2", "direct_radiation_w_m2", "temperature_c"]

# ── CONVERT TIMESTAMP ────────────────────────────────────
df["time"] = pd.to_datetime(df["time"], format="%Y-%m-%dT%H:%M")

# ── CONVERT NUMERIC COLUMNS ──────────────────────────────
df["ghi_w_m2"]              = pd.to_numeric(df["ghi_w_m2"],              errors="coerce")
df["direct_radiation_w_m2"] = pd.to_numeric(df["direct_radiation_w_m2"], errors="coerce")
df["temperature_c"]         = pd.to_numeric(df["temperature_c"],         errors="coerce")

# ── FILL ANY MISSING VALUES ───────────────────────────────
df["ghi_w_m2"]              = df["ghi_w_m2"].ffill()
df["direct_radiation_w_m2"] = df["direct_radiation_w_m2"].ffill()
df["temperature_c"]         = df["temperature_c"].ffill()

# ── CHECK ─────────────────────────────────────────────────
print("Shape:", df.shape)
print("\nDtypes:\n", df.dtypes)
print("\nNaN count:\n", df.isna().sum())
print("\nFirst 3 rows:\n", df.head(3).to_string())
print("\nStats:\n", df.describe().round(2))

# ── EXPORT ───────────────────────────────────────────────
df.to_csv(clean_folder + "weather_2024_clean.csv", index=False)
print("\n✅ Weather — clean and saved!")