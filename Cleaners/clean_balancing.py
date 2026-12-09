import pandas as pd
import os

# ── FOLDER PATHS ─────────────────────────────────────────
raw_folder   = r"C:\Users\kaust\Utility_Project\Data\Raw_data" + "\\"
clean_folder = r"C:\Users\kaust\Utility_Project\Data\Clean_data" + "\\"
os.makedirs(clean_folder, exist_ok=True)

# ── IMPORT ───────────────────────────────────────────────
df = pd.read_csv(raw_folder + "balancing_energy_2024.csv", sep=";")

# ── RENAME COLUMNS ───────────────────────────────────────
df.columns = ["start_date", "end_date",
              "volume_up_mwh", "volume_down_mwh",
              "price_eur_mwh"]

# ── CONVERT TIMESTAMPS ───────────────────────────────────
df["start_date"] = pd.to_datetime(df["start_date"], format="%b %d, %Y %I:%M %p")
df["end_date"]   = pd.to_datetime(df["end_date"],   format="%b %d, %Y %I:%M %p")

# ── CONVERT VOLUMES AND PRICE ─────────────────────────────
# "-" means no balancing activated → becomes NaN → fill with 0
df["volume_up_mwh"]   = pd.to_numeric(df["volume_up_mwh"],   errors="coerce").fillna(0)
df["volume_down_mwh"] = pd.to_numeric(df["volume_down_mwh"], errors="coerce").fillna(0)
df["price_eur_mwh"]   = pd.to_numeric(df["price_eur_mwh"],   errors="coerce")

# ── FILL ANY MISSING PRICES ───────────────────────────────
df["price_eur_mwh"] = df["price_eur_mwh"].ffill()

# ── CHECK ─────────────────────────────────────────────────
print("Shape:", df.shape)
print("\nDtypes:\n", df.dtypes)
print("\nNaN count:\n", df.isna().sum())
print("\nFirst 3 rows:\n", df.head(3).to_string())

# ── EXPORT ───────────────────────────────────────────────
df.to_csv(clean_folder + "balancing_energy_2024_clean.csv", index=False)
print("\n✅ Balancing Energy — clean and saved!")