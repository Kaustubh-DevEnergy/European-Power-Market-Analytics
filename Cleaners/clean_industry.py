import pandas as pd
import os

# ── FOLDER PATHS ─────────────────────────────────────────
raw_folder   = r"C:\Users\kaust\Utility_Project\Data\Raw_data" + "\\"
clean_folder = r"C:\Users\kaust\Utility_Project\Data\Clean_data" + "\\"
os.makedirs(clean_folder, exist_ok=True)

# ── IMPORT ────────────────────────────────────────────────
df = pd.read_csv(raw_folder + "industry_load.csv", sep=";", skiprows=1, header=0)
df.rename(columns={"Time stamp": "time"}, inplace=True)
df["time"] = df["time"].astype(str).str.replace(r'\s+[a-zA-Z]+$', '', regex=True).str.strip()
df["time"] = pd.to_datetime(df["time"], format="%d.%m.%Y %H:%M:%S", errors="coerce")
df = df.dropna(subset=["time"]).reset_index(drop=True)

# ── KEEP 2017 ONLY ────────────────────────────────────────
df = df[df["time"].dt.year == 2017].reset_index(drop=True)

# ── REMAP 2017 → 2024 ────────────────────────────────────
df["time"] = df["time"] + pd.DateOffset(years=7)

# ── DROP DUPLICATES caused by DST clock-back ─────────────
dupes = df["time"].duplicated().sum()
if dupes > 0:
    print(f"⚠️  Dropping {dupes} duplicate timestamps (DST clock-back)")
df = df.drop_duplicates(subset="time", keep="first").reset_index(drop=True)

# ── BUILD FULL 2024 15-MIN INDEX (incl. Feb 29 leap day) ──
full_index = pd.date_range("2024-01-01 00:15", "2024-12-31 23:45", freq="15min")
df = df.set_index("time").reindex(full_index).reset_index()
df.rename(columns={"index": "time"}, inplace=True)

# ── RENAME LG COLUMNS ─────────────────────────────────────
lg_cols = [c for c in df.columns if c.startswith("LG")]
rename_map = {c: c.lower().replace(" ", "_") for c in lg_cols}
df.rename(columns=rename_map, inplace=True)
lg_cols = list(rename_map.values())

# ── CONVERT NUMERIC + FFILL (fills DST gaps + Feb 29) ────
df[lg_cols] = df[lg_cols].apply(pd.to_numeric, errors="coerce")
df[lg_cols] = df[lg_cols].ffill()

# ── ADD TOTAL LOAD COLUMN ─────────────────────────────────
df["total_load_kw"] = df[lg_cols].sum(axis=1)

# ── CHECK ─────────────────────────────────────────────────
print("Shape:", df.shape)
print("\nNaN count:\n", df.isna().sum().to_string())
print("\nFirst 3 rows:\n", df[["time", "lg_01", "lg_30", "total_load_kw"]].head(3).to_string())
print("\nTotal Load Stats:\n", df["total_load_kw"].describe().round(2))

# ── EXPORT ────────────────────────────────────────────────
df.to_csv(clean_folder + "industry_load_2024_clean.csv", index=False)
print("\n✅ Industry Load — remapped to 2024 and saved!")