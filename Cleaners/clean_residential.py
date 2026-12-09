import pandas as pd
import os

# ── FOLDER PATHS ─────────────────────────────────────────
raw_folder   = r"C:\Users\kaust\Utility_Project\Data\Raw_data" + "\\"
clean_folder = r"C:\Users\kaust\Utility_Project\Data\Clean_data" + "\\"
os.makedirs(clean_folder, exist_ok=True)

# ── READ H0 SHEET — skip 3 header rows, drop footer ──────
df_profile = pd.read_excel(raw_folder + "Reprasentative_Profile_VDEW.xls",
                           sheet_name="H0", header=None)
df_profile = df_profile.iloc[3:99, :].copy().reset_index(drop=True)
df_profile.columns = [
    "time_slot",
    "winter_sa", "winter_so", "winter_wt",
    "sommer_sa", "sommer_so", "sommer_wt",
    "trans_sa",  "trans_so",  "trans_wt"
]

# ── CLEAN PROFILE VALUES ──────────────────────────────────
value_cols = [c for c in df_profile.columns if c != "time_slot"]
df_profile[value_cols] = df_profile[value_cols].apply(pd.to_numeric, errors="coerce")
print("Profile shape:", df_profile.shape)
print(df_profile.head(3).to_string())

# ── BUILD FULL 2024 15-MIN TIMESTAMP INDEX ────────────────
timestamps = pd.date_range("2024-01-01 00:15", "2024-12-31 23:45", freq="15min")

# ── VDEW SEASON ASSIGNMENT ────────────────────────────────
def get_season(dt):
    m, d = dt.month, dt.day
    if (m == 11) or (m == 12) or (m == 1) or (m == 2) or (m == 3 and d <= 20):
        return "winter"
    elif (m == 5 and d >= 15) or (m in [6, 7, 8]) or (m == 9 and d <= 14):
        return "sommer"
    else:
        return "trans"

# ── DAY TYPE ASSIGNMENT (Mon-Fri=Werktag, Sat, Sun) ───────
def get_daytype(dt):
    wd = dt.weekday()  # 0=Mon, 5=Sat, 6=Sun
    if wd == 5:   return "sa"
    elif wd == 6: return "so"
    else:         return "wt"

# ── MAP EACH TIMESTAMP TO ITS PROFILE COLUMN ─────────────
profile_values = []
for ts in timestamps:
    season   = get_season(ts)
    daytype  = get_daytype(ts)
    col      = f"{season}_{daytype}"
    slot_idx = ((ts.hour * 60 + ts.minute) // 15 - 1) % 96
    val      = df_profile.loc[slot_idx, col]
    profile_values.append(val)

# ── ASSEMBLE FINAL DATAFRAME ──────────────────────────────
df_out = pd.DataFrame({
    "time":           timestamps,
    "season":         [get_season(ts)  for ts in timestamps],
    "day_type":       [get_daytype(ts) for ts in timestamps],
    "load_w_per_kwh": profile_values
})

# ── SCALE TO TYPICAL GERMAN HOUSEHOLD (3500 kWh/year) ────
ANNUAL_KWH = 3500
df_out["load_w"] = df_out["load_w_per_kwh"] * (ANNUAL_KWH / 1000)

# ── CHECK ─────────────────────────────────────────────────
print("\nShape:", df_out.shape)
print("\nNaN count:\n", df_out.isna().sum().to_string())
print("\nFirst 3 rows:\n", df_out.head(3).to_string())
print("\nLoad Stats (W):\n", df_out["load_w"].describe().round(2))
print("\nSeason distribution:\n", df_out["season"].value_counts())
print("\nDay type distribution:\n", df_out["day_type"].value_counts())

# ── EXPORT ────────────────────────────────────────────────
df_out.to_csv(clean_folder + "residential_load_2024_clean.csv", index=False)
print("\n✅ Residential Load — clean and saved!")