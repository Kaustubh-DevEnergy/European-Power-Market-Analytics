import pandas as pd
import os

# ── FOLDER PATHS ─────────────────────────────────────────
clean_folder = r"C:\Users\kaust\Utility_Project\Data\Clean_data" + "\\"

# ── LOAD ALL CLEAN FILES ──────────────────────────────────
df_weather  = pd.read_csv(clean_folder + "weather_2024_clean.csv",  parse_dates=["time"])
df_industry = pd.read_csv(clean_folder + "industry_load_2024_clean.csv", parse_dates=["time"])
df_resid    = pd.read_csv(clean_folder + "residential_load_2024_clean.csv", parse_dates=["time"])
df_da       = pd.read_csv(clean_folder + "da_prices_2024_clean.csv", parse_dates=["Start date"])
df_bal      = pd.read_csv(clean_folder + "balancing_energy_2024_clean.csv", parse_dates=["start_date"])

# ── FIX DST DUPLICATES IN ALL FILES ──────────────────────
for df, col, name in [
    (df_bal, "start_date", "balancing"),
    (df_da,  "Start date", "da_prices"),
    (df_weather, "time",   "weather"),
]:
    dupes = df[col].duplicated().sum()
    if dupes > 0:
        print(f"⚠️  Dropping {dupes} DST duplicates in {name}")
        df.drop_duplicates(subset=col, keep="first", inplace=True)
        df.reset_index(drop=True, inplace=True)

# ── RENAME TIME COLUMNS TO UNIFIED "time" ────────────────
df_da.rename(columns={"Start date": "time"}, inplace=True)
df_bal.rename(columns={"start_date": "time"}, inplace=True)

# ── SLIM DOWN COLUMNS ─────────────────────────────────────
df_da = df_da[["time",
               "Germany/Luxembourg [€/MWh] Calculated resolutions",
               "∅ DE/LU neighbours [€/MWh] Calculated resolutions"]].copy()
df_da.rename(columns={
    "Germany/Luxembourg [€/MWh] Calculated resolutions": "da_price_de_eur_mwh",
    "∅ DE/LU neighbours [€/MWh] Calculated resolutions": "da_price_neighbours_eur_mwh"
}, inplace=True)

df_bal = df_bal[["time", "volume_up_mwh", "volume_down_mwh", "price_eur_mwh"]].copy()
df_bal.rename(columns={"price_eur_mwh": "balancing_price_eur_mwh"}, inplace=True)

lg_cols = [c for c in df_industry.columns if c.startswith("lg_")]
df_industry = df_industry[["time", "total_load_kw"] + lg_cols].copy()

df_resid = df_resid[["time", "season", "day_type", "load_w_per_kwh", "load_w"]].copy()
df_resid.rename(columns={"load_w": "residential_load_w"}, inplace=True)

# ── MASTER 15-MIN INDEX ───────────────────────────────────
master = pd.DataFrame({
    "time": pd.date_range("2024-01-01 00:00", "2024-12-31 23:45", freq="15min")
})
print(f"Master index: {len(master)} rows")

# ── MERGE ─────────────────────────────────────────────────
master = master.merge(df_bal,      on="time", how="left")
master = master.merge(df_industry, on="time", how="left")
master = master.merge(df_resid,    on="time", how="left")
master = master.merge(df_weather,  on="time", how="left")
master = master.merge(df_da,       on="time", how="left")

# ── FFILL ALL HOURLY + DST GAP COLUMNS ───────────────────
ffill_cols = ["ghi_w_m2", "direct_radiation_w_m2", "temperature_c",
              "da_price_de_eur_mwh", "da_price_neighbours_eur_mwh",
              "volume_up_mwh", "volume_down_mwh", "balancing_price_eur_mwh"]
master[ffill_cols] = master[ffill_cols].ffill()

# ── BFILL 00:00 SLOT FOR INDUSTRY + RESIDENTIAL ──────────
industry_res_cols = (["total_load_kw"] + lg_cols +
                     ["season", "day_type", "load_w_per_kwh", "residential_load_w"])
master[industry_res_cols] = master[industry_res_cols].bfill()

# ── ADD FEATURE COLUMNS ───────────────────────────────────
master["hour"]       = master["time"].dt.hour
master["month"]      = master["time"].dt.month
master["dayofweek"]  = master["time"].dt.dayofweek
master["is_weekend"] = master["dayofweek"].isin([5, 6]).astype(int)

# ── FINAL CHECK ───────────────────────────────────────────
print("\nFinal shape:", master.shape)
nan_cols = master.isna().sum()
nan_cols = nan_cols[nan_cols > 0]
print("\nNaN count:", "None ✅" if len(nan_cols) == 0 else f"\n{nan_cols.to_string()}")
print("\nFirst 3 rows:\n", master[["time", "total_load_kw", "residential_load_w",
                                    "da_price_de_eur_mwh", "balancing_price_eur_mwh",
                                    "temperature_c"]].head(3).to_string())

# ── EXPORT ────────────────────────────────────────────────
master.to_csv(clean_folder + "master_2024.csv", index=False)
print("\n✅ Master dataframe — merged and saved!")