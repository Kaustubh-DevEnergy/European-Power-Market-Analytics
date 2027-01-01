# ═══════════════════════════════════════════════════════════════════════════════
#  Utility-Scale Hybrid Solar + BESS Optimizer
#  Front-of-Meter | MW/MWh | FCR + aFRR + DA Arbitrage
#  Real 2024: EPEX DA prices + aFRR balancing prices + Northern Bavaria solar data
#  Author: Kaustubh Jagtap | TH Ingolstadt
#  v4 — strict walk-forward, seasonal thresholds, clean UI
# ═══════════════════════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import pyomo.environ as pyo
from pyomo.opt import SolverFactory
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Solar + BESS Optimizer",
    page_icon="🔋",
    layout="wide"
)

st.title("🔋 Utility-Scale Solar + BESS Optimizer")
st.markdown(
    "**Front-of-Meter MILP** · FCR · aFRR (capacity + energy) · DA Arbitrage · Solar Synergy  \n"
    "Real 2024 EPEX DA prices + aFRR balancing prices + Kolitzheim solar irradiance · Pyomo / HiGHS"
)
st.divider()

# ─── FILE PATHS ───────────────────────────────────────────────────────────────
DA_PATH        = r"C:\Users\kaust\Utility_Project\Data\Clean_data\master_2024.csv"
BALANCING_PATH = r"C:\Users\kaust\Utility_Project\Data\Raw_data\balancing_energy_2024.csv"
WEATHER_PATH   = r"C:\Users\kaust\Utility_Project\Data\Raw_data\weather_2024.csv"


# ─── DATA LOADERS ─────────────────────────────────────────────────────────────
@st.cache_data
def load_da(path):
    df = pd.read_csv(path, parse_dates=["time"]).set_index("time")
    df = df[~df.index.duplicated(keep="first")]
    df["cw"] = df.index.isocalendar().week.astype(int)
    return df


@st.cache_data
def load_balancing(path):
    try:
        df = pd.read_csv(path, sep=";", thousands=",")
        df.columns = ["start", "end", "vol_up", "vol_dn", "afrr_price"]
        df["time"] = pd.to_datetime(df["start"], format="%b %d, %Y %I:%M %p", errors="coerce")
        if df["time"].isna().all():
            df["time"] = pd.to_datetime(df["start"], errors="coerce")
        df = df.dropna(subset=["time"])
        df["afrr_price"] = pd.to_numeric(df["afrr_price"], errors="coerce").fillna(75.0)
        df = df.set_index("time")[["afrr_price"]].groupby(level=0).mean()
        return df.sort_index()
    except Exception:
        return None


@st.cache_data
def load_weather(path):
    try:
        df = pd.read_csv(path, comment="#", skiprows=3)
        df.columns = [c.strip().lower() for c in df.columns]
        time_col = [c for c in df.columns if "time" in c or "date" in c]
        ghi_col  = [c for c in df.columns if "ghi" in c or "shortwave" in c
                    or "radiation" in c or "direct" in c]
        if not time_col:
            return None
        df["time"] = pd.to_datetime(df[time_col[0]], errors="coerce")
        df = df.dropna(subset=["time"])
        df["ghi"] = pd.to_numeric(df[ghi_col[0]], errors="coerce").fillna(0) if ghi_col else 0.0
        return df.set_index("time")[["ghi"]].groupby(level=0).mean().sort_index()
    except Exception:
        return None


def solar_from_weather(weather_df, solar_mw, timestamps):
    if weather_df is not None:
        ghi = weather_df["ghi"].reindex(timestamps, method="nearest", tolerance="1H").fillna(0)
    else:
        ghi = pd.Series(0.0, index=timestamps)
        for ts in timestamps:
            doy  = ts.dayofyear
            hour = ts.hour + ts.minute / 60
            decl = 23.45 * np.sin(np.radians(360 / 365 * (doy - 81)))
            ha   = (hour - 12) * 15
            lat  = 49.95
            cos_z = (np.sin(np.radians(lat)) * np.sin(np.radians(decl)) +
                     np.cos(np.radians(lat)) * np.cos(np.radians(decl)) *
                     np.cos(np.radians(ha)))
            ghi[ts] = max(0, 900 * cos_z)
    return np.clip((ghi.values / 1000.0) * solar_mw * 0.9, 0, solar_mw)


def build_master(da_df, balancing_df, weather_df, solar_mw):
    df = da_df[["da_price_de_eur_mwh", "cw"]].copy()
    df = df[~df.index.duplicated(keep="first")]
    if balancing_df is not None:
        bal = balancing_df["afrr_price"].reindex(
            df.index, method="nearest", tolerance="20min").fillna(75.0)
        df["afrr_price"] = bal.values
    else:
        np.random.seed(42)
        df["afrr_price"] = df["da_price_de_eur_mwh"] + np.random.normal(20, 30, len(df))
    df["solar_mw"] = solar_from_weather(weather_df, solar_mw, df.index)
    return df


# ─── MILP ─────────────────────────────────────────────────────────────────────
def run_milp(T, dt, da_prices, afrr_prices, solar_gen,
             bess_cap, bess_pwr, P_AVAIL, eta_ch, eta_dis,
             fcr_soc_lo, fcr_soc_hi, soc_init, degrad_cost,
             fcr_mw, fcr_fee, afrr_mw, afrr_cap_fee,
             afrr_energy_frac, afrr_thresh):
    m   = pyo.ConcreteModel()
    m.T = pyo.Set(initialize=range(T))
    m.da    = pyo.Param(m.T, initialize={t: float(da_prices[t])   for t in range(T)})
    m.afrr  = pyo.Param(m.T, initialize={t: float(afrr_prices[t]) for t in range(T)})
    m.solar = pyo.Param(m.T, initialize={t: float(solar_gen[t])   for t in range(T)})
    m.P_ch  = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0, P_AVAIL))
    m.P_dis = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0, P_AVAIL))
    m.SoC   = pyo.Var(m.T, domain=pyo.NonNegativeReals,
                      bounds=(fcr_soc_lo * bess_cap, fcr_soc_hi * bess_cap))
    m.u     = pyo.Var(m.T, domain=pyo.Binary)

    afrr_act = np.array([
        1 if abs(afrr_prices[t] - da_prices[t]) > afrr_thresh else 0
        for t in range(T)], dtype=float)

    def obj_rule(m):
        da_arb   = sum(m.da[t] * (m.P_dis[t] - m.P_ch[t]) * dt / 1000 for t in m.T)
        afrr_e   = sum(afrr_act[t] * m.afrr[t] * (m.P_dis[t] + m.P_ch[t])
                       * dt / 1000 * afrr_energy_frac for t in m.T)
        cap_rev  = fcr_fee * fcr_mw + afrr_cap_fee * afrr_mw
        sol_bon  = sum(max(0.0, -m.da[t]) * m.P_ch[t] * dt / 1000 for t in m.T)
        degrad   = sum(degrad_cost * (m.P_ch[t] + m.P_dis[t]) * dt / 1000 for t in m.T)
        return da_arb + afrr_e + cap_rev + sol_bon - degrad

    m.obj       = pyo.Objective(rule=obj_rule, sense=pyo.maximize)
    m.init_soc  = pyo.Constraint(expr=m.SoC[0]   == soc_init * bess_cap)
    m.final_soc = pyo.Constraint(expr=m.SoC[T-1] == soc_init * bess_cap)

    def soc_dyn(m, t):
        if t == 0:
            return pyo.Constraint.Skip
        return (m.SoC[t] == m.SoC[t-1]
                + eta_ch * m.P_ch[t-1] * dt
                - m.P_dis[t-1] * dt / eta_dis)
    m.soc_dyn = pyo.Constraint(m.T, rule=soc_dyn)

    def ch_bin(m, t):  return m.P_ch[t]  <= bess_pwr * m.u[t]
    def dis_bin(m, t): return m.P_dis[t] <= bess_pwr * (1 - m.u[t])
    m.ch_bin  = pyo.Constraint(m.T, rule=ch_bin)
    m.dis_bin = pyo.Constraint(m.T, rule=dis_bin)

    res   = SolverFactory("highs").solve(m, tee=False)
    P_ch  = np.array([pyo.value(m.P_ch[t])  for t in range(T)])
    P_dis = np.array([pyo.value(m.P_dis[t]) for t in range(T)])
    SoC   = np.array([pyo.value(m.SoC[t])   for t in range(T)])
    return P_ch, P_dis, SoC, str(res.solver.termination_condition), afrr_act


# ─── REVENUE ──────────────────────────────────────────────────────────────────
def calc_revenue(da_prices, afrr_prices, P_ch, P_dis, afrr_act,
                 dt, degrad_cost, fcr_mw, fcr_fee,
                 afrr_mw, afrr_cap_fee, afrr_energy_frac):
    T = len(da_prices)
    da_rev       = float(sum(da_prices[t] * (P_dis[t] - P_ch[t]) * dt / 1000 for t in range(T)))
    afrr_e_rev   = float(sum(afrr_act[t] * afrr_prices[t] * (P_dis[t] + P_ch[t])
                             * dt / 1000 * afrr_energy_frac for t in range(T)))
    fcr_cap_rev  = fcr_fee * fcr_mw
    afrr_cap_rev = afrr_cap_fee * afrr_mw
    solar_bonus  = float(sum(max(0, -da_prices[t]) * P_ch[t] * dt / 1000 for t in range(T)))
    degrad       = float(sum(degrad_cost * (P_ch[t] + P_dis[t]) * dt / 1000 for t in range(T)))
    net          = da_rev + afrr_e_rev + fcr_cap_rev + afrr_cap_rev + solar_bonus - degrad
    neg_charged  = float(sum(P_ch[t] * dt / 1000 for t in range(T) if da_prices[t] < 0))
    return {
        "da_rev": da_rev, "afrr_e_rev": afrr_e_rev,
        "fcr_cap_rev": fcr_cap_rev, "afrr_cap_rev": afrr_cap_rev,
        "solar_bonus": solar_bonus, "degrad": degrad,
        "net": net, "neg_charged_mwh": neg_charged
    }


# ─── XGBOOST FEATURES ─────────────────────────────────────────────────────────
def build_features(series, col):
    f = pd.DataFrame(index=series.index)
    for lag in [1, 2, 4, 8, 12, 96, 192, 336, 672]:
        f[f"lag_{lag}"] = series[col].shift(lag)
    f["roll_mean_4"]  = series[col].shift(1).rolling(4).mean()
    f["roll_std_4"]   = series[col].shift(1).rolling(4).std()
    f["roll_mean_96"] = series[col].shift(1).rolling(96).mean()
    f["hour"]         = series.index.hour
    f["minute"]       = series.index.minute / 60
    f["dow"]          = series.index.dayofweek
    f["week"]         = series.index.isocalendar().week.astype(int)
    f["sin_h"]        = np.sin(2 * np.pi * series.index.hour / 24)
    f["cos_h"]        = np.cos(2 * np.pi * series.index.hour / 24)
    f["sin_dow"]      = np.sin(2 * np.pi * series.index.dayofweek / 7)
    f["cos_dow"]      = np.cos(2 * np.pi * series.index.dayofweek / 7)
    f["target"]       = series[col].values
    return f.dropna()


@st.cache_resource(show_spinner=False)
def train_price_model(data_hash, train_series):
    feat = build_features(train_series, "da_price_de_eur_mwh")
    X, y = feat.drop(columns="target"), feat["target"]
    model = XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbosity=0)
    model.fit(X, y)
    return model, list(X.columns)


def rolling_forecast(df_all, df_week, model, feat_cols):
    """Strict walk-forward — no look-ahead. Fallback = historical mean."""
    col, preds = "da_price_de_eur_mwh", []
    for ts in df_week.index:
        pos   = df_all.index.get_loc(ts)
        start = max(0, pos - 1000)
        local = df_all[[col]].iloc[start:pos]
        feat  = build_features(local, col)
        if len(feat) == 0:
            preds.append(float(df_all[col].iloc[:pos].mean()))
            continue
        row = feat.drop(columns="target").iloc[[-1]][feat_cols]
        preds.append(float(model.predict(row)[0]))
    return np.array(preds)


def greedy_dispatch(pred_prices, bess_cap, P_AVAIL,
                    eta_ch, eta_dis, fcr_soc_lo, fcr_soc_hi, soc_init, dt,
                    p25, p75):
    """Rule-based dispatcher using seasonally calibrated price thresholds."""
    T    = len(pred_prices)
    SoC  = np.zeros(T); SoC[0] = soc_init * bess_cap
    P_ch = np.zeros(T); P_dis  = np.zeros(T)
    smin = fcr_soc_lo * bess_cap
    smax = fcr_soc_hi * bess_cap
    for t in range(T - 1):
        soc, p = SoC[t], pred_prices[t]
        if p <= 0 and soc < smax - P_AVAIL * eta_ch * dt:
            ch = min(P_AVAIL, (smax - soc) / (eta_ch * dt))
            P_ch[t] = ch; SoC[t+1] = soc + ch * eta_ch * dt
        elif p < p25 and soc < smax - P_AVAIL * eta_ch * dt:
            ch = min(P_AVAIL, (smax - soc) / (eta_ch * dt))
            P_ch[t] = ch; SoC[t+1] = soc + ch * eta_ch * dt
        elif p > p75 and soc > smin + P_AVAIL * dt / eta_dis:
            dis = min(P_AVAIL, (soc - smin) / (dt / eta_dis))
            P_dis[t] = dis; SoC[t+1] = soc - dis * dt / eta_dis
        else:
            SoC[t+1] = soc
        SoC[t+1] = np.clip(SoC[t+1], smin, smax)
    return P_ch, P_dis, SoC


def seasonal_thresholds(df_train, window_weeks=4):
    """
    Compute p25/p75 from recent training weeks only.
    Avoids winter price bias when dispatching in spring/summer.
    """
    slots  = window_weeks * 672
    recent = df_train["da_price_de_eur_mwh"].values[-min(slots, len(df_train)):]
    return float(np.percentile(recent, 25)), float(np.percentile(recent, 75))


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ System Parameters")

    st.subheader("📅 Study Week")
    cw = st.slider("Calendar Week (2024)", 2, 52, 21)

    st.subheader("🔋 Battery (BESS)")
    bess_cap = st.slider("Capacity (MWh)",      5, 100, 35, step=5)
    bess_pwr = st.slider("Max Power (MW)",       2,  50, 17, step=1)
    eta_ch   = st.slider("Charge Efficiency (%)",     85, 99, 95) / 100
    eta_dis  = st.slider("Discharge Efficiency (%)",  85, 99, 95) / 100
    soc_init = st.slider("Initial State of Charge (%)", 20, 80, 50) / 100

    st.subheader("🌞 Solar Farm (Kolitzheim)")
    solar_mw = st.slider("Installed Capacity (MWp)", 0, 200, 96, step=4)

    st.subheader("📡 FCR (Frequency Containment Reserve)")
    fcr_mw     = st.slider("Prequalified Power (MW)",          0,  10,    2, step=1)
    fcr_fee    = st.slider("Weekly Capacity Fee (€/MW/week)", 1000, 20000, 8000, step=500)
    fcr_soc_lo = st.slider("SoC Lower Bound (%)",    20, 45, 40) / 100
    fcr_soc_hi = st.slider("SoC Upper Bound (%)",    55, 80, 60) / 100

    st.subheader("📡 aFRR (Automatic Frequency Restoration Reserve)")
    afrr_mw          = st.slider("Prequalified Power (MW)",          0,  15,    3, step=1)
    afrr_cap_fee      = st.slider("Weekly Capacity Fee (€/MW/week)", 500, 10000, 5000, step=250)
    afrr_energy_frac  = st.slider("Energy Payment Share (%)",          5,  50,   20) / 100
    afrr_thresh       = st.slider("Activation Threshold (€/MWh)",      5,  50,   20)

    st.subheader("💶 Cost Parameters")
    degrad_cost   = st.slider("Degradation Cost (€/MWh throughput)", 1, 20, 5) / 1000
    threshold_wks = st.slider(
        "Threshold Calibration Window (weeks)", 1, 8, 4,
        help="Number of recent training weeks used to compute the greedy charge/discharge thresholds. "
             "4 weeks is recommended for seasonal accuracy.")

    run_btn = st.button("▶ Run Optimization", type="primary", use_container_width=True)


# ─── LOAD DATA ────────────────────────────────────────────────────────────────
try:
    da_df = load_da(DA_PATH)
except Exception as e:
    st.error(f"❌ Could not load DA price data: {e}"); st.stop()

bal_df  = load_balancing(BALANCING_PATH)
wea_df  = load_weather(WEATHER_PATH)
master  = build_master(da_df, bal_df, wea_df, solar_mw)

df_week  = master[master["cw"] == cw].copy()
df_train = master[master["cw"] <  cw].copy()

if len(df_week) == 0:
    st.warning(f"No data found for CW {cw}."); st.stop()
if len(df_train) < 672:
    st.warning("At least CW 2 is required (needs one prior week for model training)."); st.stop()

T           = len(df_week)
dt          = 0.25   # 15-min slots → hours
da_prices   = df_week["da_price_de_eur_mwh"].values.astype(float)
afrr_prices = df_week["afrr_price"].values.astype(float)
solar_gen   = df_week["solar_mw"].values.astype(float)
P_AVAIL     = max(0.1, bess_pwr - fcr_mw - afrr_mw)
neg_slots   = int((da_prices < 0).sum())

# ─── HEADER METRICS ───────────────────────────────────────────────────────────
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("📅 Study Period",
    f"CW {cw}  ({df_week.index[0].strftime('%d %b')} – {df_week.index[-1].strftime('%d %b %Y')})")
c2.metric("⚡ DA Price Range",   f"{da_prices.min():.0f} – {da_prices.max():.0f} €/MWh")
c3.metric("🌞 Solar Peak",       f"{solar_gen.max():.0f} MW")
c4.metric("🔴 Negative-Price Slots", f"{neg_slots}  ({neg_slots/T*100:.0f}%)")
c5.metric("📡 Avg. aFRR Price",  f"{afrr_prices.mean():.0f} €/MWh")
c6.metric("🔋 Available BESS Power", f"{P_AVAIL:.1f} MW")
st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
#  OPTIMIZATION RUN
# ═══════════════════════════════════════════════════════════════════════════════
if run_btn:
    if P_AVAIL <= 0:
        st.error("❌ FCR + aFRR reserve commitments exceed total battery power capacity."); st.stop()

    # ── 1. MILP ───────────────────────────────────────────────────────────────
    with st.spinner("⚙️ [1/3] Solving MILP with perfect foresight..."):
        P_ch_opt, P_dis_opt, SoC_opt, status, afrr_act = run_milp(
            T, dt, da_prices, afrr_prices, solar_gen,
            bess_cap, bess_pwr, P_AVAIL, eta_ch, eta_dis,
            fcr_soc_lo, fcr_soc_hi, soc_init, degrad_cost,
            fcr_mw, fcr_fee, afrr_mw, afrr_cap_fee,
            afrr_energy_frac, afrr_thresh)
    rev_opt = calc_revenue(
        da_prices, afrr_prices, P_ch_opt, P_dis_opt, afrr_act,
        dt, degrad_cost, fcr_mw, fcr_fee, afrr_mw, afrr_cap_fee, afrr_energy_frac)
    st.success(f"✅ [1/3] MILP solved — {status}")

    # ── 2. XGBOOST ────────────────────────────────────────────────────────────
    dhash = f"cw{cw}_{len(df_train)}"
    with st.spinner(f"🤖 [2/3] Training XGBoost price forecaster (CW 1 – {cw-1})..."):
        model_p, feat_cols = train_price_model(dhash, df_train[["da_price_de_eur_mwh"]])
    st.success(f"✅ [2/3] XGBoost trained on {cw-1} calendar weeks")

    # ── 3. GREEDY DISPATCH ────────────────────────────────────────────────────
    p25, p75 = seasonal_thresholds(df_train, window_weeks=threshold_wks)

    with st.spinner(f"🔮 [3/3] Walk-forward price forecast + greedy dispatch for CW {cw}..."):
        pred_prices = rolling_forecast(master, df_week, model_p, feat_cols)

    P_ch_fc, P_dis_fc, SoC_fc = greedy_dispatch(
        pred_prices, bess_cap, P_AVAIL,
        eta_ch, eta_dis, fcr_soc_lo, fcr_soc_hi, soc_init, dt,
        p25=p25, p75=p75)

    rev_fc = calc_revenue(
        da_prices, afrr_prices, P_ch_fc, P_dis_fc, afrr_act,
        dt, degrad_cost, fcr_mw, fcr_fee, afrr_mw, afrr_cap_fee, afrr_energy_frac)
    st.success("✅ [3/3] Optimization complete.")

    # ── FORECAST METRICS ──────────────────────────────────────────────────────
    mae  = mean_absolute_error(da_prices, pred_prices)
    rmse = np.sqrt(mean_squared_error(da_prices, pred_prices))
    mape = np.mean(np.abs((da_prices - pred_prices) / (np.abs(da_prices) + 1e-6))) * 100
    eff  = (rev_fc["net"] / rev_opt["net"] * 100) if rev_opt["net"] > 0 else 0.0

    # ─── RESULTS HEADER ───────────────────────────────────────────────────────
    st.divider()
    st.subheader(f"📊 Results — CW {cw} | {bess_cap} MWh / {bess_pwr} MW + {solar_mw} MWp Solar")

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### 🎯 MILP — Perfect Foresight (Upper Bound)")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Net Revenue",     f"€{rev_opt['net']/1000:,.1f}k",
                                     f"€{rev_opt['net']*52/1000:,.0f}k/yr")
        k2.metric("DA Arbitrage",    f"€{rev_opt['da_rev']/1000:,.1f}k")
        k3.metric("aFRR Total",      f"€{(rev_opt['afrr_cap_rev']+rev_opt['afrr_e_rev'])/1000:,.1f}k",
                                     "cap + energy")
        k4.metric("FCR Capacity",    f"€{rev_opt['fcr_cap_rev']/1000:,.1f}k")
        k5.metric("Solar Synergy",   f"€{rev_opt['solar_bonus']/1000:,.1f}k",
                                     f"{rev_opt['neg_charged_mwh']:.1f} MWh @ neg. price")

    with col_r:
        st.markdown("#### 🔮 Greedy — XGBoost Walk-Forward (Realistic)")
        k6, k7, k8, k9, k10 = st.columns(5)
        k6.metric("Net Revenue",         f"€{rev_fc['net']/1000:,.1f}k",
                                         f"{eff:.0f}% of optimum")
        k7.metric("DA Arbitrage",        f"€{rev_fc['da_rev']/1000:,.1f}k",
                                         f"{rev_fc['da_rev']-rev_opt['da_rev']:+.0f} €")
        k8.metric("aFRR Total",          f"€{(rev_fc['afrr_cap_rev']+rev_fc['afrr_e_rev'])/1000:,.1f}k")
        k9.metric("Forecast Error (MAE)",f"{mae:.1f} €/MWh")
        k10.metric("Information Gap",    f"€{(rev_opt['net']-rev_fc['net'])/1000:,.1f}k/wk",
                                         f"€{(rev_opt['net']-rev_fc['net'])*52/1000:,.0f}k/yr")

    st.info(
        f"📊 **Dispatch thresholds** (last {threshold_wks} training weeks): "
        f"Charge when DA price < **{p25:.0f} €/MWh** · "
        f"Discharge when DA price > **{p75:.0f} €/MWh** · "
        f"Spread = **{p75 - p25:.0f} €/MWh**"
    )
    st.divider()

    times = df_week.index

    tab1, tab2, tab3, tab4 = st.tabs([
        "⚡ Dispatch & Prices",
        "🔋 State of Charge",
        "🔮 Price Forecast",
        "💰 Revenue Breakdown",
    ])

    # ── TAB 1: Dispatch ────────────────────────────────────────────────────────
    with tab1:
        fig1 = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            subplot_titles=(
                "MILP — Perfect Foresight (Upper Bound)",
                f"Greedy — XGBoost Walk-Forward  |  Charge < {p25:.0f} €/MWh  ·  Discharge > {p75:.0f} €/MWh"),
            vertical_spacing=0.12,
            specs=[[{"secondary_y": True}], [{"secondary_y": True}]]
        )

        for row, pch, pdis, show_legend in [
            (1, P_ch_opt, P_dis_opt, True),
            (2, P_ch_fc,  P_dis_fc,  False)
        ]:
            # Charging — blue fill below zero line
            fig1.add_trace(go.Scatter(
                x=times, y=-pch,
                name="Charging (MW)",
                mode="lines", line=dict(color="#3498db", width=0),
                fill="tozeroy", fillcolor="rgba(52,152,219,0.45)",
                showlegend=show_legend),
                row=row, col=1, secondary_y=False)

            # Discharging — red fill above zero line
            fig1.add_trace(go.Scatter(
                x=times, y=pdis,
                name="Discharging (MW)",
                mode="lines", line=dict(color="#e74c3c", width=0),
                fill="tozeroy", fillcolor="rgba(231,76,60,0.45)",
                showlegend=show_legend),
                row=row, col=1, secondary_y=False)

            # Solar generation — yellow line
            fig1.add_trace(go.Scatter(
                x=times, y=solar_gen,
                name="Solar Generation (MW)",
                line=dict(color="#f1c40f", width=2),
                showlegend=show_legend),
                row=row, col=1, secondary_y=False)

            # DA Price — dotted white, right axis
            fig1.add_trace(go.Scatter(
                x=times, y=da_prices,
                name="DA Price (€/MWh)",
                line=dict(color="white", width=1.5, dash="dot"),
                showlegend=show_legend),
                row=row, col=1, secondary_y=True)

        # Threshold annotations on greedy panel
        for y_val, color, label in [
            (p25, "#3498db", f"Charge threshold  {p25:.0f} €/MWh"),
            (p75, "#e74c3c", f"Discharge threshold  {p75:.0f} €/MWh"),
        ]:
            fig1.add_trace(go.Scatter(
                x=[times[0], times[-1]], y=[y_val, y_val],
                mode="lines",
                line=dict(color=color, width=1.2, dash="dash"),
                name=label, showlegend=True),
                row=2, col=1, secondary_y=True)

        mw_range = [-(bess_pwr + 2), max(solar_mw, bess_pwr) + 10]
        for r in [1, 2]:
            fig1.update_yaxes(
                title_text="MW  (charge ↓  /  discharge + solar ↑)",
                range=mw_range, secondary_y=False, row=r, col=1)
            fig1.update_yaxes(
                title_text="DA Price (€/MWh)",
                secondary_y=True, showgrid=False, row=r, col=1)

        fig1.update_layout(
            height=680,
            legend=dict(orientation="h", y=1.06),
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=80)
        )
        st.plotly_chart(fig1, use_container_width=True)
        st.caption(
            f"Solar yield: {solar_gen.sum()*dt:.0f} MWh · "
            f"Negative-price slots: {neg_slots} ({neg_slots/T*100:.0f}%) · "
            f"Left axis = BESS power (MW) · Right axis = DA price (€/MWh)"
        )

    # ── TAB 2: State of Charge ─────────────────────────────────────────────────
    with tab2:
        fig2 = go.Figure()
        fig2.add_hrect(
            y0=fcr_soc_lo * 100, y1=fcr_soc_hi * 100,
            fillcolor="rgba(255,165,0,0.08)", line_width=0,
            annotation_text="FCR Prequalification Band",
            annotation_position="top left",
            annotation_font_color="orange")
        fig2.add_trace(go.Scatter(
            x=times, y=SoC_opt / bess_cap * 100,
            name="MILP (Perfect Foresight)",
            line=dict(width=2, color="#2ecc71"),
            fill="tozeroy", fillcolor="rgba(46,204,113,0.1)"))
        fig2.add_trace(go.Scatter(
            x=times, y=SoC_fc / bess_cap * 100,
            name="Greedy (Walk-Forward)",
            line=dict(width=2, color="#f39c12", dash="dash")))
        fig2.add_hline(y=fcr_soc_lo * 100, line_dash="dot", line_color="orange",
                       annotation_text=f"Lower bound {fcr_soc_lo*100:.0f}%",
                       annotation_position="bottom right")
        fig2.add_hline(y=fcr_soc_hi * 100, line_dash="dot", line_color="orange",
                       annotation_text=f"Upper bound {fcr_soc_hi*100:.0f}%",
                       annotation_position="top right")
        fig2.update_layout(
            title=f"Battery State of Charge — CW {cw}",
            height=450,
            yaxis=dict(range=[0, 105], title="State of Charge (%)"),
            legend=dict(orientation="h", y=1.05))
        st.plotly_chart(fig2, use_container_width=True)

        sa1, sa2, sa3 = st.columns(3)
        sa1.metric("FCR Reserved Capacity",
                   f"{(fcr_soc_hi - fcr_soc_lo) * bess_cap:.0f} MWh",
                   f"{(fcr_soc_hi - fcr_soc_lo)*100:.0f}% of total")
        sa2.metric("MILP SoC Std. Dev.",
                   f"{(SoC_opt/bess_cap*100).std():.1f}%",
                   "Higher = more active cycling")
        sa3.metric("Greedy SoC Std. Dev.",
                   f"{(SoC_fc/bess_cap*100).std():.1f}%",
                   "Compare with MILP above")
        st.info(
            f"⚠️ **BNetzA FCR Prequalification:** The BESS state of charge must remain "
            f"within the orange band at all times. "
            f"**{(fcr_soc_hi-fcr_soc_lo)*bess_cap:.0f} MWh** out of {bess_cap} MWh "
            f"is reserved for frequency regulation service."
        )

    # ── TAB 3: Price Forecast ──────────────────────────────────────────────────
    with tab3:
        fm1, fm2, fm3, fm4 = st.columns(4)
        fm1.metric("MAE",  f"{mae:.1f} €/MWh")
        fm2.metric("RMSE", f"{rmse:.1f} €/MWh")
        fm3.metric("MAPE", f"{mape:.1f}%")
        fm4.metric("Greedy Efficiency", f"{eff:.0f}% of MILP",
                   "Revenue captured vs perfect foresight")

        fig3 = go.Figure()
        # Error band
        fig3.add_trace(go.Scatter(
            x=np.concatenate([times, times[::-1]]),
            y=np.concatenate([pred_prices + mae, (pred_prices - mae)[::-1]]),
            fill="toself", fillcolor="rgba(231,76,60,0.1)",
            line=dict(color="rgba(255,255,255,0)"),
            name="±MAE Confidence Band"))
        fig3.add_trace(go.Scatter(
            x=times, y=da_prices,
            name="Actual DA Price",
            line=dict(color="#3498db", width=2)))
        fig3.add_trace(go.Scatter(
            x=times, y=pred_prices,
            name="XGBoost Forecast (Walk-Forward)",
            line=dict(color="#e74c3c", width=1.5, dash="dash")))
        # Threshold reference lines
        fig3.add_hline(y=0,   line_dash="dot", line_color="gray",
                       annotation_text="0 €/MWh")
        fig3.add_hline(y=p25, line_dash="dash", line_color="rgba(52,152,219,0.7)",
                       annotation_text=f"Charge threshold  {p25:.0f} €/MWh",
                       annotation_position="bottom right")
        fig3.add_hline(y=p75, line_dash="dash", line_color="rgba(231,76,60,0.7)",
                       annotation_text=f"Discharge threshold  {p75:.0f} €/MWh",
                       annotation_position="top right")
        fig3.update_layout(
            title=f"DA Price Forecast vs Actual — CW {cw}  |  Model trained on CW 1–{cw-1}",
            height=430,
            legend=dict(orientation="h", y=1.05))
        fig3.update_yaxes(title="DA Price (€/MWh)")
        st.plotly_chart(fig3, use_container_width=True)

        # Forecast error histogram
        fig_err = go.Figure(go.Histogram(
            x=pred_prices - da_prices,
            nbinsx=40,
            marker_color="#e74c3c",
            opacity=0.8,
            name="Forecast Error"))
        fig_err.add_vline(x=0, line_dash="dash", line_color="white",
                          annotation_text="Zero error")
        fig_err.update_layout(
            title="Forecast Error Distribution",
            height=280,
            xaxis_title="Error (€/MWh)",
            yaxis_title="Count")
        st.plotly_chart(fig_err, use_container_width=True)
        st.caption(
            f"Walk-forward forecast: each slot predicted using only data available before that timestamp. "
            f"No look-ahead bias. Training set: CW 1–{cw-1} ({len(df_train)} observations)."
        )

    # ── TAB 4: Revenue Breakdown ───────────────────────────────────────────────
    with tab4:
        labels = ["DA Arbitrage", "aFRR Energy", "aFRR Capacity",
                  "FCR Capacity", "Solar Synergy", "Degradation", "Net Revenue"]
        vo = [rev_opt["da_rev"], rev_opt["afrr_e_rev"], rev_opt["afrr_cap_rev"],
              rev_opt["fcr_cap_rev"], rev_opt["solar_bonus"], -rev_opt["degrad"], rev_opt["net"]]
        vf = [rev_fc["da_rev"],  rev_fc["afrr_e_rev"],  rev_fc["afrr_cap_rev"],
              rev_fc["fcr_cap_rev"],  rev_fc["solar_bonus"],  -rev_fc["degrad"],  rev_fc["net"]]

        c_wk, c_yr = st.columns(2)
        with c_wk:
            fw = go.Figure()
            fw.add_trace(go.Bar(name="MILP (Perfect Foresight)",
                x=labels, y=[v/1000 for v in vo],
                text=[f"€{v/1000:,.1f}k" for v in vo], textposition="outside"))
            fw.add_trace(go.Bar(name="Greedy (Walk-Forward)",
                x=labels, y=[v/1000 for v in vf],
                text=[f"€{v/1000:,.1f}k" for v in vf], textposition="outside"))
            fw.update_layout(
                title=f"Weekly Revenue Stack — CW {cw}",
                barmode="group", height=430,
                legend=dict(orientation="h", y=1.05))
            fw.update_yaxes(title="€k / week")
            st.plotly_chart(fw, use_container_width=True)

        with c_yr:
            fy = go.Figure()
            fy.add_trace(go.Bar(name="MILP (Annual Projection)",
                x=labels, y=[v*52/1000 for v in vo],
                text=[f"€{v*52/1000:,.0f}k" for v in vo], textposition="outside"))
            fy.add_trace(go.Bar(name="Greedy (Annual Projection)",
                x=labels, y=[v*52/1000 for v in vf],
                text=[f"€{v*52/1000:,.0f}k" for v in vf], textposition="outside"))
            fy.update_layout(
                title=f"Annual Revenue Projection (×52 weeks)",
                barmode="group", height=430,
                legend=dict(orientation="h", y=1.05))
            fy.update_yaxes(title="€k / year")
            st.plotly_chart(fy, use_container_width=True)

        # Revenue waterfall — value of information
        st.markdown("#### Value of Perfect Price Information")
        gap_wk   = rev_opt["net"] - rev_fc["net"]
        da_gap   = rev_opt["da_rev"]      - rev_fc["da_rev"]
        afrr_gap = rev_opt["afrr_e_rev"]  - rev_fc["afrr_e_rev"]
        sol_gap  = rev_opt["solar_bonus"] - rev_fc["solar_bonus"]
        deg_diff = rev_fc["degrad"]       - rev_opt["degrad"]

        fwf = go.Figure(go.Bar(
            x=["MILP\nCeiling", "Lost: DA\nTiming", "Lost: aFRR\nEnergy",
               "Lost: Solar\nSynergy", "Degrad.\nDifference", "Greedy\nActual"],
            y=[v/1000 for v in [rev_opt["net"], -da_gap, -afrr_gap,
                                 -sol_gap, -deg_diff, rev_fc["net"]]],
            marker_color=["#2ecc71","#e74c3c","#e74c3c","#f39c12","#95a5a6","#3498db"],
            text=[f"€{v/1000:,.1f}k" for v in [rev_opt["net"], -da_gap, -afrr_gap,
                                                  -sol_gap, -deg_diff, rev_fc["net"]]],
            textposition="outside"))
        fwf.update_layout(
            height=400, showlegend=False,
            yaxis_title="€k / week",
            title=(f"Revenue Waterfall — Information Gap Analysis  |  "
                   f"€{gap_wk/1000:,.1f}k/week  ·  €{gap_wk*52/1000:,.0f}k/year"))
        st.plotly_chart(fwf, use_container_width=True)
        st.info(
            f"💡 The **information gap** of **€{gap_wk*52/1000:,.0f}k/year** represents the economic "
            f"value of perfect DA price forecasting for this system configuration. "
            f"The XGBoost walk-forward model captures **{eff:.0f}%** of the theoretical optimum."
        )

    # ─── DOWNLOAD RESULTS ─────────────────────────────────────────────────────
    st.divider()
    results_df = pd.DataFrame({
        "timestamp":                  times,
        "da_price_eur_mwh":           da_prices,
        "da_forecast_eur_mwh":        pred_prices,
        "forecast_error_eur_mwh":     pred_prices - da_prices,
        "afrr_price_eur_mwh":         afrr_prices,
        "afrr_activated":             afrr_act,
        "solar_generation_mw":        solar_gen,
        "milp_charge_mw":             P_ch_opt,
        "milp_discharge_mw":          P_dis_opt,
        "milp_soc_pct":               SoC_opt / bess_cap * 100,
        "greedy_charge_mw":           P_ch_fc,
        "greedy_discharge_mw":        P_dis_fc,
        "greedy_soc_pct":             SoC_fc  / bess_cap * 100,
    })
    st.download_button(
        label=f"⬇️ Download Results CSV — CW {cw} · {bess_cap} MWh / {bess_pwr} MW · {solar_mw} MWp",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name=f"bess_results_CW{cw:02d}_{bess_cap}MWh_{bess_pwr}MW.csv",
        mime="text/csv",
        use_container_width=True)

# ─── PRE-RUN STATE ────────────────────────────────────────────────────────────
else:
    st.info(
        f"👈 Configure parameters and click **▶ Run Optimization**  |  "
        f"Training data: CW 1 – {cw-1}  ·  Study week: CW {cw}  ·  "
        f"**{bess_cap} MWh / {bess_pwr} MW** battery + **{solar_mw} MWp** solar"
    )
    # Show just DA prices as a quick week preview
    fp = go.Figure()
    fp.add_trace(go.Scatter(
        x=df_week.index, y=da_prices,
        mode="lines", line=dict(width=1.5, color="#3498db"),
        fill="tozeroy", fillcolor="rgba(52,152,219,0.12)",
        name="DA Price"))
    fp.add_trace(go.Scatter(
        x=df_week.index, y=solar_gen,
        mode="lines", line=dict(width=1.5, color="#f1c40f"),
        fill="tozeroy", fillcolor="rgba(241,196,15,0.1)",
        name="Solar Generation (MW)", yaxis="y2"))
    fp.add_hline(y=0, line_dash="dot", line_color="red", annotation_text="0 €/MWh")
    fp.update_layout(
        title=f"DA Price & Solar Generation Preview — CW {cw}",
        height=320,
        legend=dict(orientation="h", y=1.05),
        yaxis=dict(title="DA Price (€/MWh)"),
        yaxis2=dict(title="Solar (MW)", overlaying="y", side="right", showgrid=False))
    st.plotly_chart(fp, use_container_width=True)
