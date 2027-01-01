# ═══════════════════════════════════════════════════════════════════════════════
#  Multi-Market BESS Optimizer + Day-Ahead XGBoost Forecast
#  Streamlit App | Pyomo MILP | XGBoost | DA Arbitrage + FCR + aFRR + Peak Shaving
#  Author: Kaustubh Jagtap
# ═══════════════════════════════════════════════════════════════════════════════
#
#  INSTALL:
#    pip install streamlit pyomo highspy pandas numpy plotly xgboost scikit-learn
#
#  RUN:
#    streamlit run bess_forcast_app.py
#
# ═══════════════════════════════════════════════════════════════════════════════

from pathlib import Path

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

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BESS Optimizer + Forecast",
    page_icon="🔋",
    layout="wide"
)

st.title("🔋 Multi-Market BESS Optimizer + Day-Ahead Forecast")
st.markdown(
    "**MILP optimization** + **XGBoost day-ahead forecast** | "
    "DA Arbitrage · FCR · aFRR · Peak Shaving | Real 2024 German market data"
)
st.divider()

# ─── DATA PATH ────────────────────────────────────────────────────────────────
DATA_PATH = Path(__file__).parent / "Data" / "Clean_data" / "master_2024.csv"

@st.cache_data
def load_master_data(path):
    df = pd.read_csv(path, parse_dates=["time"]).set_index("time")
    df["cw"] = df.index.isocalendar().week.astype(int)
    # 30-31 Dec 2024 belong to ISO week 1 of 2025, so keep them out of week 1
    df.loc[(df.index.month == 12) & (df["cw"] == 1), "cw"] = 53
    return df

# ═══════════════════════════════════════════════════════════════════════════════
#  FORECASTING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

# Shortest lag each series may use, in 15-min steps.
# Price: day-ahead prices for the previous day are already public (1 day).
# Load:  the previous day is not complete when day-ahead bids are due (2 days).
MIN_LAG = {"da_price_de_eur_mwh": 96, "total_load_kw": 192}


def build_features(df, col):
    """Lag + calendar features that are all known at day-ahead bidding time."""
    k = MIN_LAG[col]
    f = pd.DataFrame(index=df.index)
    for lag in sorted({k, k + 96, 672}):
        f[f"lag_{lag}"] = df[col].shift(lag)
    f["roll_mean_96"] = df[col].shift(k).rolling(96).mean()
    f["roll_std_96"]  = df[col].shift(k).rolling(96).std()
    f["hour"]    = df.index.hour
    f["minute"]  = df.index.minute / 60
    f["dow"]     = df.index.dayofweek
    f["sin_h"]   = np.sin(2 * np.pi * df.index.hour / 24)
    f["cos_h"]   = np.cos(2 * np.pi * df.index.hour / 24)
    f["sin_dow"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    f["cos_dow"] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    f["target"]  = df[col].values
    return f.dropna()


@st.cache_resource(show_spinner=False)
def train_forecasters(data_hash, df_train_price, df_train_load):
    """Train XGBoost for price and load. Cached by data hash."""
    feat_price = build_features(df_train_price, "da_price_de_eur_mwh")
    feat_load  = build_features(df_train_load,  "total_load_kw")

    X_p, y_p = feat_price.drop(columns="target"), feat_price["target"]
    X_l, y_l = feat_load.drop(columns="target"),  feat_load["target"]

    model_p = XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbosity=0
    )
    model_l = XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbosity=0
    )
    model_p.fit(X_p, y_p)
    model_l.fit(X_l, y_l)
    return model_p, model_l, list(X_p.columns), list(X_l.columns)


def day_ahead_forecast(df_all, df_week, model_p, model_l, feat_cols_p, feat_cols_l):
    """
    Day-ahead forecast for every 15-min slot in df_week.
    The models are trained on earlier weeks only, and each slot uses only
    values that were known when day-ahead bids were due.
    """
    feat_p = build_features(df_all, "da_price_de_eur_mwh").loc[df_week.index, feat_cols_p]
    feat_l = build_features(df_all, "total_load_kw").loc[df_week.index, feat_cols_l]
    return model_p.predict(feat_p).astype(float), model_l.predict(feat_l).astype(float)


def compute_metrics(actual, predicted, label):
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    # WAPE instead of MAPE, because prices can be zero or negative
    wape = np.sum(np.abs(actual - predicted)) / np.sum(np.abs(actual)) * 100
    return {"Series": label, "MAE": round(mae,2), "RMSE": round(rmse,2), "WAPE (%)": round(wape,1)}

# ═══════════════════════════════════════════════════════════════════════════════
#  MILP OPTIMIZER
# ═══════════════════════════════════════════════════════════════════════════════

def run_optimizer(T, dt, da_prices, load_kw,
                  bess_cap, bess_pwr, P_AVAIL,
                  eta_ch, eta_dis, fcr_soc_lo, fcr_soc_hi, soc_init,
                  demand_rate, degrad_cost, fcr_cap_fee, afrr_cap_fee,
                  fcr_pwr, afrr_pwr, peak_so_far=0.0):
    """Solve one MILP. peak_so_far is the peak already reached earlier in the period."""
    m   = pyo.ConcreteModel()
    m.T = pyo.Set(initialize=range(T))
    m.price  = pyo.Param(m.T, initialize={t: float(da_prices[t]) for t in range(T)})
    m.demand = pyo.Param(m.T, initialize={t: float(load_kw[t])   for t in range(T)})
    m.P_ch   = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0, P_AVAIL))
    m.P_dis  = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0, P_AVAIL))
    m.SoC    = pyo.Var(m.T, domain=pyo.NonNegativeReals,
                       bounds=(fcr_soc_lo * bess_cap, fcr_soc_hi * bess_cap))
    m.u      = pyo.Var(m.T, domain=pyo.Binary)
    m.peak   = pyo.Var(domain=pyo.NonNegativeReals, bounds=(peak_so_far, None))

    def obj_rule(m):
        da  = sum(m.price[t]*(m.P_dis[t]-m.P_ch[t])*dt/1000 for t in m.T)
        ps  = (max(load_kw) - m.peak) * demand_rate / 4.33
        cap = fcr_cap_fee * fcr_pwr + afrr_cap_fee * afrr_pwr
        deg = sum(degrad_cost*(m.P_ch[t]+m.P_dis[t])*dt for t in m.T)
        return da + ps + cap - deg
    m.obj = pyo.Objective(rule=obj_rule, sense=pyo.maximize)

    m.init_soc  = pyo.Constraint(expr=m.SoC[0]   == soc_init * bess_cap)
    m.final_soc = pyo.Constraint(expr=m.SoC[T-1] == soc_init * bess_cap)
    # No power in the last step, because no later SoC would record it
    m.last_step = pyo.Constraint(expr=m.P_ch[T-1] + m.P_dis[T-1] == 0)

    def soc_dyn(m, t):
        if t == 0: return pyo.Constraint.Skip
        return m.SoC[t] == m.SoC[t-1] + eta_ch*m.P_ch[t-1]*dt - m.P_dis[t-1]*dt/eta_dis
    m.soc_dyn  = pyo.Constraint(m.T, rule=soc_dyn)

    def ch_bin(m, t):  return m.P_ch[t]  <= bess_pwr * m.u[t]
    def dis_bin(m, t): return m.P_dis[t] <= bess_pwr * (1 - m.u[t])
    m.ch_bin   = pyo.Constraint(m.T, rule=ch_bin)
    m.dis_bin  = pyo.Constraint(m.T, rule=dis_bin)

    def peak_con(m, t): return m.peak >= m.demand[t] - m.P_dis[t] + m.P_ch[t]
    m.peak_con = pyo.Constraint(m.T, rule=peak_con)

    results = SolverFactory("highs").solve(m, tee=False)
    P_ch_v  = np.array([pyo.value(m.P_ch[t])  for t in range(T)])
    P_dis_v = np.array([pyo.value(m.P_dis[t]) for t in range(T)])
    SoC_v   = np.array([pyo.value(m.SoC[t])   for t in range(T)])
    return P_ch_v, P_dis_v, SoC_v, str(results.solver.termination_condition)


def forecast_dispatch(pred_prices, pred_loads, load_kw, dt, *params):
    """
    Plan each day with the MILP, using only that day's forecast.
    After each day, the actual peak reached so far is passed on to the next day.
    """
    P_ch, P_dis, SoC, peak_so_far = [], [], [], 0.0
    for d in range(0, len(pred_prices), 96):
        day = slice(d, d + 96)
        ch, dis, soc, _ = run_optimizer(
            len(pred_prices[day]), dt, pred_prices[day], pred_loads[day],
            *params, peak_so_far=peak_so_far)
        peak_so_far = max(peak_so_far, float((load_kw[day] - dis + ch).max()))
        P_ch.append(ch); P_dis.append(dis); SoC.append(soc)
    return np.concatenate(P_ch), np.concatenate(P_dis), np.concatenate(SoC)


def calc_revenue(da_prices, load_kw, P_ch, P_dis,
                 dt, demand_rate, degrad_cost,
                 fcr_cap_fee, afrr_cap_fee, fcr_pwr, afrr_pwr):
    T        = len(da_prices)
    net_load = load_kw - P_dis + P_ch
    da_rev   = float(sum(da_prices[t]*(P_dis[t]-P_ch[t])*dt/1000 for t in range(T)))
    peak_b   = float(load_kw.max())
    peak_a   = float(net_load.max())
    ps_rev   = (peak_b - peak_a) * demand_rate / 4.33
    cap_rev  = fcr_cap_fee * fcr_pwr + afrr_cap_fee * afrr_pwr
    degrad   = float(sum(degrad_cost*(P_ch[t]+P_dis[t])*dt for t in range(T)))
    net      = da_rev + ps_rev + cap_rev - degrad
    return {
        "da_rev": da_rev, "ps_rev": ps_rev,
        "cap_rev": cap_rev, "degrad": degrad,
        "net": net, "peak_before": peak_b, "peak_after": peak_a
    }

# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Parameters")

    st.subheader("📅 Time Period")
    cw = st.slider("Calendar Week (2024)", min_value=3, max_value=52, value=21,
                   help="CW 3+ required (the model needs two prior weeks)")

    st.subheader("🔋 Battery")
    bess_cap  = st.slider("Capacity (kWh)",          100,  2000, 700,  step=50)
    bess_pwr  = st.slider("Max Power (kW)",           50,   500,  170,  step=10)
    eta_ch    = st.slider("Charge Efficiency (%)",    80,   99,   95) / 100
    eta_dis   = st.slider("Discharge Efficiency (%)", 80,   99,   95) / 100
    soc_init  = st.slider("Initial SoC (%)",          20,   80,   60) / 100

    st.subheader("📐 FCR / aFRR")
    fcr_pwr    = st.slider("FCR Reserved Power (kW)",  0, 30, 10)
    afrr_pwr   = st.slider("aFRR Reserved Power (kW)", 0, 30, 10)
    fcr_soc_lo = st.slider("FCR SoC Band Lower (%)",   20, 45, 40) / 100
    fcr_soc_hi = st.slider("FCR SoC Band Upper (%)",   55, 80, 60) / 100

    st.subheader("💶 Economics")
    demand_rate  = st.slider("Peak Demand Tariff (€/kW/mo)", 5,  40, 15)
    degrad_cost  = st.slider("Degradation Cost (€/kWh)",     1,  20,  5) / 100
    fcr_cap_fee  = st.slider("FCR Capacity Fee (€/kW/wk)",   1,  20,  8)
    afrr_cap_fee = st.slider("aFRR Capacity Fee (€/kW/wk)",  1,  15,  5)

    run_btn = st.button("▶ Run Optimizer + Forecast", type="primary", use_container_width=True)

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
try:
    df_all = load_master_data(DATA_PATH)
except Exception as e:
    st.error(f"❌ Could not load data: {e}")
    st.stop()

df_week  = df_all[df_all["cw"] == cw].copy()
df_train = df_all[df_all.index < df_week.index[0]].copy()

if len(df_week) == 0:
    st.warning(f"No data for CW {cw}.")
    st.stop()
if len(df_train) < 2 * 672:
    st.warning("Need at least 2 prior weeks of data. Select CW ≥ 3.")
    st.stop()

T         = len(df_week)
dt        = 0.25
da_prices = df_week["da_price_de_eur_mwh"].values.astype(float)
load_kw   = df_week["total_load_kw"].values.astype(float)
P_AVAIL   = bess_pwr - fcr_pwr - afrr_pwr

# ─── INFO METRICS ROW ─────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("📅 Period",
    f"CW {cw}  ({df_week.index[0].strftime('%d %b')} – {df_week.index[-1].strftime('%d %b')})")
c2.metric("⚡ DA Price Range",  f"{da_prices.min():.0f} – {da_prices.max():.0f} €/MWh")
c3.metric("🏭 Peak Load",       f"{load_kw.max():.0f} kW")
c4.metric("📚 Train Weeks",     f"CW 1 – CW {cw-1}  ({cw-1} wks)")
c5.metric("🔋 Available Power", f"{P_AVAIL:.0f} kW")
st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN RUN
# ═══════════════════════════════════════════════════════════════════════════════
if run_btn:
    if P_AVAIL <= 0:
        st.error("❌ FCR + aFRR reserves exceed battery power!")
        st.stop()

    # STEP 1: MILP
    with st.spinner("⚙️ [1/3] Solving MILP (perfect foresight)..."):
        P_ch_opt, P_dis_opt, SoC_opt, status = run_optimizer(
            T, dt, da_prices, load_kw,
            bess_cap, bess_pwr, P_AVAIL,
            eta_ch, eta_dis, fcr_soc_lo, fcr_soc_hi, soc_init,
            demand_rate, degrad_cost, fcr_cap_fee, afrr_cap_fee,
            fcr_pwr, afrr_pwr
        )
    rev_opt = calc_revenue(da_prices, load_kw, P_ch_opt, P_dis_opt,
                           dt, demand_rate, degrad_cost,
                           fcr_cap_fee, afrr_cap_fee, fcr_pwr, afrr_pwr)
    st.success(f"✅ [1/3] MILP solved: {status}")

    # STEP 2: Train XGBoost
    data_hash = f"cw{cw}_rows{len(df_train)}"
    with st.spinner(f"🤖 [2/3] Training XGBoost on CW 1–{cw-1} ({len(df_train)} rows)..."):
        model_p, model_l, feat_cols_p, feat_cols_l = train_forecasters(
            data_hash,
            df_train[["da_price_de_eur_mwh"]],
            df_train[["total_load_kw"]]
        )
    st.success(f"✅ [2/3] XGBoost trained on {cw-1} weeks")

    # STEP 3: Day-ahead forecast
    with st.spinner(f"🔮 [3/3] Running day-ahead forecast for CW {cw}..."):
        pred_prices, pred_loads = day_ahead_forecast(
            df_all, df_week, model_p, model_l, feat_cols_p, feat_cols_l
        )
    pred_loads = np.clip(pred_loads, 0, None)

    # STEP 4: Day-by-day MILP on the forecast
    P_ch_fc, P_dis_fc, SoC_fc = forecast_dispatch(
        pred_prices, pred_loads, load_kw, dt,
        bess_cap, bess_pwr, P_AVAIL,
        eta_ch, eta_dis, fcr_soc_lo, fcr_soc_hi, soc_init,
        demand_rate, degrad_cost, fcr_cap_fee, afrr_cap_fee,
        fcr_pwr, afrr_pwr
    )
    rev_fc = calc_revenue(da_prices, load_kw, P_ch_fc, P_dis_fc,
                          dt, demand_rate, degrad_cost,
                          fcr_cap_fee, afrr_cap_fee, fcr_pwr, afrr_pwr)
    st.success("✅ [3/3] Day-ahead forecast + MILP dispatch complete!")

    # Metrics
    m_price    = compute_metrics(da_prices, pred_prices, "DA Price (€/MWh)")
    m_load     = compute_metrics(load_kw, pred_loads, "Load (kW)")
    metrics_df = pd.DataFrame([m_price, m_load])
    efficiency = (rev_fc["net"] / rev_opt["net"] * 100) if rev_opt["net"] > 0 else 0

    st.divider()

    # ── KPI CARDS ─────────────────────────────────────────────────────────────
    st.subheader("📊 Results: Perfect Foresight vs Day-Ahead Forecast")
    col_h1, col_h2 = st.columns(2)

    with col_h1:
        st.markdown("#### 🎯 Perfect Foresight (MILP)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("💰 Net Revenue",  f"€{rev_opt['net']:,.0f}",  f"€{rev_opt['net']*52:,.0f}/yr")
        k2.metric("⚡ DA Arbitrage", f"€{rev_opt['da_rev']:,.0f}")
        k3.metric("🏭 Peak Shaving", f"€{rev_opt['ps_rev']:,.0f}",
                  f"{rev_opt['peak_before']-rev_opt['peak_after']:.0f} kW")
        k4.metric("⚠️ Degradation", f"-€{rev_opt['degrad']:,.2f}")

    with col_h2:
        st.markdown("#### 🔮 XGBoost Day-Ahead Forecast (MILP)")
        k5, k6, k7, k8 = st.columns(4)
        k5.metric("💰 Net Revenue",  f"€{rev_fc['net']:,.0f}",
                  f"{efficiency:.0f}% of optimal")
        k6.metric("⚡ DA Arbitrage", f"€{rev_fc['da_rev']:,.0f}",
                  f"{rev_fc['da_rev']-rev_opt['da_rev']:+.0f}")
        k7.metric("🏭 Peak Shaving", f"€{rev_fc['ps_rev']:,.0f}",
                  f"{rev_fc['peak_before']-rev_fc['peak_after']:.0f} kW")
        k8.metric("📉 Info Gap",
                  f"€{rev_opt['net']-rev_fc['net']:,.0f}/wk",
                  f"€{(rev_opt['net']-rev_fc['net'])*52:,.0f}/yr lost")

    st.divider()

    # ── 6 TABS ────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "⚡ Dispatch vs DA Price",
        "🏭 Peak Shaving",
        "🔋 State of Charge",
        "💰 Value Stack",
        "🔮 Forecast vs Actual",
        "💡 Revenue Impact"
    ])

    times = df_week.index

    # Tab 1 — Dispatch
    with tab1:
        fig1 = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            subplot_titles=("Perfect Foresight (MILP)", "Forecast-Based Dispatch (daily MILP)"),
            vertical_spacing=0.12
        )
        for row, pch, pdis in [(1, P_ch_opt, P_dis_opt), (2, P_ch_fc, P_dis_fc)]:
            fig1.add_trace(go.Bar(x=times, y=-pch, name="Charging",
                marker_color="#3498db", opacity=0.8, showlegend=(row==1)),
                row=row, col=1)
            fig1.add_trace(go.Bar(x=times, y=pdis, name="Discharging",
                marker_color="#e74c3c", opacity=0.8, showlegend=(row==1)),
                row=row, col=1)
            fig1.add_trace(go.Scatter(x=times, y=da_prices, name="DA Price",
                line=dict(width=1.5, dash="dot", color="yellow"),
                yaxis=f"y{row*2}", showlegend=(row==1)),
                row=row, col=1)
        fig1.update_layout(height=620, barmode="overlay",
                           legend=dict(orientation="h", y=1.05))
        st.plotly_chart(fig1, use_container_width=True)

    # Tab 2 — Peak Shaving
    with tab2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=times, y=load_kw,
            name="Original Load", line=dict(width=1.5, color="#e74c3c")))
        fig2.add_trace(go.Scatter(x=times, y=load_kw - P_dis_opt + P_ch_opt,
            name="After MILP", line=dict(width=2, color="#2ecc71"),
            fill="tonexty", fillcolor="rgba(46,204,113,0.1)"))
        fig2.add_trace(go.Scatter(x=times, y=load_kw - P_dis_fc + P_ch_fc,
            name="After Forecast", line=dict(width=2, color="#f39c12", dash="dash")))
        fig2.add_hline(y=rev_opt["peak_before"], line_dash="dot",
            annotation_text=f"Original: {rev_opt['peak_before']:.0f} kW")
        fig2.add_hline(y=rev_opt["peak_after"], line_dash="dot", line_color="#2ecc71",
            annotation_text=f"MILP: {rev_opt['peak_after']:.0f} kW")
        fig2.add_hline(y=rev_fc["peak_after"], line_dash="dot", line_color="#f39c12",
            annotation_text=f"Forecast: {rev_fc['peak_after']:.0f} kW")
        fig2.update_layout(title=f"Peak Shaving Comparison — CW {cw}", height=470,
                           legend=dict(orientation="h", y=1.05))
        fig2.update_yaxes(title="Load (kW)")
        st.plotly_chart(fig2, use_container_width=True)

    # Tab 3 — State of Charge
    with tab3:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=times, y=SoC_opt / bess_cap * 100,
            name="SoC — MILP (%)", line=dict(width=2, color="#2ecc71"),
            fill="tozeroy", fillcolor="rgba(46,204,113,0.1)"))
        fig3.add_trace(go.Scatter(x=times, y=SoC_fc / bess_cap * 100,
            name="SoC — Forecast (%)", line=dict(width=2, color="#f39c12", dash="dash")))
        fig3.add_hline(y=fcr_soc_lo * 100, line_dash="dash", line_color="orange",
            annotation_text=f"FCR min {fcr_soc_lo*100:.0f}%")
        fig3.add_hline(y=fcr_soc_hi * 100, line_dash="dash", line_color="orange",
            annotation_text=f"FCR max {fcr_soc_hi*100:.0f}%")
        fig3.update_layout(title=f"SoC Comparison — CW {cw}", height=470,
                           yaxis=dict(range=[0, 100], title="SoC (%)"),
                           legend=dict(orientation="h", y=1.05))
        st.plotly_chart(fig3, use_container_width=True)

    # Tab 4 — Value Stack
    with tab4:
        labels = ["DA Arbitrage", "Peak Shaving", "FCR+aFRR", "Degradation", "Net"]
        vals_o = [rev_opt["da_rev"], rev_opt["ps_rev"],
                  rev_opt["cap_rev"], -rev_opt["degrad"], rev_opt["net"]]
        vals_f = [rev_fc["da_rev"],  rev_fc["ps_rev"],
                  rev_fc["cap_rev"], -rev_fc["degrad"],  rev_fc["net"]]
        fig4 = go.Figure()
        fig4.add_trace(go.Bar(name="Perfect Foresight (MILP)", x=labels, y=vals_o,
            text=[f"€{v:,.0f}" for v in vals_o], textposition="outside"))
        fig4.add_trace(go.Bar(name="Forecast-Based MILP", x=labels, y=vals_f,
            text=[f"€{v:,.0f}" for v in vals_f], textposition="outside"))
        fig4.update_layout(title=f"Weekly Value Stack — CW {cw}", barmode="group",
                           height=470, legend=dict(orientation="h", y=1.05))
        fig4.update_yaxes(title="Revenue (€)")
        st.plotly_chart(fig4, use_container_width=True)

    # Tab 5 — Forecast vs Actual
    with tab5:
        st.markdown("#### 📈 Forecast Accuracy Metrics")
        st.dataframe(metrics_df.set_index("Series"), use_container_width=True)
        st.markdown("---")

        fig5 = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            subplot_titles=(
                f"DA Price — Actual vs Forecast  (MAE={m_price['MAE']:.1f} €/MWh, "
                f"WAPE={m_price['WAPE (%)']:.1f}%)",
                f"Industrial Load — Actual vs Forecast  (MAE={m_load['MAE']:.1f} kW, "
                f"WAPE={m_load['WAPE (%)']:.1f}%)"
            ),
            vertical_spacing=0.12
        )
        # Price panel
        fig5.add_trace(go.Scatter(x=times, y=da_prices, name="Actual Price",
            line=dict(color="#3498db", width=2)), row=1, col=1)
        fig5.add_trace(go.Scatter(x=times, y=pred_prices, name="Forecast Price",
            line=dict(color="#e74c3c", width=1.5, dash="dash")), row=1, col=1)
        fig5.add_trace(go.Scatter(
            x=np.concatenate([times, times[::-1]]),
            y=np.concatenate([pred_prices + m_price["MAE"],
                              (pred_prices - m_price["MAE"])[::-1]]),
            fill="toself", fillcolor="rgba(231,76,60,0.1)",
            line=dict(color="rgba(255,255,255,0)"),
            name="±MAE Band"), row=1, col=1)
        # Load panel
        fig5.add_trace(go.Scatter(x=times, y=load_kw, name="Actual Load",
            line=dict(color="#2ecc71", width=2)), row=2, col=1)
        fig5.add_trace(go.Scatter(x=times, y=pred_loads, name="Forecast Load",
            line=dict(color="#f39c12", width=1.5, dash="dash")), row=2, col=1)
        fig5.add_trace(go.Scatter(
            x=np.concatenate([times, times[::-1]]),
            y=np.concatenate([pred_loads + m_load["MAE"],
                              (pred_loads - m_load["MAE"])[::-1]]),
            fill="toself", fillcolor="rgba(243,156,18,0.1)",
            line=dict(color="rgba(255,255,255,0)"),
            name="±MAE Band Load"), row=2, col=1)
        fig5.update_layout(height=660, legend=dict(orientation="h", y=1.04))
        fig5.update_yaxes(title="€/MWh", row=1, col=1)
        fig5.update_yaxes(title="kW",    row=2, col=1)
        st.plotly_chart(fig5, use_container_width=True)

        # Error distributions
        st.markdown("#### 📊 Error Distribution")
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            err_p = pred_prices - da_prices
            fig_ep = go.Figure(go.Histogram(x=err_p, nbinsx=40,
                marker_color="#e74c3c", opacity=0.8))
            fig_ep.add_vline(x=0, line_dash="dash")
            fig_ep.update_layout(title="Price Forecast Error (€/MWh)",
                height=320, xaxis_title="Error (€/MWh)", yaxis_title="Count")
            st.plotly_chart(fig_ep, use_container_width=True)
        with col_e2:
            err_l = pred_loads - load_kw
            fig_el = go.Figure(go.Histogram(x=err_l, nbinsx=40,
                marker_color="#f39c12", opacity=0.8))
            fig_el.add_vline(x=0, line_dash="dash")
            fig_el.update_layout(title="Load Forecast Error (kW)",
                height=320, xaxis_title="Error (kW)", yaxis_title="Count")
            st.plotly_chart(fig_el, use_container_width=True)

    # Tab 6 — Revenue Impact
    with tab6:
        info_gap    = rev_opt["net"] - rev_fc["net"]
        info_gap_yr = info_gap * 52

        col_g1, col_g2, col_g3 = st.columns(3)
        col_g1.metric("🎯 Perfect Foresight", f"€{rev_opt['net']:,.0f}/wk",
                      f"€{rev_opt['net']*52:,.0f}/yr  (ceiling)")
        col_g2.metric("🔮 Forecast-Based",    f"€{rev_fc['net']:,.0f}/wk",
                      f"€{rev_fc['net']*52:,.0f}/yr")
        col_g3.metric("📉 Information Gap",
                      f"€{info_gap:,.0f}/wk",
                      f"€{info_gap_yr:,.0f}/yr — {100-efficiency:.0f}% efficiency loss")

        st.markdown("---")

        # Waterfall
        da_gap   = rev_opt["da_rev"] - rev_fc["da_rev"]
        ps_gap   = rev_opt["ps_rev"] - rev_fc["ps_rev"]
        deg_diff = rev_fc["degrad"]  - rev_opt["degrad"]

        fig6a = go.Figure(go.Bar(
            x=["Perfect\\nForesight", "Lost: DA\\nArbitrage",
               "Lost: Peak\\nShaving", "Deg.\\nDiff", "Forecast\\nRevenue"],
            y=[rev_opt["net"], -da_gap, -ps_gap, -deg_diff, rev_fc["net"]],
            marker_color=["#2ecc71","#e74c3c","#e74c3c","#f39c12","#3498db"],
            text=[f"€{v:,.0f}" for v in [rev_opt["net"], -da_gap, -ps_gap,
                                          -deg_diff, rev_fc["net"]]],
            textposition="outside"
        ))
        fig6a.add_hline(y=0, line_dash="solid", line_color="white", line_width=0.5)
        fig6a.update_layout(
            title=f"Revenue Waterfall: Optimal → Forecast | CW {cw}",
            height=430, showlegend=False, yaxis_title="€/week"
        )
        st.plotly_chart(fig6a, use_container_width=True)

        # Efficiency bar
        fig6b = go.Figure(go.Bar(
            x=["Forecast Efficiency vs Perfect Foresight"],
            y=[efficiency],
            text=[f"{efficiency:.1f}%"], textposition="outside",
            marker_color="#2ecc71" if efficiency > 80 else "#f39c12"
        ))
        fig6b.add_hline(y=100, line_dash="dot",
            annotation_text="Perfect Foresight = 100%")
        fig6b.update_layout(height=280,
            yaxis=dict(range=[0, 115], title="%"),
            title="Forecast Revenue Efficiency")
        st.plotly_chart(fig6b, use_container_width=True)

        st.info(
            f"💡 **Interpretation:** The XGBoost day-ahead forecast captures "
            f"**{efficiency:.0f}%** of the theoretical maximum revenue. "
            f"The €{info_gap:.0f}/week gap (€{info_gap_yr:,.0f}/year) is the "
            f"*value of perfect information* — the exact economic incentive "
            f"to invest in better forecasting."
        )

    # ── DOWNLOAD ──────────────────────────────────────────────────────────────
    st.divider()
    res_df = pd.DataFrame({
        "time"               : times,
        "da_price_actual"    : da_prices,
        "da_price_forecast"  : pred_prices,
        "load_actual_kw"     : load_kw,
        "load_forecast_kw"   : pred_loads,
        "P_charge_opt_kw"    : P_ch_opt,
        "P_discharge_opt_kw" : P_dis_opt,
        "SoC_opt_pct"        : SoC_opt / bess_cap * 100,
        "P_charge_fc_kw"     : P_ch_fc,
        "P_discharge_fc_kw"  : P_dis_fc,
        "SoC_fc_pct"         : SoC_fc  / bess_cap * 100,
    })
    st.download_button(
        label=f"⬇️ Download Full Results CSV — CW {cw}",
        data=res_df.to_csv(index=False).encode("utf-8"),
        file_name=f"bess_forecast_CW{cw:02d}.csv",
        mime="text/csv",
        use_container_width=True
    )

# ─── PREVIEW (before run) ─────────────────────────────────────────────────────
else:
    st.info(
        f"👈 Configure parameters and click **▶ Run Optimizer + Forecast**  |  "
        f"Will train XGBoost on **CW 1–{cw-1}** → forecast **CW {cw}**"
    )
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        fp = go.Figure()
        fp.add_trace(go.Scatter(x=df_week.index, y=da_prices, mode="lines",
            name="DA Price", line=dict(width=1.5),
            fill="tozeroy", fillcolor="rgba(52,152,219,0.15)"))
        fp.update_layout(title=f"DA Prices — CW {cw}", height=300)
        fp.update_yaxes(title="€/MWh")
        st.plotly_chart(fp, use_container_width=True)
    with col_p2:
        fl = go.Figure()
        fl.add_trace(go.Scatter(x=df_week.index, y=load_kw, mode="lines",
            name="Industrial Load", line=dict(width=1.5),
            fill="tozeroy", fillcolor="rgba(231,76,60,0.15)"))
        fl.update_layout(title=f"Industrial Load — CW {cw}", height=300)
        fl.update_yaxes(title="kW")
        st.plotly_chart(fl, use_container_width=True)
