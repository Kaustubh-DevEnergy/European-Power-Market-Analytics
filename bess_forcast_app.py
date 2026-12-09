# ═══════════════════════════════════════════════════════════════════════════════
#  BELECTRIC DEMO — Multi-Market BESS Optimizer + Rolling XGBoost Forecast
#  Streamlit App | Pyomo MILP | XGBoost | DA Arbitrage + FCR + aFRR + Peak Shaving
#  Author: Kaustubh Jagtap
# ═══════════════════════════════════════════════════════════════════════════════
#
#  INSTALL:
#    pip install streamlit pyomo highspy pandas numpy plotly xgboost scikit-learn
#
#  RUN:
#    streamlit run bess_forecast_app.py
#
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

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BESS Optimizer + Forecast",
    page_icon="🔋",
    layout="wide"
)

st.title("🔋 Multi-Market BESS Optimizer + Rolling Forecast")
st.markdown(
    "**MILP optimization** + **XGBoost 15-min rolling forecast** | "
    "DA Arbitrage · FCR · aFRR · Peak Shaving | Real 2024 German market data"
)
st.divider()

# ─── DATA PATH ────────────────────────────────────────────────────────────────
DATA_PATH = r"C:\Users\kaust\Utility_Project\Data\Clean_data\master_2024.csv"

@st.cache_data
def load_master_data(path):
    df = pd.read_csv(path, parse_dates=["time"]).set_index("time")
    df["cw"] = df.index.isocalendar().week.astype(int)
    return df

# ═══════════════════════════════════════════════════════════════════════════════
#  FORECASTING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def build_features(df, col):
    """Build lag + calendar features for XGBoost."""
    f = pd.DataFrame(index=df.index)
    for lag in [1, 2, 4, 8, 12, 96, 192, 336, 672]:
        f[f"lag_{lag}"] = df[col].shift(lag)
    f["roll_mean_4"]  = df[col].shift(1).rolling(4).mean()
    f["roll_std_4"]   = df[col].shift(1).rolling(4).std()
    f["roll_mean_96"] = df[col].shift(1).rolling(96).mean()
    f["hour"]    = df.index.hour
    f["minute"]  = df.index.minute / 60
    f["dow"]     = df.index.dayofweek
    f["week"]    = df.index.isocalendar().week.astype(int)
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


def rolling_forecast(df_all, df_week, model_p, model_l, feat_cols_p, feat_cols_l):
    """
    1-step-ahead rolling forecast for every 15-min slot in df_week.
    Uses REAL past values (not predicted) → true rolling evaluation.
    """
    price_col = "da_price_de_eur_mwh"
    load_col  = "total_load_kw"
    pred_prices, pred_loads = [], []
    max_lag = 672

    for i, ts in enumerate(df_week.index):
        window_end   = df_all.index.get_loc(ts)
        window_start = max(0, window_end - max_lag - 200)
        local_df_p   = df_all[[price_col]].iloc[window_start:window_end]
        local_df_l   = df_all[[load_col]].iloc[window_start:window_end]

        feat_p = build_features(local_df_p, price_col)
        feat_l = build_features(local_df_l, load_col)

        if len(feat_p) == 0 or len(feat_l) == 0:
            pred_prices.append(float(df_week[price_col].iloc[i]))
            pred_loads.append(float(df_week[load_col].iloc[i]))
            continue

        row_p = feat_p.drop(columns="target").iloc[[-1]][feat_cols_p]
        row_l = feat_l.drop(columns="target").iloc[[-1]][feat_cols_l]

        pred_prices.append(float(model_p.predict(row_p)[0]))
        pred_loads.append(float(model_l.predict(row_l)[0]))

    return np.array(pred_prices), np.array(pred_loads)


def compute_metrics(actual, predicted, label):
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / (np.abs(actual) + 1e-6))) * 100
    return {"Series": label, "MAE": round(mae,2), "RMSE": round(rmse,2), "MAPE (%)": round(mape,1)}

# ═══════════════════════════════════════════════════════════════════════════════
#  GREEDY FORECAST-BASED DISPATCHER
# ═══════════════════════════════════════════════════════════════════════════════

def greedy_dispatch(predicted_prices, predicted_load,
                    bess_cap, P_AVAIL, eta_ch, eta_dis,
                    fcr_soc_lo, fcr_soc_hi, soc_init, dt):
    """
    Greedy dispatcher using only forecast info (no future look-ahead).
    Charge in bottom tercile, discharge in top tercile.
    Also discharges to shave demand peaks above 75th percentile.
    """
    T = len(predicted_prices)
    SoC    = np.zeros(T);  SoC[0] = soc_init * bess_cap
    P_ch   = np.zeros(T)
    P_dis  = np.zeros(T)
    soc_min = fcr_soc_lo * bess_cap
    soc_max = fcr_soc_hi * bess_cap
    p33  = np.percentile(predicted_prices, 33)
    p67  = np.percentile(predicted_prices, 67)
    peak_thresh = np.percentile(predicted_load, 75)

    for t in range(T - 1):
        soc = SoC[t]
        p   = predicted_prices[t]
        ld  = predicted_load[t]

        if ld > peak_thresh and soc > soc_min + P_AVAIL * dt / eta_dis:
            dis = min(P_AVAIL, (soc - soc_min) / (dt / eta_dis))
            P_dis[t] = dis
            SoC[t+1] = soc - dis * dt / eta_dis

        elif p < p33 and soc < soc_max - P_AVAIL * eta_ch * dt:
            ch = min(P_AVAIL, (soc_max - soc) / (eta_ch * dt))
            P_ch[t]  = ch
            SoC[t+1] = soc + ch * eta_ch * dt

        elif p > p67 and soc > soc_min + P_AVAIL * dt / eta_dis:
            dis = min(P_AVAIL, (soc - soc_min) / (dt / eta_dis))
            P_dis[t] = dis
            SoC[t+1] = soc - dis * dt / eta_dis

        else:
            SoC[t+1] = soc

        SoC[t+1] = np.clip(SoC[t+1], soc_min, soc_max)

    return P_ch, P_dis, SoC

# ═══════════════════════════════════════════════════════════════════════════════
#  MILP OPTIMIZER
# ═══════════════════════════════════════════════════════════════════════════════

def run_optimizer(T, dt, da_prices, load_kw,
                  bess_cap, bess_pwr, P_AVAIL,
                  eta_ch, eta_dis, fcr_soc_lo, fcr_soc_hi, soc_init,
                  demand_rate, degrad_cost, fcr_cap_fee, afrr_cap_fee,
                  fcr_pwr, afrr_pwr):
    m   = pyo.ConcreteModel()
    m.T = pyo.Set(initialize=range(T))
    m.price  = pyo.Param(m.T, initialize={t: float(da_prices[t]) for t in range(T)})
    m.demand = pyo.Param(m.T, initialize={t: float(load_kw[t])   for t in range(T)})
    m.P_ch   = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0, P_AVAIL))
    m.P_dis  = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0, P_AVAIL))
    m.SoC    = pyo.Var(m.T, domain=pyo.NonNegativeReals,
                       bounds=(fcr_soc_lo * bess_cap, fcr_soc_hi * bess_cap))
    m.u      = pyo.Var(m.T, domain=pyo.Binary)
    m.peak   = pyo.Var(domain=pyo.NonNegativeReals)

    def obj_rule(m):
        da  = sum(m.price[t]*(m.P_dis[t]-m.P_ch[t])*dt/1000 for t in m.T)
        ps  = (max(load_kw) - m.peak) * demand_rate / 4.33
        cap = fcr_cap_fee * fcr_pwr + afrr_cap_fee * afrr_pwr
        deg = sum(degrad_cost*(m.P_ch[t]+m.P_dis[t])*dt/1000 for t in m.T)
        return da + ps + cap - deg
    m.obj = pyo.Objective(rule=obj_rule, sense=pyo.maximize)

    m.init_soc  = pyo.Constraint(expr=m.SoC[0]   == soc_init * bess_cap)
    m.final_soc = pyo.Constraint(expr=m.SoC[T-1] == soc_init * bess_cap)

    def soc_dyn(m, t):
        if t == 0: return pyo.Constraint.Skip
        return m.SoC[t] == m.SoC[t-1] + eta_ch*m.P_ch[t-1]*dt - m.P_dis[t-1]*dt/eta_dis
    m.soc_dyn  = pyo.Constraint(m.T, rule=soc_dyn)

    def ch_bin(m, t):  return m.P_ch[t]  <= bess_pwr * m.u[t]
    def dis_bin(m, t): return m.P_dis[t] <= bess_pwr * (1 - m.u[t])
    m.ch_bin   = pyo.Constraint(m.T, rule=ch_bin)
    m.dis_bin  = pyo.Constraint(m.T, rule=dis_bin)

    def peak_con(m, t): return m.peak >= m.demand[t] - m.P_dis[t]
    m.peak_con = pyo.Constraint(m.T, rule=peak_con)

    results = SolverFactory("highs").solve(m, tee=False)
    P_ch_v  = np.array([pyo.value(m.P_ch[t])  for t in range(T)])
    P_dis_v = np.array([pyo.value(m.P_dis[t]) for t in range(T)])
    SoC_v   = np.array([pyo.value(m.SoC[t])   for t in range(T)])
    return P_ch_v, P_dis_v, SoC_v, str(results.solver.termination_condition)


def calc_revenue(da_prices, load_kw, P_ch, P_dis,
                 dt, demand_rate, degrad_cost,
                 fcr_cap_fee, afrr_cap_fee, fcr_pwr, afrr_pwr):
    T        = len(da_prices)
    net_load = load_kw - P_dis
    da_rev   = float(sum(da_prices[t]*(P_dis[t]-P_ch[t])*dt/1000 for t in range(T)))
    peak_b   = float(load_kw.max())
    peak_a   = float(net_load.max())
    ps_rev   = (peak_b - peak_a) * demand_rate / 4.33
    cap_rev  = fcr_cap_fee * fcr_pwr + afrr_cap_fee * afrr_pwr
    degrad   = float(sum(degrad_cost*(P_ch[t]+P_dis[t])*dt/1000 for t in range(T)))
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
    cw = st.slider("Calendar Week (2024)", min_value=2, max_value=52, value=21,
                   help="CW 2+ required (needs prior weeks for training)")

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
df_train = df_all[df_all["cw"] <  cw].copy()

if len(df_week) == 0:
    st.warning(f"No data for CW {cw}.")
    st.stop()
if len(df_train) < 672:
    st.warning("Need at least 1 prior week of data. Select CW ≥ 2.")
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

    # STEP 3: Rolling forecast
    with st.spinner(f"🔮 [3/3] Running 15-min rolling forecast for CW {cw}..."):
        pred_prices, pred_loads = rolling_forecast(
            df_all, df_week, model_p, model_l, feat_cols_p, feat_cols_l
        )
    pred_loads = np.clip(pred_loads, 0, None)

    # STEP 4: Greedy dispatch
    P_ch_fc, P_dis_fc, SoC_fc = greedy_dispatch(
        pred_prices, pred_loads,
        bess_cap, P_AVAIL, eta_ch, eta_dis,
        fcr_soc_lo, fcr_soc_hi, soc_init, dt
    )
    rev_fc = calc_revenue(da_prices, load_kw, P_ch_fc, P_dis_fc,
                          dt, demand_rate, degrad_cost,
                          fcr_cap_fee, afrr_cap_fee, fcr_pwr, afrr_pwr)
    st.success("✅ [3/3] Rolling forecast + greedy dispatch complete!")

    # Metrics
    m_price    = compute_metrics(da_prices, pred_prices, "DA Price (€/MWh)")
    m_load     = compute_metrics(load_kw, pred_loads, "Load (kW)")
    metrics_df = pd.DataFrame([m_price, m_load])
    efficiency = (rev_fc["net"] / rev_opt["net"] * 100) if rev_opt["net"] > 0 else 0

    st.divider()

    # ── KPI CARDS ─────────────────────────────────────────────────────────────
    st.subheader("📊 Results: Perfect Foresight vs Rolling Forecast")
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
        st.markdown("#### 🔮 XGBoost Rolling Forecast (Greedy)")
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
            subplot_titles=("Perfect Foresight (MILP)", "Forecast-Based Greedy Dispatch"),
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
        fig2.add_trace(go.Scatter(x=times, y=load_kw - P_dis_opt,
            name="After MILP", line=dict(width=2, color="#2ecc71"),
            fill="tonexty", fillcolor="rgba(46,204,113,0.1)"))
        fig2.add_trace(go.Scatter(x=times, y=load_kw - P_dis_fc,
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
        fig4.add_trace(go.Bar(name="Forecast Greedy", x=labels, y=vals_f,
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
                f"MAPE={m_price['MAPE (%)']:.1f}%)",
                f"Industrial Load — Actual vs Forecast  (MAE={m_load['MAE']:.1f} kW, "
                f"MAPE={m_load['MAPE (%)']:.1f}%)"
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
            f"💡 **Interpretation:** The XGBoost rolling forecast captures "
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