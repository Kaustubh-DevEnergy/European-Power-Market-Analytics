# ═══════════════════════════════════════════════════════════════════════════════
#  Interactive Multi-Market BESS Optimizer
#  Streamlit App | Pyomo MILP | DA Arbitrage + FCR + aFRR + Peak Shaving
#  Author: Kaustubh Jagtap
# ═══════════════════════════════════════════════════════════════════════════════
#
#  INSTALL:
#    pip install streamlit pyomo highspy pandas numpy plotly
#
#  RUN:
#    streamlit run bess_streamlit_app.py
#
# ═══════════════════════════════════════════════════════════════════════════════

from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import pyomo.environ as pyo
from pyomo.opt import SolverFactory
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Market BESS Optimizer",
    page_icon="🔋",
    layout="wide"
)

# ─── HEADER ───────────────────────────────────────────────────────────────────
st.title("🔋 Multi-Market BESS Optimizer")
st.markdown(
    "**MILP optimization** across DA Arbitrage · FCR · aFRR · Peak Shaving "
    "| Real 2024 German market data | Pyomo + HiGHS"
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

# ─── SIDEBAR — CONTROLS ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Parameters")

    st.subheader("📅 Time Period")
    cw = st.slider("Calendar Week (2024)", min_value=1, max_value=52, value=1,
                   help="Select ISO calendar week to optimize")

    st.subheader("🔋 Battery")
    bess_cap  = st.slider("Capacity (kWh)",          100,  2000, 500,  step=50)
    bess_pwr  = st.slider("Max Power (kW)",           50,   500,  100,  step=10)
    eta_ch    = st.slider("Charge Efficiency (%)",    80,   99,   95)  / 100
    eta_dis   = st.slider("Discharge Efficiency (%)", 80,   99,   95)  / 100
    soc_init  = st.slider("Initial SoC (%)",          20,   80,   50)  / 100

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

    run_btn = st.button("▶ Run Optimizer", type="primary", use_container_width=True)

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
try:
    df_all = load_master_data(DATA_PATH)
except Exception as e:
    st.error(f"❌ Could not load data: {e}")
    st.stop()

df_week = df_all[df_all["cw"] == cw].copy()
if len(df_week) == 0:
    st.warning(f"No data for CW {cw}.")
    st.stop()

T         = len(df_week)
dt        = 0.25
da_prices = df_week["da_price_de_eur_mwh"].values.astype(float)
load_kw   = df_week["total_load_kw"].values.astype(float)
P_AVAIL   = bess_pwr - fcr_pwr - afrr_pwr

# ─── DATA PREVIEW METRICS ─────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
week_start = df_week.index[0].strftime("%d %b")
week_end   = df_week.index[-1].strftime("%d %b %Y")
col1.metric("📅 Period",          f"CW {cw}  ({week_start} – {week_end})")
col2.metric("⚡ DA Price Range",  f"{da_prices.min():.0f} – {da_prices.max():.0f} €/MWh")
col3.metric("🏭 Peak Load",       f"{load_kw.max():.0f} kW")
col4.metric("🔋 Available Power", f"{P_AVAIL:.0f} kW  (after FCR+aFRR)")

st.divider()

# ─── OPTIMIZER FUNCTION ───────────────────────────────────────────────────────
def run_optimizer(T, dt, da_prices, load_kw,
                  bess_cap, bess_pwr, P_AVAIL,
                  eta_ch, eta_dis,
                  fcr_soc_lo, fcr_soc_hi, soc_init,
                  demand_rate, degrad_cost,
                  fcr_cap_fee, afrr_cap_fee,
                  fcr_pwr, afrr_pwr):

    m = pyo.ConcreteModel()
    m.T = pyo.Set(initialize=range(T))

    m.price  = pyo.Param(m.T, initialize={t: float(da_prices[t]) for t in range(T)})
    m.demand = pyo.Param(m.T, initialize={t: float(load_kw[t])   for t in range(T)})

    m.P_ch  = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0, P_AVAIL))
    m.P_dis = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0, P_AVAIL))
    m.SoC   = pyo.Var(m.T, domain=pyo.NonNegativeReals,
                      bounds=(fcr_soc_lo * bess_cap, fcr_soc_hi * bess_cap))
    m.u     = pyo.Var(m.T, domain=pyo.Binary)
    m.peak  = pyo.Var(domain=pyo.NonNegativeReals)

    # Objective
    def obj_rule(m):
        da_arb      = sum(m.price[t] * (m.P_dis[t] - m.P_ch[t]) * dt / 1000
                          for t in m.T)
        peak_saving = (max(load_kw) - m.peak) * demand_rate / 4.33
        cap_rev     = fcr_cap_fee * fcr_pwr + afrr_cap_fee * afrr_pwr
        degrad      = sum(degrad_cost * (m.P_ch[t] + m.P_dis[t]) * dt
                          for t in m.T)
        return da_arb + peak_saving + cap_rev - degrad

    m.obj = pyo.Objective(rule=obj_rule, sense=pyo.maximize)

    # Initial SoC
    m.init_soc  = pyo.Constraint(expr=m.SoC[0] == soc_init * bess_cap)

    # Cyclic: end = start (no energy gaming)
    m.final_soc = pyo.Constraint(expr=m.SoC[T-1] == soc_init * bess_cap)
    # No power in the last step, because no later SoC would record it
    m.last_step = pyo.Constraint(expr=m.P_ch[T-1] + m.P_dis[T-1] == 0)

    # SoC dynamics
    def soc_dyn(m, t):
        if t == 0:
            return pyo.Constraint.Skip
        return m.SoC[t] == (m.SoC[t-1]
                             + eta_ch  * m.P_ch[t-1]  * dt
                             - m.P_dis[t-1] * dt / eta_dis)
    m.soc_dyn = pyo.Constraint(m.T, rule=soc_dyn)

    # Binary mutual exclusion: no simultaneous charge + discharge
    def ch_bin(m, t):
        return m.P_ch[t] <= bess_pwr * m.u[t]
    def dis_bin(m, t):
        return m.P_dis[t] <= bess_pwr * (1 - m.u[t])
    m.ch_bin  = pyo.Constraint(m.T, rule=ch_bin)
    m.dis_bin = pyo.Constraint(m.T, rule=dis_bin)

    # Linearised peak demand tracking
    def peak_con(m, t):
        return m.peak >= m.demand[t] - m.P_dis[t] + m.P_ch[t]
    m.peak_con = pyo.Constraint(m.T, rule=peak_con)

    # Solve
    solver  = SolverFactory("highs")
    results = solver.solve(m, tee=False)

    P_ch_v  = np.array([pyo.value(m.P_ch[t])  for t in range(T)])
    P_dis_v = np.array([pyo.value(m.P_dis[t]) for t in range(T)])
    SoC_v   = np.array([pyo.value(m.SoC[t])   for t in range(T)])

    return P_ch_v, P_dis_v, SoC_v, str(results.solver.termination_condition)

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN PANEL
# ═══════════════════════════════════════════════════════════════════════════════
if run_btn:

    if P_AVAIL <= 0:
        st.error("❌ FCR + aFRR reserves exceed battery power! Reduce reserves.")
        st.stop()

    with st.spinner(f"⚙️ Solving MILP for CW {cw}  ({T} timesteps · {T} binary vars)..."):
        P_ch_v, P_dis_v, SoC_v, status = run_optimizer(
            T, dt, da_prices, load_kw,
            bess_cap, bess_pwr, P_AVAIL,
            eta_ch, eta_dis,
            fcr_soc_lo, fcr_soc_hi, soc_init,
            demand_rate, degrad_cost,
            fcr_cap_fee, afrr_cap_fee,
            fcr_pwr, afrr_pwr
        )

    net_load   = load_kw - P_dis_v + P_ch_v
    da_rev     = float(sum(da_prices[t]*(P_dis_v[t]-P_ch_v[t])*dt/1000 for t in range(T)))
    peak_before= float(load_kw.max())
    peak_after = float(net_load.max())
    peak_sav   = (peak_before - peak_after) * demand_rate / 4.33
    fcr_rev    = fcr_cap_fee  * fcr_pwr
    afrr_rev   = afrr_cap_fee * afrr_pwr
    degrad     = float(sum(degrad_cost*(P_ch_v[t]+P_dis_v[t])*dt for t in range(T)))
    net_w      = da_rev + peak_sav + fcr_rev + afrr_rev - degrad

    st.success(f"✅ Solver: {status}  |  CW {cw}")

    # ── KPI CARDS ─────────────────────────────────────────────────────────────
    st.subheader("📊 Weekly Results")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("💰 Net Revenue",  f"€{net_w:,.0f}",      f"≈ €{net_w*52:,.0f}/yr")
    k2.metric("⚡ DA Arbitrage", f"€{da_rev:,.0f}")
    k3.metric("🏭 Peak Shaving", f"€{peak_sav:,.0f}",
              f"{peak_before-peak_after:.0f} kW  ({100*(peak_before-peak_after)/peak_before:.0f}%)")
    k4.metric("📡 FCR Fee",      f"€{fcr_rev:,.0f}")
    k5.metric("📡 aFRR Fee",     f"€{afrr_rev:,.0f}")
    k6.metric("⚠️ Degradation", f"-€{degrad:,.2f}")

    st.divider()

    # ── TABS ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "⚡ Dispatch vs DA Price",
        "🏭 Peak Shaving",
        "🔋 State of Charge",
        "💰 Value Stack"
    ])

    times = df_week.index

    # Tab 1 — Dispatch vs Price
    with tab1:
        fig1 = go.Figure()
        fig1.add_trace(go.Bar(
            x=times, y=-P_ch_v,
            name="Charging (buy cheap)", opacity=0.8))
        fig1.add_trace(go.Bar(
            x=times, y=P_dis_v,
            name="Discharging (sell peak)", opacity=0.8))
        fig1.add_trace(go.Scatter(
            x=times, y=da_prices,
            name="DA Price (€/MWh)", mode="lines",
            line=dict(width=2, dash="dot"), yaxis="y2"))
        fig1.update_layout(
            title=f"BESS Dispatch vs DA Prices — CW {cw}",
            barmode="overlay", height=500,
            legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
            yaxis=dict(title="BESS Power (kW)"),
            yaxis2=dict(title="DA Price (€/MWh)",
                        overlaying="y", side="right", showgrid=False),
        )
        fig1.update_xaxes(title="Time")
        st.plotly_chart(fig1, use_container_width=True)

    # Tab 2 — Peak Shaving
    with tab2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=times, y=load_kw,
            name="Load without BESS", line=dict(width=1.5)))
        fig2.add_trace(go.Scatter(
            x=times, y=net_load,
            name="Load with BESS", line=dict(width=2),
            fill="tonexty", fillcolor="rgba(100,200,100,0.15)"))
        fig2.add_hline(y=peak_before, line_dash="dash",
            annotation_text=f"Before: {peak_before:.0f} kW")
        fig2.add_hline(y=peak_after,  line_dash="dash",
            annotation_text=f"After:  {peak_after:.0f} kW")
        fig2.update_layout(
            title=(f"Peak Shaving: {peak_before-peak_after:.0f} kW Reduction "
                   f"({100*(peak_before-peak_after)/peak_before:.0f}%) — CW {cw}"),
            height=500,
            legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
        )
        fig2.update_xaxes(title="Time")
        fig2.update_yaxes(title="Load (kW)")
        st.plotly_chart(fig2, use_container_width=True)

    # Tab 3 — State of Charge
    with tab3:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=times, y=SoC_v / bess_cap * 100,
            name="SoC (%)", mode="lines", line=dict(width=2),
            fill="tozeroy", fillcolor="rgba(52,152,219,0.15)"))
        fig3.add_hline(y=fcr_soc_lo * 100, line_dash="dash",
            line_color="orange",
            annotation_text=f"FCR min {fcr_soc_lo*100:.0f}%")
        fig3.add_hline(y=fcr_soc_hi * 100, line_dash="dash",
            line_color="orange",
            annotation_text=f"FCR max {fcr_soc_hi*100:.0f}%")
        fig3.update_layout(
            title=(f"State of Charge — CW {cw} | "
                   f"FCR Band [{fcr_soc_lo*100:.0f}% – {fcr_soc_hi*100:.0f}%]"),
            height=500,
            yaxis=dict(range=[0, 100], title="SoC (%)"),
        )
        fig3.update_xaxes(title="Time")
        st.plotly_chart(fig3, use_container_width=True)

    # Tab 4 — Value Stack
    with tab4:
        col_w, col_a = st.columns(2)

        labels = ["DA Arbitrage", "Peak Shaving", "FCR", "aFRR", "Degradation"]

        with col_w:
            vals_w = [da_rev, peak_sav, fcr_rev, afrr_rev, -degrad]
            fig4w  = go.Figure(go.Bar(
                x=labels, y=vals_w,
                text=[f"€{v:,.0f}" for v in vals_w],
                textposition="outside"))
            fig4w.add_hline(y=net_w, line_dash="dot",
                annotation_text=f"Net: €{net_w:,.0f}")
            fig4w.update_layout(
                title=f"Weekly Value Stack — CW {cw}", height=450)
            fig4w.update_yaxes(title="Revenue (€)")
            st.plotly_chart(fig4w, use_container_width=True)

        with col_a:
            vals_a = [da_rev*52, peak_sav*52, fcr_rev*52, afrr_rev*52, -degrad*52]
            fig4a  = go.Figure(go.Bar(
                x=labels, y=vals_a,
                text=[f"€{v:,.0f}" for v in vals_a],
                textposition="outside"))
            fig4a.add_hline(y=net_w*52, line_dash="dot",
                annotation_text=f"Net: €{net_w*52:,.0f}/yr")
            fig4a.update_layout(
                title=f"Annual Projection (×52) — CW {cw}", height=450)
            fig4a.update_yaxes(title="Annual Revenue (€)")
            st.plotly_chart(fig4a, use_container_width=True)

    # ── DOWNLOAD RESULTS ──────────────────────────────────────────────────────
    st.divider()
    res_df = pd.DataFrame({
        "time"             : times,
        "da_price_eur_mwh" : da_prices,
        "load_kw"          : load_kw,
        "P_charge_kw"      : P_ch_v,
        "P_discharge_kw"   : P_dis_v,
        "SoC_kwh"          : SoC_v,
        "SoC_pct"          : SoC_v / bess_cap * 100,
        "net_load_kw"      : net_load,
    })
    csv = res_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"⬇️ Download Results CSV — CW {cw}",
        data=csv,
        file_name=f"bess_results_CW{cw:02d}.csv",
        mime="text/csv",
        use_container_width=True
    )

# ─── PREVIEW (before running) ─────────────────────────────────────────────────
else:
    st.info("👈 Configure parameters in the sidebar and click **▶ Run Optimizer**")
    st.subheader(f"📅 CW {cw} Data Preview")

    col_p1, col_p2 = st.columns(2)

    with col_p1:
        fp = go.Figure()
        fp.add_trace(go.Scatter(
            x=df_week.index, y=da_prices, mode="lines",
            name="DA Price", line=dict(width=1.5),
            fill="tozeroy", fillcolor="rgba(52,152,219,0.15)"))
        fp.update_layout(title=f"DA Prices — CW {cw}", height=320)
        fp.update_xaxes(title="Time")
        fp.update_yaxes(title="Price (€/MWh)")
        st.plotly_chart(fp, use_container_width=True)

    with col_p2:
        fl = go.Figure()
        fl.add_trace(go.Scatter(
            x=df_week.index, y=load_kw, mode="lines",
            name="Industrial Load", line=dict(width=1.5),
            fill="tozeroy", fillcolor="rgba(231,76,60,0.15)"))
        fl.update_layout(title=f"Industrial Load — CW {cw}", height=320)
        fl.update_xaxes(title="Time")
        fl.update_yaxes(title="Load (kW)")
        st.plotly_chart(fl, use_container_width=True)
