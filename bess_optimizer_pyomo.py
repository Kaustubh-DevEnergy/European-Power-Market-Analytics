# ═══════════════════════════════════════════════════════════════════════════════
#  Multi-Market BESS Optimizer
#  Pyomo MILP | DA Arbitrage + FCR + aFRR + Peak Shaving
#  Author: Kaustubh Jagtap | Uses real 2024 German market data
# ═══════════════════════════════════════════════════════════════════════════════
#
#  INSTALL REQUIREMENTS:
#    pip install pyomo highspy pandas numpy plotly kaleido
#
# ═══════════════════════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import pyomo.environ as pyo
from pyomo.opt import SolverFactory
import plotly.graph_objects as go
import os, warnings
warnings.filterwarnings("ignore")

os.makedirs("output", exist_ok=True)

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DATA_PATH   = "Data/Clean_data/master_2024.csv"
DEMO_START  = "2024-01-01"
DEMO_END    = "2024-01-07 23:45"   # 7-day demo (672 timesteps)
SOLVER_NAME = "highs"              # pip install highspy

# ─── BATTERY PARAMETERS ───────────────────────────────────────────────────────
BESS_CAP_KWH = 500.0   # kWh  nameplate capacity
BESS_PWR_KW  = 100.0   # kW   max charge/discharge power
ETA_CH       = 0.95    # charge efficiency
ETA_DIS      = 0.95    # discharge efficiency
FCR_SOC_LO   = 0.40    # FCR symmetric band lower (40%)
FCR_SOC_HI   = 0.60    # FCR symmetric band upper (60%)
FCR_PWR_KW   = 10.0    # kW reserved for FCR
AFRR_PWR_KW  = 10.0    # kW reserved for aFRR
SOC_INIT     = 0.50    # initial SoC 50%

# ─── ECONOMIC PARAMETERS ──────────────────────────────────────────────────────
DEMAND_RATE  = 15.0    # €/kW/month  peak demand tariff
DEGRAD_COST  = 0.05    # €/kWh       cycling degradation
FCR_CAP_FEE  = 8.0     # €/kW/week   FCR capacity payment
AFRR_CAP_FEE = 5.0     # €/kW/week   aFRR capacity payment
BIG_M        = BESS_PWR_KW

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_PATH, parse_dates=["time"]).set_index("time")
df = df[DEMO_START:DEMO_END].copy()

T  = len(df)
dt = 0.25  # hours (15-min resolution)

da_prices = df["da_price_de_eur_mwh"].values.astype(float)
load_kw   = df["total_load_kw"].values.astype(float)

print(f"Period   : {DEMO_START} → {DEMO_END}")
print(f"Timesteps: {T}  ({T*dt:.0f} hours)")
print(f"DA price : {da_prices.min():.1f} – {da_prices.max():.1f} €/MWh")
print(f"Load     : {load_kw.min():.1f} – {load_kw.max():.1f} kW")

# max available power after FCR + aFRR reserve
P_AVAIL = BESS_PWR_KW - FCR_PWR_KW - AFRR_PWR_KW  # 80 kW

# ═══════════════════════════════════════════════════════════════════════════════
#  PYOMO MILP MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print("\nBuilding Pyomo MILP model...")
m = pyo.ConcreteModel(name="BESS_MultiMarket")

# ── Sets ──────────────────────────────────────────────────────────────────────
m.T = pyo.Set(initialize=range(T))

# ── Parameters ────────────────────────────────────────────────────────────────
m.price = pyo.Param(m.T, initialize={t: float(da_prices[t]) for t in range(T)})
m.demand  = pyo.Param(m.T, initialize={t: float(load_kw[t])   for t in range(T)})

# ── Decision Variables ────────────────────────────────────────────────────────
m.P_ch  = pyo.Var(m.T, domain=pyo.NonNegativeReals,
                  bounds=(0, P_AVAIL),
                  doc="Charge power kW")

m.P_dis = pyo.Var(m.T, domain=pyo.NonNegativeReals,
                  bounds=(0, P_AVAIL),
                  doc="Discharge power kW")

m.SoC   = pyo.Var(m.T, domain=pyo.NonNegativeReals,
                  bounds=(FCR_SOC_LO * BESS_CAP_KWH,
                          FCR_SOC_HI * BESS_CAP_KWH),
                  doc="State of charge kWh")

m.u     = pyo.Var(m.T, domain=pyo.Binary,
                  doc="1=charging  0=discharging")

m.peak  = pyo.Var(domain=pyo.NonNegativeReals,
                  doc="Peak net demand kW")

# ── Objective: Maximise net weekly revenue ────────────────────────────────────
def obj_rule(m):
    # Front-of-meter: DA price arbitrage
    da_arb = sum(
        m.price[t] * (m.P_dis[t] - m.P_ch[t]) * dt / 1000
        for t in m.T
    )
    # Back-of-meter: peak demand charge reduction
    peak_saving = (max(load_kw) - m.peak) * DEMAND_RATE / 4.33

    # Capacity market: FCR + aFRR standing fees
    capacity_rev = FCR_CAP_FEE * FCR_PWR_KW + AFRR_CAP_FEE * AFRR_PWR_KW

    # Cost: battery cycling degradation
    degradation = sum(
        DEGRAD_COST * (m.P_ch[t] + m.P_dis[t]) * dt
        for t in m.T
    )
    return da_arb + peak_saving + capacity_rev - degradation

m.obj = pyo.Objective(rule=obj_rule, sense=pyo.maximize)

# ── Constraints ───────────────────────────────────────────────────────────────

# 1. Initial SoC
m.init_soc = pyo.Constraint(
    expr=m.SoC[0] == SOC_INIT * BESS_CAP_KWH
)

# 2. SoC dynamics — energy balance at every timestep
def soc_dyn(m, t):
    if t == 0:
        return pyo.Constraint.Skip
    return m.SoC[t] == (
        m.SoC[t-1]
        + ETA_CH * m.P_ch[t-1] * dt
        - m.P_dis[t-1] * dt / ETA_DIS
    )
m.soc_dyn = pyo.Constraint(m.T, rule=soc_dyn)

# 3. Mutual exclusion — binary big-M
#    No simultaneous charging AND discharging
def ch_binary(m, t):
    return m.P_ch[t] <= BIG_M * m.u[t]
m.ch_bin = pyo.Constraint(m.T, rule=ch_binary)

def dis_binary(m, t):
    return m.P_dis[t] <= BIG_M * (1 - m.u[t])
m.dis_bin = pyo.Constraint(m.T, rule=dis_binary)

# 4. Linearised peak demand tracking
def peak_con(m, t):
    return m.peak >= m.demand[t] - m.P_dis[t] + m.P_ch[t]
m.peak_con = pyo.Constraint(m.T, rule=peak_con)

# 5. Cyclic constraint — battery ends where it started
m.final_soc = pyo.Constraint(
    expr=m.SoC[T-1] == SOC_INIT * BESS_CAP_KWH
)

# 6. No power in the last step, because no later SoC would record it
m.last_step = pyo.Constraint(expr=m.P_ch[T-1] + m.P_dis[T-1] == 0)

# ─── SOLVE ────────────────────────────────────────────────────────────────────
print(f"Solving with {SOLVER_NAME}  ({T} timesteps | {T} binary vars)...")
solver = SolverFactory(SOLVER_NAME)

if not solver.available():
    raise RuntimeError(
        f"Solver '{SOLVER_NAME}' not found.\n"
        "Run:  pip install highspy\n"
        "Or:   conda install -c conda-forge glpk   (use SOLVER_NAME='glpk')"
    )

results = solver.solve(m, tee=False)
print(f"Status      : {results.solver.status}")
print(f"Termination : {results.solver.termination_condition}")

# ─── EXTRACT RESULTS ──────────────────────────────────────────────────────────
P_ch_v  = np.array([pyo.value(m.P_ch[t])  for t in range(T)])
P_dis_v = np.array([pyo.value(m.P_dis[t]) for t in range(T)])
SoC_v   = np.array([pyo.value(m.SoC[t])   for t in range(T)])
net_load = load_kw - P_dis_v + P_ch_v

# ─── KPIs ─────────────────────────────────────────────────────────────────────
da_rev_w   = float(sum(da_prices[t]*(P_dis_v[t]-P_ch_v[t])*dt/1000 for t in range(T)))
peak_before= float(load_kw.max())
peak_after = float(net_load.max())
peak_sav_w = (peak_before - peak_after) * DEMAND_RATE / 4.33
fcr_w      = FCR_CAP_FEE  * FCR_PWR_KW
afrr_w     = AFRR_CAP_FEE * AFRR_PWR_KW
degrad_w   = float(sum(DEGRAD_COST*(P_ch_v[t]+P_dis_v[t])*dt for t in range(T)))
net_w      = da_rev_w + peak_sav_w + fcr_w + afrr_w - degrad_w

print(f"""
╔═══════════════════════════════════════════════╗
║   BESS OPTIMIZER RESULTS — {DEMO_START[:7]}         ║
║   {int(BESS_CAP_KWH)} kWh / {int(BESS_PWR_KW)} kW | FCR+aFRR Reserved     ║
╠═══════════════════════════════════════════════╣
║  DA Arbitrage:        €{da_rev_w:>8.2f}            ║
║  Peak Shaving:        €{peak_sav_w:>8.2f}            ║
║  FCR Capacity Fee:    €{fcr_w:>8.2f}            ║
║  aFRR Capacity Fee:   €{afrr_w:>8.2f}            ║
║  Degradation Cost:   -€{degrad_w:>8.2f}            ║
╠═══════════════════════════════════════════════╣
║  WEEKLY NET REVENUE:  €{net_w:>8.2f}            ║
║  ANNUAL PROJECTION:   €{net_w*52:>10,.0f}          ║
╠═══════════════════════════════════════════════╣
║  Peak Before: {peak_before:>6.1f} kW                    ║
║  Peak After:  {peak_after:>6.1f} kW                    ║
║  Reduction:   {peak_before-peak_after:>6.1f} kW ({100*(peak_before-peak_after)/peak_before:.1f}%)          ║
╚═══════════════════════════════════════════════╝
""")

# ─── SAVE CSV ─────────────────────────────────────────────────────────────────
res_df = pd.DataFrame({
    "time"             : df.index,
    "da_price_eur_mwh" : da_prices,
    "load_kw"          : load_kw,
    "P_charge_kw"      : P_ch_v,
    "P_discharge_kw"   : P_dis_v,
    "SoC_kwh"          : SoC_v,
    "SoC_pct"          : SoC_v / BESS_CAP_KWH * 100,
    "net_load_kw"      : net_load,
})
res_df.to_csv("output/bess_optimization_results.csv", index=False)
print("Results  → output/bess_optimization_results.csv")

# ═══════════════════════════════════════════════════════════════════════════════
#  CHARTS
# ═══════════════════════════════════════════════════════════════════════════════
day1 = res_df[res_df["time"].dt.date == res_df["time"].dt.date.iloc[0]].copy()

# ── Chart 1: Dispatch vs DA Price (Day 1) ────────────────────────────────────
fig1 = go.Figure()
fig1.add_trace(go.Bar(
    x=day1["time"], y=-day1["P_charge_kw"],
    name="Charging (buy cheap)", opacity=0.8))
fig1.add_trace(go.Bar(
    x=day1["time"], y=day1["P_discharge_kw"],
    name="Discharging (sell peak)", opacity=0.8))
fig1.add_trace(go.Scatter(
    x=day1["time"], y=day1["da_price_eur_mwh"],
    name="DA Price (€/MWh)", mode="lines",
    line=dict(width=2.5, dash="dot"), yaxis="y2"))
fig1.update_layout(
    title={"text": "BESS Charges Cheap, Discharges at Peak (Jan 1)<br>"
           "<span style='font-size:16px;font-weight:normal;'>"
           "500kWh/100kW | FCR+aFRR Reserved | EPEX DA 2024</span>"},
    barmode="overlay",
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
    yaxis=dict(title_text="BESS Power (kW)"),
    yaxis2=dict(title_text="Price (€/MWh)", overlaying="y",
                side="right", showgrid=False),
)
fig1.update_xaxes(title_text="Time")
fig1.write_image("output/chart1_dispatch.png")
print("Chart 1  → output/chart1_dispatch.png")

# ── Chart 2: Peak Shaving (full week) ────────────────────────────────────────
fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=res_df["time"], y=res_df["load_kw"],
    name="Load without BESS", line=dict(width=1.5)))
fig2.add_trace(go.Scatter(
    x=res_df["time"], y=res_df["net_load_kw"],
    name="Load with BESS", line=dict(width=2),
    fill="tonexty", fillcolor="rgba(100,200,100,0.15)"))
fig2.add_hline(y=peak_before, line_dash="dash",
    annotation_text=f"Peak before: {peak_before:.0f} kW")
fig2.add_hline(y=peak_after, line_dash="dash",
    annotation_text=f"Peak after: {peak_after:.0f} kW")
fig2.update_layout(
    title={"text": f"Peak Shaving: {peak_before-peak_after:.0f} kW Reduction "
           f"({100*(peak_before-peak_after)/peak_before:.0f}%) Jan 1-7<br>"
           "<span style='font-size:16px;font-weight:normal;'>"
           f"Behind-the-Meter C&I | €{peak_sav_w:.0f}/week Demand Charge Savings</span>"},
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
)
fig2.update_xaxes(title_text="Time")
fig2.update_yaxes(title_text="Load (kW)")
fig2.write_image("output/chart2_peak_shaving.png")
print("Chart 2  → output/chart2_peak_shaving.png")

# ── Chart 3: Annual Value Stack ───────────────────────────────────────────────
labels = ["DA Arbitrage", "Peak Shaving", "FCR Reserve", "aFRR Reserve", "Degradation"]
values = [da_rev_w*52, peak_sav_w*52, fcr_w*52, afrr_w*52, -degrad_w*52]

fig3 = go.Figure()
fig3.add_trace(go.Bar(
    x=labels, y=values,
    text=[f"€{v:,.0f}" for v in values],
    textposition="outside"))
fig3.add_hline(y=net_w*52, line_dash="dot",
    annotation_text=f"Net: €{net_w*52:,.0f}/yr")
fig3.update_layout(
    title={"text": f"Value Stack: €{net_w*52:,.0f}/yr | 500kWh BESS (2024 DE)<br>"
           "<span style='font-size:16px;font-weight:normal;'>"
           "DA Arbitrage + FCR + aFRR + Peak Shaving | Front & Back of Meter</span>"},
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
)
fig3.update_xaxes(title_text="Revenue Stream")
fig3.update_yaxes(title_text="Annual Revenue (€)")
fig3.update_traces(cliponaxis=False)
fig3.write_image("output/chart3_value_stack.png")
print("Chart 3  → output/chart3_value_stack.png")
print("\n✅ Done! All results in /output folder.")
