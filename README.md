# European Power Market Analytics & BESS Optimization Suite

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)](https://streamlit.io/)
[![Pyomo](https://img.shields.io/badge/Pyomo-Optimization-orange.svg)](http://www.pyomo.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-grade energy analytics and multi-market optimization platform for **Battery Energy Storage Systems (BESS)** and **Utility-Scale Hybrid Solar + Storage** in the European power market (focusing on Germany/Luxembourg DE/LU 2024). 

Developed by **Kaustubh Jagtap** (TH Ingolstadt).

---

## 🚀 Core Applications & Scripts

The project includes four main Python execution modules for interactive analytics, machine learning forecasting, and mathematical optimization:

1. **`utilityscale_app.py`** — **Utility-Scale Hybrid Solar + BESS Streamlit Dashboard**
   - Front-of-meter solar & storage optimization combining Day-Ahead Arbitrage, FCR (Frequency Containment Reserve), aFRR (automatic Frequency Restoration Reserve), and peak shaving using real 2024 German market data.
2. **`bess_app.py`** — **Interactive Multi-Market BESS Optimizer**
   - Streamlit application running Pyomo MILP optimization for battery storage dispatch across multiple revenue streams.
3. **`bess_forcast_app.py`** — **BESS Optimizer with Rolling XGBoost Forecast**
   - Advanced Streamlit application integrating machine learning price forecasting (XGBoost) with rolling Pyomo optimization.
4. **`bess_optimizer_pyomo.py`** — **Headless Pyomo MILP Optimization Script**
   - Standalone mathematical optimization script leveraging `highspy` solver to compute optimal battery dispatch schedules and export results (`output/bess_optimization_results.csv`).

---

## 🗂️ Project Repository Structure

```text
european-power-market-analytics/
├── bess_app.py                 # Interactive Multi-Market BESS Streamlit App
├── bess_forcast_app.py         # BESS Optimizer + Rolling XGBoost Forecast App
├── bess_optimizer_pyomo.py     # Standalone Pyomo MILP Optimization Script
├── utilityscale_app.py         # Utility-Scale Hybrid Solar + BESS Dashboard
├── data/
│   ├── Raw_data/               # Raw CSVs, Excel profiles, docs (weather, prices, load)
│   └── Clean_data/             # Cleaned 15-min master dataset (master_2024.csv)
├── notebooks/                  # Exploratory Data Analysis Jupyter notebooks
│   └── 01_exploratory_data_analysis.ipynb
├── src/                        # Modular helper scripts & EDA summary
│   └── eda_summary.py
├── requirements.txt            # Python dependencies
└── .gitignore                  # Git ignore rules
```

---

## 📋 Data Sources & Description

- **Day-Ahead Electricity Prices (`da_prices_2024.csv`):** EPEX SPOT hourly/15-minute clearing prices for DE/LU and neighboring bidding zones.
- **Weather & Solar Radiation (`weather_2024.csv`):** Shortwave/direct solar radiation ($W/m^2$) and 2m temperature.
- **Industrial & Residential Load (`industry_load.csv`, `Reprasentative_Profile_VDEW.xls`):** 15-minute consumption curves across 30 industrial sectors (`LG 01`–`LG 30`) and standard VDEW residential profiles.
- **Balancing Energy (`balancing_energy_2024.csv`):** Upward/downward activation volumes and balancing prices.

---

## ⚙️ Installation & Usage

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/your-username/European-Power-Market-Analytics-2024.git
cd European-Power-Market-Analytics-2024

python -m venv .venv
# Activate virtual environment:
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboards
Launch any of the interactive web applications:
```bash
streamlit run utilityscale_app.py
# or
streamlit run bess_app.py
# or
streamlit run bess_forcast_app.py
```

### 3. Run Headless Optimization via Pyomo
Execute the MILP optimization model directly in the terminal:
```bash
python bess_optimizer_pyomo.py
```

---

## 📝 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
