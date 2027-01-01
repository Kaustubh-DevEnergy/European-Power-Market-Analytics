# European Power Market Analytics & BESS Optimization Suite

How much can a battery earn in the German power market, and how much of that survives when prices and load have to be forecast? This project answers both questions with a mixed-integer optimizer, an XGBoost day-ahead forecast and 2024 market data for Germany/Luxembourg.

Developed by **Kaustubh Jagtap** (TH Ingolstadt).

![Peak shaving result](output/chart2_peak_shaving.png)

## Example result

500 kWh / 100 kW battery at an industrial site, 1-7 January 2024, perfect foresight:

| Item | Value |
| --- | --- |
| Net revenue | €348 per week |
| Peak shaving | €234 (peak load 624 kW to 557 kW) |
| FCR and aFRR capacity fees | €130 |
| Day-ahead arbitrage | €14 |
| Battery wear | -€29 |

With real forecasts instead of perfect foresight, revenue falls sharply, mostly because load forecast errors reduce or reverse the peak-shaving benefit. Some weeks become negative. `bess_forcast_app.py` shows this gap for any week.

## What is included

| File | Purpose |
| --- | --- |
| `bess_optimizer_pyomo.py` | Runs the optimizer for one week and saves results and charts |
| `bess_app.py` | Streamlit app: choose the week, battery size and prices |
| `bess_forcast_app.py` | Streamlit app: compares perfect foresight with a day-ahead forecast |
| `Cleaners/`, `src/` | Data cleaning, merging and summary scripts |
| `notebooks/` | Exploratory data analysis |

## How the model works

- **Optimizer:** Pyomo MILP solved with HiGHS, in 15-minute steps
- **Revenue:** day-ahead arbitrage, peak shaving, and fixed capacity fees for FCR and aFRR
- **Battery:** charge and discharge efficiency, state-of-charge band for FCR, wear cost per kWh
- **Forecast:** XGBoost trained on earlier weeks only, using only values known when day-ahead bids are due
- **Forecast-based dispatch:** one MILP per day, based on that day's forecast and evaluated against actual prices and load

## Limits

- FCR and aFRR power is a fixed reservation. Activation energy is not modelled.
- Fees and the demand tariff are input assumptions, not market results.
- Annual values are one week multiplied by 52, so they are only indicative.
- Day-ahead prices are hourly and repeated for each 15-minute step.

## Run it

```bash
git clone https://github.com/Kaustubh-DevEnergy/European-Power-Market-Analytics.git
cd European-Power-Market-Analytics
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

python bess_optimizer_pyomo.py
streamlit run bess_app.py
streamlit run bess_forcast_app.py
```

Run all commands from the repository folder. Saving the charts needs Google Chrome.

## Data

- Day-ahead prices and balancing energy for Germany/Luxembourg, 2024
- Weather: solar radiation and temperature, 2024
- Load: 30 industrial load profiles and VDEW standard residential profiles

The data belongs to its original publishers and is not covered by the MIT License.

## License

The code is available under the [MIT License](LICENSE).
