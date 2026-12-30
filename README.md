# Bike Rental Demand Forecaster

**[Open the Streamlit forecast dashboard](https://tharun-bike-demand-forecast.onrender.com/)** · [Deployed source branch](https://github.com/Tharun-111/bike-demand-forecast/tree/complete-bike-forecast). Historical scenario, not a live forecast. The free web service may take a moment to wake.

A small data science project that estimates next-day, system-wide bike rentals using historical Capital Bikeshare data. It compares Ridge regression with two simple forecasts and lets you try a scenario in a Streamlit dashboard.

## Run locally

Use Python 3.11 or 3.12. The historical CSV is included, so no API keys or dataset download are needed.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m bikeforecast
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. The **Try a forecast** tab accepts a date, the previous day's rental count, the previous week's same-weekday count, and a holiday flag. The **Explore the backtest** tab plots held-out forecasts, compares error metrics, and exports predictions to CSV.

Run the model, leakage, and interactive app tests:

```bash
python -m unittest discover -s tests -v
```

## How the forecast works

- **When:** Just before a target day, once the previous day's count is available. This is a one-day-ahead forecast, not a forecast for the next week.
- **Features:** Rental totals 1 and 7 days earlier, the known public-holiday flag, and weekday and annual calendar cycles derived from the target date. Sine and cosine let neighbouring days stay close even across week or year boundaries.
- **Leakage prevention:** The component trip counts `casual` and `registered` sum to the label, so neither is used. Same-day observed weather and totals are excluded. The fixed Ridge pipeline learns preprocessing and coefficients only from training rows. At each test date it sees past actuals, including earlier test days, because this is a rolling one-day simulation.
- **Baselines:** Use yesterday's total, or use the same weekday's total from one week ago. Ridge is a linear regression with a penalty that discourages excessively large weights.
- **Split:** Train Jan 8, 2011–Jun 30, 2012 (540 days); hold out Jul 1–Dec 31, 2012 (184 days). The first seven calendar days are used only as lag history. No dates were randomly shuffled and the held-out period was not used to optimize model parameters.

| Forecast | MAE ↓ | RMSE ↓ |
| --- | ---: | ---: |
| Yesterday's total | **840.1** | 1219.0 |
| Same weekday last week | 1129.8 | 1648.4 |
| Ridge regression | 956.8 | **1173.1** |

Errors are measured in rentals per day. Ridge has about **3.8% lower RMSE** than the yesterday baseline, but **13.9% higher MAE**. Yesterday is therefore the better choice on this test if every rental of error costs the same. Ridge is worth exploring if the largest misses matter more. The table comes from `python -m bikeforecast`.

## What this does not show

The data comes from one city and period (2011–2012), and the dashboard uses historical scenario dates. Recorded rentals are not the same as unmet demand. The model does not use weather forecasts, event calendars, fleet size, or station-level data. Results from this single holdout do not establish present-day performance. A good next experiment is to add archived weather forecasts (not weather observed after forecast time) and compare models using rolling validation across multiple seasons.

## Source and attribution

Fanaee-T, H. (2013). [Bike Sharing](https://doi.org/10.24432/C5W894) [Dataset]. UCI Machine Learning Repository. Data licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/day.csv` is the unmodified daily file from the [original UCI dataset ZIP](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip); the application derives lag and calendar features at runtime.

## Project layout

- `app.py`: interactive forecast, metrics, chart, CSV export
- `bikeforecast/data.py`: loads the dataset and constructs point-in-time features
- `bikeforecast/model.py`: chronological evaluation, baselines, Ridge regression
- `bikeforecast/__main__.py`: command-line report
- `tests/`: checks for leakage, valid data, and dashboard interaction
