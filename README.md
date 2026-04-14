# Data Analysis & Visualization — Time Series Forecasting

A collection of Python scripts covering **time series analysis (TSA)** and **forecasting** methods, applied to real-world datasets from Nepal (currency exchange rates, stock indices, weather).

---

## Project Structure

```
.
├── data/
│   ├── currencyRate-in-Nepal-From_2000-01-09_To_2026-04-09.csv  # 26 years of daily FX rates
│   ├── NEPSE_non-life_insurance.csv                              # NEPSE stock index
│   └── weather-ktm.csv                                           # Kathmandu daily weather (2020–)
├── plots/                    # Auto-generated output PNG files
├── weather_forecast/         # Weather TSA plots (all models, metrics, comparisons)
├── 00_data_visualization.py  # EDA: plot all three datasets
├── 01_ar.py                     # Autoregressive (AR) model
├── 02_ma.py                     # Moving Average (MA) model
├── 03_arma.py                   # ARMA model
├── 04_arima.py                  # ARIMA model
├── 05_sarima.py                 # SARIMA on NEPSE index
├── 06_sarima_currency.py        # SARIMA on USD/NPR rate
├── 07_var.py                    # Vector Autoregression (VAR) — multivariate
├── 08_varmax.py                 # VARMA and VARMAX model
├── 09_smoothing-techniques.py   # Simple ES, Holt's, Holt-Winters comparison
├── weather_tsa.py            # All models on weather data
├── dav-time-series-algo.ipynb # Jupyter notebook walkthrough
└── requirements.txt
```

---

## Datasets

| File | Rows | Description |
|---|---|---|
| `currencyRate-in-Nepal-From_2000-01-09_To_2026-04-09.csv` | ~9,560 | Daily buy/sell rates for 20+ currencies vs NPR |
| `NEPSE_non-life_insurance.csv` | ~223 | NEPSE non-life insurance sub-index (Close, High, Low, Volume) |
| `weather-ktm.csv` | ~2,230 | Daily weather for Kathmandu: temp, precip, wind, pressure |

![Daily buy/sell rates for 20+ currencies vs NPR](plots/00_usd_npr_exchange_rate.png)

![NEPSE non-life insurance](plots/00_nepse_non_life_insurance_index.png)


![Average Temperature Kathmandu](plots/00_average_temperature_kathmandu.png)

**Notes:**
- NEPSE `Close` column stores numbers as comma-formatted strings (e.g., `"1,234.56"`) — handled automatically in all scripts.
- Currency data has zero-fill for early years where some currency pairs weren't tracked.
- Weather data has missing values in several columns — scripts use `.dropna()` where needed.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

---

## Running Scripts

All scripts use relative paths and must be run from the project root:

```bash
# Always run from the project directory
cd "path/to/data-analysis-visualization"
python ar.py
```

| Script | Dataset Used | Output |
|---|---|---|
| `00_data_visualization.py` | All 3 | `plots/usd_npr_exchange_rate.png`, `nepse_non_life_insurance_index.png`, `average_temperature_kathmandu.png` |
| `ar.py` | NEPSE index | `plots/ar_model_predictions.png`, MSE to stdout |
| `ma.py` | USD/NPR rate | MSE to stdout, inline plot |
| `arma.py` | USD/NPR rate | MSE to stdout, inline plot |
| `arima.py` | USD/NPR rate | MSE to stdout, inline plot |
| `sarima.py` | NEPSE index | MSE to stdout, inline plot |
| `sarima_currency.py` | USD/NPR rate | MSE to stdout, inline plot |
| `var.py` | 8 currency pairs | Forecast to stdout, inline plot |
| `varmax.py` | 8 currency pairs | Model summary to stdout, inline plot |
| `smoothing-techniques.py` | USD/NPR rate | `plots/smoothing_techniques_forecast.png` |
| `weather_tsa.py` | Weather tavg | `weather_forecast/*.png` (5 plots), MSE to stdout |
| `test.py` | Synthetic sales | Inline plots, forecast values to stdout |

---

## Models Covered

### Univariate Models

| Model | Script | Key Parameters | What it learns |
|---|---|---|---|
| **AR(p)** | `ar.py` | `lags=5` | Linear combination of past values |
| **MA(q)** | `ma.py` | `order=(0,0,2)` | Linear combination of past forecast errors |
| **ARMA(p,q)** | `arma.py` | `order=(5,0,2)` | AR + MA together, no differencing |
| **ARIMA(p,d,q)** | `arima.py` | `order=(5,1,10)` | ARMA on differenced series |
| **SARIMA** | `sarima.py`, `sarima_currency.py` | `order=(1,1,1)`, `seasonal_order=(1,1,1,365)` | ARIMA with seasonal component |

### Multivariate Models

| Model | Script | Description |
|---|---|---|
| **VAR** | `var.py` | Models 8 currency pairs jointly; lag order selected via AIC |
| **VARMAX** | `varmax.py` | VAR with MA terms and trend component |

### Smoothing Methods

| Method | Script | Description |
|---|---|---|
| Simple Exponential Smoothing | `smoothing-techniques.py` | Level only — flat forecast |
| Holt's Linear | `smoothing-techniques.py` | Level + trend |
| Holt-Winters | `smoothing-techniques.py`, `weather_tsa.py` | Level + trend + seasonality |

---

## Evaluation

All supervised models use an **80/20 train-test split** and report **Mean Squared Error (MSE)** via `sklearn.metrics.mean_squared_error`.

Stationarity is checked with the **Augmented Dickey-Fuller (ADF) test** (`statsmodels.tsa.stattools.adfuller`). If the series is non-stationary (p > 0.05), first-order differencing is applied before fitting AR-family models.

---

## Weather Forecast Results — Kathmandu Temperature (tavg)

`weather_tsa.py` compares **12 TSA models** on Kathmandu daily average temperature using an 80/20 train-test split.

**Models:** AR(5), MA(2), ARMA(2,2), ARIMA(2,1,2), SARIMA(1,1,1)(1,1,1)[12], SARIMAX+pres, VAR, VARMA(1,1), VARMAX+prcp, SES, Holt's Linear, Holt-Winters


### ACF / PACF Analysis

Autocorrelation and partial autocorrelation plots used to determine AR and MA lag orders.

![ACF and PACF](weather_forecast/weather_acf_pacf.png)

### All 12 Models — Individual Forecasts

4×3 grid showing each model's forecast vs actual test data, ranked by RMSE.

![All Models Comparison](weather_forecast/weather_all_models.png)

### RMSE Ranking — Best to Worst

Horizontal bar chart comparing Root Mean Squared Error across all models (green = best).

![RMSE Comparison](weather_forecast/weather_rmse_comparison.png)

### Top-5 Models Overlay

The five best-performing models overlaid on the same test window for direct visual comparison.

![Top 5 Models Overlay](weather_forecast/weather_top5_overlay.png)

### Multi-Metric Comparison (MSE / RMSE / MAE)

Side-by-side bar charts for all three error metrics across every model.

![Metrics Comparison](weather_forecast/weather_metrics_comparison.png)

---

## Notebook

`dav-time-series-algo.ipynb` provides an interactive walkthrough of AR, MA, and ARIMA on the currency rate dataset. Run it with:

```bash
jupyter notebook dav-time-series-algo.ipynb
```

> **Note:** The notebook uses relative path `data/currency...csv`. Make sure Jupyter is launched from the project root directory.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `numpy` | 2.4.4 | Numerical arrays |
| `pandas` | 3.0.2 | DataFrames, time series indexing |
| `matplotlib` | 3.10.8 | Plotting |
| `statsmodels` | 0.14.6 | TSA models (AR, ARIMA, SARIMA, VAR, Holt-Winters, ADF) |
| `scikit-learn` | 1.8.0 | MSE evaluation metric |

---

## Known Limitations

- **SARIMA with `seasonal_periods=365`** is computationally expensive; expect slow fitting (several minutes).
- **ARIMA(5,1,10)** in `arima.py` and `weather_tsa.py` may show convergence warnings — the high MA order can be difficult to optimise.
- **VAR/VARMAX** in `var.py`/`varmax.py` require all selected currency columns to have no missing values; zero-filled early-year data is included as-is.
- All scripts use **hardcoded model orders** (no automatic grid search or AIC/BIC selection, except `var.py`).
