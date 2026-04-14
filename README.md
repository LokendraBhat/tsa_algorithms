# Time Series Analysis & Forecasting — Python

A progressive series of Python scripts covering classical **time series analysis (TSA)** and **forecasting** models, applied to real-world datasets from Nepal (currency exchange rates, weather). Each script introduces one model, fits it on an 80/20 train-test split, evaluates with MSE, and saves a plot.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/Mac
pip install -r requirements.txt

# Run individual scripts from the project root:
python 01_ar.py

# Or run the comprehensive comparison:
python weather_tsa.py
```

---

## Datasets

| File | Description |
| --- | --- |
| `currencyRate-in-Nepal-From_2000-01-09_To_2026-04-09.csv` | 26 years of daily USD/NPR and 20+ currency buy/sell rates |
| `weather-ktm.csv` | Daily Kathmandu weather — temperature, precipitation, wind, pressure |

---

## Scripts

---

### `00_data_visualization.py` — Exploratory Data Analysis

Loads all three datasets and plots raw time series to understand shape, trend, and scale before any modelling.

**USD/NPR Exchange Rate (2000–2026)**
![USD to NPR exchange rate](plots/00_usd_npr_exchange_rate.png)

**Average Temperature — Kathmandu**
![Average temperature Kathmandu](plots/00_average_temperature_kathmandu.png)

---

### `01_ar.py` — Autoregressive (AR) Model

**Idea:** Predict the next value as a weighted linear combination of the previous *p* values. Only past values of the same series are used — no external inputs, no error terms.  
Uses `AutoReg(lags=5)` on Kathmandu temperature after an ADF stationarity check.

![AR model predictions](plots/01_ar_model_predictions.png)

---

### `02_ma.py` — Moving Average (MA) Model

**Idea:** Instead of past *values*, use past *forecast errors* to correct the next prediction. The model learns from its own mistakes rather than the raw signal.  
Uses `ARIMA(order=(0,0,3))` — pure MA(3) — on Kathmandu temperature.

![MA model predictions](plots/02_ma_model_predictions.png)

---

### `03_arma.py` — ARMA Model

**Idea:** Combine AR and MA — use both past values *and* past errors simultaneously. Captures autocorrelation structure more efficiently than either alone on stationary series.  
Uses `ARIMA(order=(1,0,1))` — ARMA(1,1) — on Kathmandu temperature.

![ARMA model predictions](plots/03_arma_model_predictions.png)

---

### `04_arima.py` — ARIMA Model

**Idea:** Extend ARMA with differencing (`d`) to handle non-stationary series (trending data). Differencing removes the trend so AR and MA can be applied on the resulting stationary residuals.  
Uses `ARIMA(order=(1,1,1))` on USD/NPR exchange rate.

![ARIMA model predictions](plots/04_arima_model_predictions.png)

---

### `05_sarima.py` — SARIMA Model (Seasonal)

**Idea:** Add a seasonal layer on top of ARIMA — separate AR, I, MA terms for the seasonal period. Captures recurring annual/monthly patterns that plain ARIMA misses.  
Uses `SARIMAX(order=(5,1,2), seasonal_order=(1,1,1,365))` on Kathmandu temperature.

![SARIMA model predictions](plots/05_sarima_model_predictions.png)

---

### `06_sarimax.py` — SARIMAX Model (Seasonal with Exogenous Regressors)

**Idea:** Extend SARIMA with external regressors (exogenous variables). Incorporates additional time series or static predictors alongside the target series for richer forecasting. Also demonstrates feature engineering with cyclic encoding for seasonal patterns.  
Uses `SARIMAX(order=(1,1,1), seasonal_order=(1,0,1,7), exog=X)` with exogenous variables (min/max temperature, precipitation, wind speed, pressure, and engineered sine/cosine features for yearly seasonality) on Kathmandu temperature.

![SARIMAX model predictions](plots/06_sarimax_model_predictions.png)

---

### `07_var.py` — Vector Autoregression (VAR)

**Idea:** Multivariate generalisation of AR — model *multiple* time series jointly. Each variable is predicted from its own past *and* the past of every other variable. Captures cross-currency dependencies.  
Fits 8 currency pairs (USD, EUR, GBP, CHF, AUD, CAD, SGD, JPY) with lag order chosen by AIC.

![VAR usd_buy forecast](plots/07_var_usd_buy_forecast.png)

---

### `08_varmax.py` — VARMAX Model

**Idea:** VAR extended with Moving Average terms (VARMA) and a constant trend. Adds MA error correction to the joint multivariate model, similar to how ARMA improves on AR.  
Uses `VARMAX(order=(1,0), trend='c')` on the same 8 currency pairs.

![VARMAX usd_buy forecast](plots/08_varmax_usd_buy_forecast.png)

---

### `09_smoothing-techniques.py` — Exponential Smoothing Methods

**Idea:** Three progressively richer smoothing approaches — no stochastic model, just weighted averages that decay exponentially over time:

| Method | Captures |
| --- | --- |
| **Simple Exponential Smoothing (SES)** | Level only → flat forecast |
| **Holt's Linear** | Level + trend → sloped forecast |
| **Holt-Winters** | Level + trend + seasonality → seasonal forecast |

Applied to Kathmandu temperature; all three forecasts plotted together for direct comparison.

![Smoothing techniques forecast](plots/09_smoothing_techniques_forecast.png)

---

### `weather_tsa.py` — Comprehensive TSA Model Comparison

**Idea:** A unified script comparing all major TSA models side-by-side on the Kathmandu weather dataset. Includes univariate (AR, MA, ARMA, ARIMAX, SARIMAX), multivariate (VAR, VARMA, VARMAX), and smoothing (SES, Holt's Linear, Holt-Winters) approaches. All applicable models now incorporate exogenous variables (min/max temperature, precipitation, wind speed, pressure, and engineered sine/cosine features for seasonality) for enhanced forecasting performance. Uses weekly seasonality (period=7) aligned with advanced implementations.

**Models Compared:**
- AR(5)
- MA(2)
- ARMA(2,2)
- ARIMAX(2,1,2) with exogenous
- SARIMAX(1,1,1)(1,1,1)[7] with exogenous
- SARIMAX(1,1,1)(1,0,1)[7] with exogenous
- VAR(tavg, tmin, tmax, wspd, pres)
- VARMA(1,1)(tavg, tmin, tmax, wspd, pres)
- VARMAX(1,0) with exogenous (prcp, sin_year, cos_year)
- SES (Simple Exponential Smoothing)
- Holt's Linear Trend (Double ES)
- Holt-Winters (Triple ES)

**Outputs:** Comparative RMSE/MSE/MAE tables, individual model plots, top-5 overlay, and metric bar charts saved to `weather_forecast/` directory.

![All models comparison](weather_forecast/weather_all_models.png)

---

## Model Progression Summary

```text
AR → MA → ARMA → ARIMA → SARIMA/SARIMAX   (univariate, increasing complexity)
                 VAR → VARMAX              (multivariate)
SES → Holt → Holt-Winters                 (smoothing, no explicit model)
```

**Comprehensive Comparison:** `weather_tsa.py` runs all models with exogenous enhancements where applicable, providing direct performance comparison on the same dataset and split.

## Evaluation

All models use an **80/20 train-test split** and report **Mean Squared Error (MSE)** via `sklearn.metrics.mean_squared_error`. Stationarity is verified with the **Augmented Dickey-Fuller (ADF) test** before fitting AR-family models. The comprehensive `weather_tsa.py` script additionally reports RMSE and MAE for all models, with ranked comparisons and visualization.

---

## Dependencies

| Package | Purpose |
| --- | --- |
| `pandas` | DataFrames, time series indexing |
| `matplotlib` | Plotting |
| `statsmodels` | TSA models (AR, ARIMA, SARIMA, VAR, Holt-Winters, ADF) |
| `scikit-learn` | MSE evaluation metric |
