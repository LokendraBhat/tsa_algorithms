"""
weather_tsa.py — Comprehensive TSA Model Comparison
Weather data: Kathmandu (weather-ktm.csv), 2020-01-01 onwards

Models compared
───────────────
  Univariate  : AR, MA, ARMA, ARIMA, SARIMA, SARIMAX
  Multivariate: VAR, VARMA, VARMAX
  Smoothing   : SES, Holt's Linear Trend, Holt-Winters (Triple ES)

Multivariate endogenous variables : tavg, tmin, tmax, wspd, pres
SARIMAX exogenous                 : pres (atmospheric pressure)
VARMAX  exogenous                 : prcp (precipitation)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.varmax import VARMAX
from statsmodels.tsa.api import VAR
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings('ignore')
os.makedirs('plots', exist_ok=True)
os.makedirs('weather_forecast', exist_ok=True)

# ══════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════════
weather = pd.read_csv('data/weather-ktm.csv')
weather['date'] = pd.to_datetime(weather['date'])
weather = weather.set_index('date').sort_index()
weather = weather.apply(pd.to_numeric, errors='coerce')

# Drop rows with missing target
weather = weather.dropna(subset=["tavg"])
weather = weather.asfreq("D")
weather = weather.interpolate(method="time") # fill missing values properly

# Feature engineering (yearly seasonality)
weather["day_of_year"] = weather.index.dayofyear
weather["sin_year"] = np.sin(2 * np.pi * weather["day_of_year"] / 365)
weather["cos_year"] = np.cos(2 * np.pi * weather["day_of_year"] / 365)

print('═' * 60)
print('  WEATHER DATA — KATHMANDU')
print('═' * 60)
print(f'Columns   : {weather.columns.tolist()}')
print(f'Date range: {weather.index.min().date()} → {weather.index.max().date()}')
print(f'Total rows: {len(weather)}\n')
print('Missing values per column:')
print(weather.isna().sum())
print()

# ══════════════════════════════════════════════════════════════════════
#  SERIES PREPARATION
# ══════════════════════════════════════════════════════════════════════
# --- Univariate target: average temperature (tavg) ---
series = weather['tavg']
print(f'Univariate series (tavg): {len(series)} observations')

# --- Multivariate columns for VAR / VARMA / VARMAX ---
MV_COLS = ['tavg', 'tmin', 'tmax', 'wspd', 'pres']
mv_df = weather[MV_COLS]     # already interpolated
print(f'Multivariate data shape : {mv_df.shape}  columns: {MV_COLS}')

# --- Exogenous for SARIMAX: tmin, tmax, prcp, wspd, pres, sin_year, cos_year ---
sarimax_exog_cols = ["tmin", "tmax", "prcp", "wspd", "pres", "sin_year", "cos_year"]
sarimax_exog = weather[sarimax_exog_cols]

# ══════════════════════════════════════════════════════════════════════
#  EDA: STATIONARITY CHECK + ACF / PACF
# ══════════════════════════════════════════════════════════════════════
adf_stat, adf_pval = adfuller(series)[:2]
print(f'\nADF Statistic: {adf_stat:.4f}   p-value: {adf_pval:.4f}')
print(f'→ {"Stationary" if adf_pval < 0.05 else "Non-stationary — differencing needed"}')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
plot_acf(series, lags=40, ax=ax1)
ax1.set_title('ACF — Weather tavg (Kathmandu)')
plot_pacf(series, lags=40, ax=ax2)
ax2.set_title('PACF — Weather tavg (Kathmandu)')
plt.tight_layout()
plt.savefig('weather_forecast/weather_acf_pacf.png', dpi=100)
plt.show()

# ══════════════════════════════════════════════════════════════════════
#  TRAIN / TEST SPLIT  (80 / 20)
# ══════════════════════════════════════════════════════════════════════
# Seasonal period: 7 (weekly seasonality, aligning with 06_sarimax.py)
SEASONAL_P = 7

split    = int(len(series) * 0.8)
train    = series.iloc[:split]
test     = series.iloc[split:]
n_test   = len(test)

mv_train = mv_df.iloc[:split]
mv_test  = mv_df.iloc[split:]

sarimax_exog_train = sarimax_exog.iloc[:split]
sarimax_exog_test  = sarimax_exog.iloc[split:]

print(f'\nTrain : {len(train)} obs  |  Test : {n_test} obs')

# ══════════════════════════════════════════════════════════════════════
#  METRIC HELPER
# ══════════════════════════════════════════════════════════════════════
results   = []
forecasts = {}


def record(key, actual_vals, pred_vals):
    """Compute metrics, print results, store forecast as a Series."""
    y  = np.asarray(actual_vals).flatten()
    yh = np.asarray(pred_vals).flatten()[:len(y)]
    mse  = mean_squared_error(y, yh)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y, yh)
    print(f'  {key:<46s}  RMSE={rmse:7.3f}  MAE={mae:7.3f}')
    results.append({'Model': key, 'MSE': round(mse, 4),
                    'RMSE': round(rmse, 4), 'MAE': round(mae, 4)})
    forecasts[key] = pd.Series(yh, index=test.index[:len(yh)])


# ══════════════════════════════════════════════════════════════════════
#  1. AR — AutoRegressive
# ══════════════════════════════════════════════════════════════════════
print('\n[1] AR — AutoRegressive (lags=5)')
ar_fit  = AutoReg(train.values, lags=5).fit()
ar_pred = ar_fit.predict(start=len(train), end=len(train) + n_test - 1,
                         dynamic=False)
record('AR(5)', test.values, ar_pred)

# ══════════════════════════════════════════════════════════════════════
#  2. MA — Moving Average
# ══════════════════════════════════════════════════════════════════════
print('\n[2] MA — Moving Average (q=2)')
ma_fit  = ARIMA(train.values, order=(0, 0, 2)).fit()
ma_pred = ma_fit.predict(start=len(train), end=len(train) + n_test - 1)
record('MA(2)', test.values, ma_pred)

# ══════════════════════════════════════════════════════════════════════
#  3. ARMA — AutoRegressive Moving Average
# ══════════════════════════════════════════════════════════════════════
print('\n[3] ARMA — AutoRegressive Moving Average (p=2, q=2)')
arma_fit  = ARIMA(train.values, order=(2, 0, 2)).fit()
arma_pred = arma_fit.predict(start=len(train), end=len(train) + n_test - 1)
record('ARMA(2,2)', test.values, arma_pred)

# ══════════════════════════════════════════════════════════════════════
#  4. ARIMA — AutoRegressive Integrated Moving Average
# ══════════════════════════════════════════════════════════════════════
print('\n[4] ARIMAX — ARIMA + exogenous: tmin,tmax,prcp,wspd,pres,sin_year,cos_year (2,1,2)(0,0,0,0)')
arima_fit  = SARIMAX(train.values, exog=sarimax_exog_train.values,
                     order=(2, 1, 2),
                     seasonal_order=(0, 0, 0, 0)).fit(disp=False)
arima_pred = arima_fit.predict(start=len(train), end=len(train) + n_test - 1,
                               exog=sarimax_exog_test.values)
record('ARIMAX(2,1,2)(0,0,0,0)+exog', test.values, arima_pred)

# ══════════════════════════════════════════════════════════════════════
#  5. SARIMA — Seasonal ARIMA
# ══════════════════════════════════════════════════════════════════════
print(f'\n[5] SARIMAX — Seasonal ARIMA + exogenous: tmin,tmax,prcp,wspd,pres,sin_year,cos_year (1,1,1)(1,1,1)[{SEASONAL_P}]')
sarima_fit  = SARIMAX(train.values, exog=sarimax_exog_train.values,
                      order=(1, 1, 1),
                      seasonal_order=(1, 1, 1, SEASONAL_P)).fit(disp=False)
sarima_pred = sarima_fit.predict(start=len(train), end=len(train) + n_test - 1,
                                 exog=sarimax_exog_test.values)
record(f'SARIMAX(1,1,1)(1,1,1)[{SEASONAL_P}]+exog', test.values, sarima_pred)

# ══════════════════════════════════════════════════════════════════════
#  6. SARIMAX — SARIMA with Exogenous (tmin, tmax, prcp, wspd, pres, sin_year, cos_year → tavg)
# ══════════════════════════════════════════════════════════════════════
print(f'\n[6] SARIMAX — SARIMA + exogenous: tmin,tmax,prcp,wspd,pres,sin_year,cos_year (1,1,1)(1,0,1)[{SEASONAL_P}]')
sarimax_fit  = SARIMAX(train.values, exog=sarimax_exog_train.values,
                       order=(1, 1, 1),
                       seasonal_order=(1, 0, 1, SEASONAL_P)).fit(disp=False)
sarimax_pred = sarimax_fit.predict(start=len(train),
                                   end=len(train) + n_test - 1,
                                   exog=sarimax_exog_test.values)
record(f'SARIMAX(1,1,1)(1,0,1)[{SEASONAL_P}]+exog', test.values, sarimax_pred)

# ══════════════════════════════════════════════════════════════════════
#  7. VAR — Vector AutoRegression
#     Endogenous: tavg, tmin, tmax, wspd, pres
# ══════════════════════════════════════════════════════════════════════
print('\n[7] VAR — Vector AutoRegression  (tavg, tmin, tmax, wspd, pres)')
var_model = VAR(mv_train)
var_fit   = var_model.fit(maxlags=5, ic='aic')
var_lags  = var_fit.k_ar
var_fc    = var_fit.forecast(mv_train.values[-var_lags:], steps=n_test)
var_tavg  = var_fc[:, MV_COLS.index('tavg')]
record('VAR(tavg,tmin,tmax,wspd,pres)', mv_test['tavg'].values, var_tavg)

# ══════════════════════════════════════════════════════════════════════
#  8. VARMA — Vector ARMA (via VARMAX with MA component)
#     Endogenous: tavg, tmin, tmax, wspd, pres
# ══════════════════════════════════════════════════════════════════════
print('\n[8] VARMA — Vector ARMA(1,1)  (tavg, tmin, tmax, wspd, pres)')
varma_fit  = VARMAX(mv_train, order=(1, 1), trend='n').fit(disp=False,
                                                            maxiter=200)
varma_fc   = varma_fit.forecast(steps=n_test)
varma_tavg = np.asarray(varma_fc)[:, MV_COLS.index('tavg')]
record('VARMA(1,1)(tavg,tmin,tmax,wspd,pres)', mv_test['tavg'].values,
       varma_tavg)

# ══════════════════════════════════════════════════════════════════════
#  9. VARMAX — VAR with Exogenous (prcp, sin_year, cos_year)
#     Endogenous: tavg, tmin, tmax, wspd, pres   Exogenous: prcp, sin_year, cos_year
# ══════════════════════════════════════════════════════════════════════
varmax_exog_cols = ["prcp", "sin_year", "cos_year"]
varmax_exog = weather[varmax_exog_cols]
varmax_exog_train = varmax_exog.iloc[:split]
varmax_exog_test  = varmax_exog.iloc[split:]

print('\n[9] VARMAX — VAR(1,0) + exogenous: prcp,sin_year,cos_year  (tavg, tmin, tmax, wspd, pres)')
varmax_fit  = VARMAX(mv_train, exog=varmax_exog_train.values, order=(1, 0),
                     trend='c').fit(disp=False, maxiter=200)
varmax_fc   = varmax_fit.forecast(steps=n_test, exog=varmax_exog_test.values)
varmax_tavg = np.asarray(varmax_fc)[:, MV_COLS.index('tavg')]
record('VARMAX(1,0)+exog(tavg,tmin,tmax,wspd,pres)',
       mv_test['tavg'].values, varmax_tavg)

# ══════════════════════════════════════════════════════════════════════
#  10. SMOOTHING TECHNIQUES (from 09_smoothing-techniques.py)
# ══════════════════════════════════════════════════════════════════════
print('\n[10] Smoothing Techniques')

# Simple Exponential Smoothing (SES)
ses_fit  = ExponentialSmoothing(train.values, trend=None, seasonal=None).fit()
ses_pred = ses_fit.forecast(n_test)
record('SES (Simple Exp. Smoothing)', test.values, ses_pred)

# Holt's Linear Trend (Double Exponential Smoothing)
holt_fit  = ExponentialSmoothing(train.values, trend='add',
                                  seasonal=None).fit()
holt_pred = holt_fit.forecast(n_test)
record("Holt's Linear Trend (Double ES)", test.values, holt_pred)

# Holt-Winters Triple Exponential Smoothing
hw_fit  = ExponentialSmoothing(train.values, trend='add', seasonal='add',
                                seasonal_periods=SEASONAL_P).fit()
hw_pred = hw_fit.forecast(n_test)
record('Holt-Winters (Triple ES)', test.values, hw_pred)

# ══════════════════════════════════════════════════════════════════════
#  COMPARATIVE ANALYSIS TABLE
# ══════════════════════════════════════════════════════════════════════
results_df = (pd.DataFrame(results)
              .sort_values('RMSE')
              .reset_index(drop=True))
results_df.index += 1   # rank starting at 1

print('\n' + '═' * 72)
print('  COMPARATIVE ANALYSIS — All TSA Models on Weather tavg (Kathmandu)')
print('═' * 72)
print(results_df.to_string())
print()
print(f'  Best model  → {results_df.iloc[0]["Model"]}')
print(f'  RMSE        = {results_df.iloc[0]["RMSE"]:.4f}')
print(f'  MAE         = {results_df.iloc[0]["MAE"]:.4f}')
print('═' * 72)

# Separate best per category
uni_mask  = ~results_df['Model'].str.startswith('VAR')
mv_mask   = results_df['Model'].str.startswith('VAR')
sm_mask   = results_df['Model'].str.contains('SES|Holt|ES', regex=True)
print(f'\n  Best univariate  → {results_df[uni_mask & ~sm_mask].iloc[0]["Model"]}')
print(f'  Best multivariate→ {results_df[mv_mask].iloc[0]["Model"]}')
print(f'  Best smoothing   → {results_df[sm_mask].iloc[0]["Model"]}')

# ══════════════════════════════════════════════════════════════════════
#  VISUALIZATION 1 — Individual Subplots (4×3 grid)
# ══════════════════════════════════════════════════════════════════════
MODEL_ORDER = [
    'AR(5)', 'MA(2)', 'ARMA(2,2)', 'ARIMAX(2,1,2)(0,0,0,0)+exog',
    f'SARIMAX(1,1,1)(1,1,1)[{SEASONAL_P}]+exog',
    f'SARIMAX(1,1,1)(1,0,1)[{SEASONAL_P}]+exog',
    'VAR(tavg,tmin,tmax,wspd,pres)',
    'VARMA(1,1)(tavg,tmin,tmax,wspd,pres)',
    'VARMAX(1,0)+exog(tavg,tmin,tmax,wspd,pres)',
    'SES (Simple Exp. Smoothing)',
    "Holt's Linear Trend (Double ES)",
    'Holt-Winters (Triple ES)',
]

train_tail = train.iloc[-120:]   # show last 120 training days for context
COLORS = {'train': '#444444', 'actual': '#1565C0', 'forecast': '#C62828'}

fig, axes = plt.subplots(4, 3, figsize=(18, 22))
axes = axes.flatten()

for i, key in enumerate(MODEL_ORDER):
    ax = axes[i]
    ax.plot(train_tail.index, train_tail.values,
            color=COLORS['train'], linewidth=1.2, label='Train (last 120d)')
    ax.plot(test.index, test.values,
            color=COLORS['actual'], linewidth=1.5, label='Actual')

    if key in forecasts:
        fc = forecasts[key]
        ax.plot(test.index[:len(fc)], fc.values,
                color=COLORS['forecast'], linewidth=1.2,
                linestyle='--', label='Forecast')

    row = results_df[results_df['Model'] == key]
    rmse_val = row['RMSE'].iloc[0] if not row.empty else float('nan')
    rank_val = row.index[0] if not row.empty else '?'

    ax.set_title(f'#{rank_val}  {key}\nRMSE = {rmse_val:.3f}',
                 fontsize=8.5, fontweight='bold', pad=4)
    ax.legend(fontsize=6.5, loc='upper left')
    ax.grid(True, alpha=0.25)
    ax.set_xlabel('Date', fontsize=7)
    ax.set_ylabel('tavg (°C)', fontsize=7)
    ax.tick_params(axis='x', labelsize=6, rotation=30)

fig.suptitle('Weather tavg Forecast — All TSA Models (Kathmandu)\n'
             f'Train: {len(train)} obs  |  Test: {n_test} obs  |  '
             f'Seasonal period = {SEASONAL_P}',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('weather_forecast/weather_all_models.png', dpi=100, bbox_inches='tight')
plt.show()

# ══════════════════════════════════════════════════════════════════════
#  VISUALIZATION 2 — RMSE Bar Chart (ranked, best highlighted)
# ══════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(13, 7))
bar_colors = ['#2E7D32' if i == 0 else '#1565C0'
              for i in range(len(results_df))]
bars = ax.barh(results_df['Model'], results_df['RMSE'],
               color=bar_colors, edgecolor='white', alpha=0.85, height=0.65)
ax.bar_label(bars, fmt='%.3f', padding=5, fontsize=9)
ax.set_xlabel('RMSE — lower is better', fontsize=11)
ax.set_title('TSA Model Comparison — RMSE on Weather tavg (Kathmandu)',
             fontsize=13, fontweight='bold')
ax.invert_yaxis()
ax.axvline(x=results_df['RMSE'].min(), color='green',
           linestyle=':', alpha=0.5, label='Best RMSE')
ax.grid(axis='x', alpha=0.3)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig('weather_forecast/weather_rmse_comparison.png', dpi=100)
plt.show()

# ══════════════════════════════════════════════════════════════════════
#  VISUALIZATION 3 — Top-5 Models Overlay
# ══════════════════════════════════════════════════════════════════════
top5_names = results_df.head(5)['Model'].tolist()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(train.index[-180:], train.values[-180:],
        color='black', linewidth=1.5, label='Train (last 180d)')
ax.plot(test.index, test.values,
        color='#1565C0', linewidth=2, label='Actual')

palette = plt.cm.tab10.colors
for j, name in enumerate(top5_names):
    if name in forecasts:
        fc = forecasts[name]
        ax.plot(test.index[:len(fc)], fc.values,
                linewidth=1.4, linestyle='--', color=palette[j],
                label=f'#{j+1} {name}')

ax.set_title('Top-5 Models Overlay — Weather tavg Forecast (Kathmandu)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Average Temperature (°C)')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('weather_forecast/weather_top5_overlay.png', dpi=100)
plt.show()

# ══════════════════════════════════════════════════════════════════════
#  VISUALIZATION 4 — MSE / RMSE / MAE Multi-Metric Bar Chart
# ══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
metrics = [('MSE', '#5C6BC0'), ('RMSE', '#1565C0'), ('MAE', '#0277BD')]

for ax, (metric, color) in zip(axes, metrics):
    bars = ax.barh(results_df['Model'], results_df[metric],
                   color=color, alpha=0.8, edgecolor='white', height=0.65)
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
    ax.set_xlabel(metric, fontsize=10)
    ax.set_title(f'{metric} Comparison', fontsize=11, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)

fig.suptitle('TSA Model Error Metrics — Weather tavg (Kathmandu)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('weather_forecast/weather_metrics_comparison.png', dpi=100)
plt.show()

# ══════════════════════════════════════════════════════════════════════
#  SUMMARY INSIGHTS
# ══════════════════════════════════════════════════════════════════════
print('\n' + '═' * 72)
print('  INSIGHTS')
print('═' * 72)
print(f'  Dataset        : {len(weather)} daily observations, Kathmandu')
print(f'  Target         : tavg (average temperature, °C)')
print(f'  Train / Test   : {len(train)} / {n_test} observations (80/20 split)')
print(f'  Seasonal period: {SEASONAL_P} (weekly seasonality, aligning with 06_sarimax.py)')
print()
print('  Model families:')
print('  - Univariate (AR/MA/ARMA/ARIMAX/SARIMAX/SARIMAX): forecast tavg with exogenous')
print('  - Multivariate (VAR/VARMA/VARMAX): leverage tavg, tmin, tmax, wspd, pres')
print('  - SARIMAX exogenous : tmin, tmax, prcp, wspd, pres, sin_year, cos_year')
print('  - VARMAX  exogenous : prcp, sin_year, cos_year')
print('  - Smoothing (SES / Holt / Holt-Winters): weighted averaging approaches')
print()
print('  Saved plots:')
print('  - weather_forecast/weather_acf_pacf.png')
print('  - weather_forecast/weather_all_models.png')
print('  - weather_forecast/weather_rmse_comparison.png')
print('  - weather_forecast/weather_top5_overlay.png')
print('  - weather_forecast/weather_metrics_comparison.png')
print('═' * 72)
