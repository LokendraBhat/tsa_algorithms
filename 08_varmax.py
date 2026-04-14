import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.varmax import VARMAX
from sklearn.metrics import mean_squared_error

# Load currency data (multivariate)
currency_rate = pd.read_csv('data/currencyRate-in-Nepal-From_2000-01-09_To_2026-04-09.csv')
currency_rate['Date'] = pd.to_datetime(currency_rate['Date'])
currency_rate = currency_rate.set_index('Date').sort_index()

# 4 currencies (fewer = much faster to fit)
selected_columns = ['usd_buy', 'eur_buy', 'gbp_buy', 'chf_buy']
data = currency_rate[selected_columns].apply(pd.to_numeric, errors='coerce').dropna()

# First-order differencing — removes trend, makes series stationary
# VARMAX needs stationarity; raw currency levels cause NaN forecasts (explosive VAR)
data_diff = data.diff().dropna()

# Train/test split on differenced data
train_size = int(len(data_diff) * 0.8)
train_diff = data_diff[:train_size]
test_diff  = data_diff[train_size:]

# Last known actual price before test window (needed to invert differencing)
last_actual = data.iloc[train_size]

# Fit VARMAX on differenced data: order=(p, q) → p=1 AR lag, q=0 MA lags
var_model = VARMAX(train_diff, order=(1, 0), trend='c')
var_fit = var_model.fit(disp=False, maxiter=200)

print('\n=== VARMAX model summary ===')
print(var_fit.summary().tables[0])

# Forecast on differenced scale
forecast_diff = var_fit.forecast(steps=len(test_diff))

# statsmodels may return DataFrame or ndarray depending on version
if not isinstance(forecast_diff, pd.DataFrame):
    forecast_diff = pd.DataFrame(forecast_diff, index=test_diff.index, columns=selected_columns)
else:
    forecast_diff.index = test_diff.index
    forecast_diff.columns = selected_columns

# Invert differencing: cumulative sum of forecast changes + last actual price
forecast_actual = forecast_diff.cumsum().add(last_actual.values)

# Actual test prices in original scale (offset +1 due to diff shift)
test_actual = data.iloc[train_size + 1: train_size + 1 + len(forecast_actual)]

# Evaluate
mse = mean_squared_error(test_actual['usd_buy'], forecast_actual['usd_buy'][:len(test_actual)])
print(f'VARMAX Model MSE for usd_buy: {mse:.4f}')

# Plot
plt.figure(figsize=(10, 6))
plt.plot(data['usd_buy'].iloc[:train_size], label='Train')
plt.plot(test_actual['usd_buy'], label='Test')
plt.plot(forecast_actual['usd_buy'], label='Forecast', color='red')
plt.title('VARMAX Model: usd_buy Actual vs Forecast')
plt.legend()
plt.savefig('plots/08_varmax_usd_buy_forecast.png')
plt.show()
