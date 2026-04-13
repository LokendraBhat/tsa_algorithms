import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AutoReg
from sklearn.metrics import mean_squared_error

# Load data - Currency rate in Nepal
currency_rate = pd.read_csv('data/currencyRate-in-Nepal-From_2000-01-09_To_2026-04-09.csv')
usd_npr = currency_rate["usd_buy"].copy()
usd_npr = pd.to_numeric(usd_npr, errors='coerce')
usd_npr.index = pd.to_datetime(currency_rate["Date"])
usd_npr = usd_npr.sort_index()

# Load data - NEPSE non-life insurance
nepse_data = pd.read_csv('data/NEPSE_non-life_insurance.csv')
nepse_close = nepse_data["Close"].copy()
nepse_close = pd.to_numeric(nepse_close.astype(str).str.replace(',', ''), errors='coerce')
nepse_close.index = pd.to_datetime(nepse_data["Date"])
nepse_close = nepse_close.sort_index()

# Load data - Weather data
weather_data = pd.read_csv('data/weather-ktm.csv')
weather_tavg = pd.to_numeric(weather_data["tavg"], errors='coerce')
weather_tavg.index = pd.to_datetime(weather_data["date"])
weather_tavg = weather_tavg.sort_index()

# series to be used for AR model
# data_series = pd.Series(usd_npr.values)
data_series = pd.Series(nepse_close.values)
# data_series = pd.Series(weather_tavg.values)

print(data_series)


## Stationarity check
# from statsmodels.tsa.stattools import adfuller
# adf_result = adfuller(data_series.dropna())
# print(f'ADF Statistic: {adf_result[0]}')
# print(f'p-value: {adf_result[1]}')
# if adf_result[1] < 0.05:
#     print("The series is stationary. It is suitable for AR modeling.")
# else:
#     print("The series is non-stationary. Consider differencing or transformation.")
#     differenced_series = data_series.diff().dropna()
#     adf_result_diff = adfuller(differenced_series)
#     print(f'ADF Statistic (differenced): {adf_result_diff[0]}')
#     print(f'p-value (differenced): {adf_result_diff[1]}')
#     if adf_result_diff[1] < 0.05:
#         print("The differenced series is stationary. You can use the differenced series for AR modeling.")
#         data_series = differenced_series
#     else:
#         print("The differenced series is still non-stationary. Consider further differencing or transformation.")


# Time series Analysis - TSA
train_size = int(len(data_series) * 0.8)
train_data, test_data = data_series[:train_size], data_series[train_size:]
print(f'Training data size: {len(train_data)}')
print(f'Testing data size: {len(test_data)}')

# Fit AR model
ar_model = AutoReg(train_data, lags=5)
ar_fit = ar_model.fit()

# Predictions
predictions = ar_fit.predict(start=len(train_data), end=len(train_data) + len(test_data) - 1, dynamic=False)

print(f'Predictions: {predictions.values}')
print(f'Test Data: {test_data.values}')

# Evaluate
mse = mean_squared_error(test_data, predictions)
print(f'AR Model Mean Squared Error: {mse}')

# Plot
plt.figure(figsize=(10, 6))
plt.plot(train_data, label='Train')
plt.plot(test_data, label='Test')
plt.plot(predictions, label='Predicted', color='red')
plt.title('AR Model: Actual vs Predicted')
plt.legend()
plt.savefig('plots/ar_model_predictions.png')
plt.show()