## Simple smoothing, double smoothing - Holt and Triple Smoothing - Holt-Winters
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error

weather_data = pd.read_csv('data/weather-ktm.csv')
weather_tavg = pd.to_numeric(weather_data["tavg"], errors='coerce')
weather_tavg.index = pd.to_datetime(weather_data["date"])
weather_tavg = weather_tavg.sort_index()

data_series = pd.Series(weather_tavg.values)

train_size = int(len(data_series) * 0.8)
train_data = data_series[:train_size]
test_data = data_series[train_size:]

print('Train length:', len(train_data))
print('Test length:', len(test_data))

# Simple Exponential Smoothing - no trend, no seasonality
ses_model = ExponentialSmoothing(train_data, trend=None, seasonal=None)
ses_fit = ses_model.fit()
ses_pred = ses_fit.forecast(len(test_data))
ses_mse = mean_squared_error(test_data, ses_pred)
print(f'Simple Exponential Smoothing MSE: {ses_mse:.4f}')

# Holt's Linear Trend method - accounts for trend but no seasonality
holt_model = ExponentialSmoothing(train_data, trend='add', seasonal=None)
holt_fit = holt_model.fit()
holt_pred = holt_fit.forecast(len(test_data))
holt_mse = mean_squared_error(test_data, holt_pred)
print(f"Holt's Linear Trend MSE: {holt_mse:.4f}")

# Holt-Winters seasonal method - accounts for both trend and seasonality
seasonal_periods = 365
hw_model = ExponentialSmoothing(train_data, trend='add', seasonal='add', seasonal_periods=seasonal_periods)
hw_fit = hw_model.fit()
hw_pred = hw_fit.forecast(len(test_data))
hw_mse = mean_squared_error(test_data, hw_pred)
print(f'Holt-Winters Seasonal MSE ({seasonal_periods} periods): {hw_mse:.4f}')

# Plot results
plt.figure(figsize=(12, 8))
plt.plot(train_data, label='Train', color='black')
plt.plot(test_data, label='Test', color='blue')
plt.plot(test_data.index, ses_pred, label='SES Forecast', color='orange')
plt.plot(test_data.index, holt_pred, label='Holt Forecast', color='green')
plt.plot(test_data.index, hw_pred, label='Holt-Winters Forecast', color='red')
plt.title('Smoothing Techniques Forecast for USD/NPR')
plt.xlabel('Date')
plt.ylabel('USD Buy Rate')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/09_smoothing_techniques_forecast.png')
plt.show()

# Print summary
print('\nSummary:')
print('- SES is good for series without trend or seasonality.')
print("- Holt's method is preferred when the series has a trend.")
print('- Holt-Winters is most useful when the series shows both trend and seasonality.')
print('- For daily exchange-rate data, use Holt or Holt-Winters if there is a clear trend or seasonal cycle.')
