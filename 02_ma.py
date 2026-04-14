import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

weather_data = pd.read_csv('data/weather-ktm.csv')
weather_tavg = pd.to_numeric(weather_data["tavg"], errors='coerce')
weather_tavg.index = pd.to_datetime(weather_data["date"])
weather_tavg = weather_tavg.sort_index()

data_series = pd.Series(weather_tavg.values)

# Train/test split
train_size = int(len(data_series) * 0.8)
train_data = data_series[:train_size]
test_data = data_series[train_size:]

# Fit MA model
ma_model = ARIMA(train_data, order=(0, 0, 3))
ma_fit = ma_model.fit()

# Predictions
ma_predictions = ma_fit.predict(start=len(train_data), end=len(train_data) + len(test_data) - 1, dynamic=False)

# Evaluate
ma_mse = mean_squared_error(test_data, ma_predictions)
print(f'MA Model Mean Squared Error: {ma_mse}')

# Plot
plt.figure(figsize=(10, 6))
plt.plot(train_data, label='Train')
plt.plot(test_data, label='Test')
plt.plot(ma_predictions, label='Predicted', color='red')
plt.title('MA Model: Actual vs Predicted')
plt.legend()
plt.savefig('plots/02_ma_model_predictions.png')
plt.show()