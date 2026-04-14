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

# Fit ARMA model: d=0 means no differencing — pure ARMA(1,1)
arma_model = ARIMA(train_data, order=(1, 0, 1))
arma_fit = arma_model.fit()

# Predictions
predictions_arma = arma_fit.predict(start=len(train_data), end=len(train_data) + len(test_data) - 1, dynamic=False)

# Evaluate
arma_mse = mean_squared_error(test_data, predictions_arma)
print(f'ARMA Model Mean Squared Error: {arma_mse}')

# Plot
plt.figure(figsize=(10, 6))
plt.plot(train_data, label='Train')
plt.plot(test_data, label='Test')
plt.plot(predictions_arma, label='Predicted', color='red')
plt.title('ARMA(1,1) Model: Actual vs Predicted')
plt.legend()
plt.savefig('plots/03_arma_model_predictions.png')
plt.show()