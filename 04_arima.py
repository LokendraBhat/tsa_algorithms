import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# Load data
currency_rate = pd.read_csv('data/currencyRate-in-Nepal-From_2000-01-09_To_2026-04-09.csv')
usd_npr = currency_rate["usd_buy"].copy()
usd_npr.index = pd.to_datetime(currency_rate["Date"])
usd_npr = usd_npr.sort_index()

# Train/test split
train_size = int(len(usd_npr) * 0.8)
train_data = usd_npr[:train_size]
test_data = usd_npr[train_size:]

# Fit ARIMA model
arima_model = ARIMA(train_data, order=(5, 1, 10))
arima_fit = arima_model.fit()

# Predictions
arima_predictions = arima_fit.predict(start=len(train_data), end=len(train_data) + len(test_data) - 1, dynamic=False)

# Evaluate
arima_mse = mean_squared_error(test_data, arima_predictions)
print(f'ARIMA Model Mean Squared Error: {arima_mse}')

# Plot
plt.figure(figsize=(10, 6))
plt.plot(train_data, label='Train')
plt.plot(test_data, label='Test')
plt.plot(arima_predictions, label='Predicted', color='red')
plt.title('ARIMA Model: Actual vs Predicted')
plt.legend()
plt.savefig('plots/arima_model_predictions.png')
plt.show()