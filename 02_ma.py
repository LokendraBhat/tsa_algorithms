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

# Fit MA model
ma_model = ARIMA(train_data, order=(0, 0, 2))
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
plt.savefig('plots/ma_model_predictions.png')
plt.show()