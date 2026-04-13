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

# Fit ARMA model: d=0 means no differencing — pure ARMA(5,2)
arma_model = ARIMA(train_data, order=(5, 0, 2))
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
plt.title('ARMA(5,2) Model: Actual vs Predicted')
plt.legend()
plt.savefig('plots/arma_model_predictions.png')
plt.show()