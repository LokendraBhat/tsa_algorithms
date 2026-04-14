import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# Load data
currency_rate = pd.read_csv('data/currencyRate-in-Nepal-From_2000-01-09_To_2026-04-09.csv')
usd_npr = currency_rate["usd_buy"].copy()
usd_npr.index = pd.to_datetime(currency_rate["Date"])
usd_npr = usd_npr.sort_index()
data_series = pd.Series(usd_npr.values)

# Train/test split
train_size = int(len(data_series) * 0.8)
train_data = data_series[:train_size]
test_data = data_series[train_size:]

## Selecting ARIMA order (p,d,q) - This is a simple grid search. 
# In practice, you might want to use more sophisticated methods or criteria like AIC/BIC.
# for p in range(3):
#     for d in range(2):
#         for q in range(3):
#             try:
#                 model = ARIMA(train_data, order=(p,d,q)).fit()
#                 print((p,d,q), model.aic)
#             except:
#                 pass

# Fit ARIMA model
model = ARIMA(train_data, order=(1,1,1)) #, enforce_stationarity=False, enforce_invertibility=False)
arima_fit = model.fit()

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
plt.savefig('plots/04_arima_model_predictions.png')
plt.show()