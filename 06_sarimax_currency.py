import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error

# Load data
currency_rate = pd.read_csv('data/currencyRate-in-Nepal-From_2000-01-09_To_2026-04-09.csv')
usd_npr = currency_rate["usd_buy"].copy()
usd_npr.index = pd.to_datetime(currency_rate["Date"])
usd_npr = usd_npr.sort_index()
print(usd_npr.head())

# Train/test split
train_size = int(len(usd_npr) * 0.8)
traindata = usd_npr[:train_size]
testdata = usd_npr[train_size:]

# Check stationarity
sr = adfuller(usd_npr)
print("p-value:", sr[1])

# Fit the SARIMAX model - SARIMA with Exogenous Regressors (SARIMAX)
model = SARIMAX(usd_npr, order=(5, 1, 10), seasonal_order=(1, 1, 1, 365))
ma = model.fit()

# Make predictions
predictions = ma.predict(start=len(traindata), end=len(traindata)+ len(testdata) - 1, dynamic=False)

# Calculate error
error = mean_squared_error(testdata, predictions)
print(f'Mean Squared Error: {error}')

# Plot the results
plt.figure(figsize=(10, 6))
plt.plot(traindata, label='Train')
plt.plot(testdata, label='Test')
plt.plot(predictions, label='Predictions', color='red')
plt.title('SARIMAX Model: Actual vs Predicted')
plt.legend()
plt.savefig('plots/06_sarimax_model_predictions.png')
plt.show()


## Summary - in this Exogenous Regressor version of SARIMA (SARIMAX), 
# we fit a model to the USD/NPR exchange rate data, check for stationarity, 
# and evaluate the model's performance using Mean Squared Error. 
# The predictions are visualized against the actual test data to assess the model's accuracy.
