import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error

nli_data=pd.read_csv("data/NEPSE_non-life_insurance.csv")
# print(nli_data.head())

nepse_close = nli_data["Close"].copy()
nepse_close = pd.to_numeric(nepse_close.astype(str).str.replace(',', ''), errors='coerce')
nepse_close.index = pd.to_datetime(nli_data["Date"])
nepse_close = nepse_close.sort_index()
print(nepse_close.head())


# Split the data into train and test sets
train_size = int(len(nepse_close) * 0.8)
traindata = nepse_close[:train_size]
testdata = nepse_close[train_size:]

# Check stationarity
sr = adfuller(nepse_close)
print("p-value:", sr[1])

# Fit the SARIMA model
model = SARIMAX(nepse_close, order=(1, 1, 1), seasonal_order=(1, 1, 1, 365))
ma = model.fit()

# Make predictions
predictions = ma.predict(start=len(traindata), end=len(traindata) + len(testdata) - 1, dynamic=False)

# Calculate error
error = mean_squared_error(testdata, predictions)
print(f'Mean Squared Error: {error}')

# Plot the results
plt.figure(figsize=(10, 6))
plt.plot(traindata, label='Train')
plt.plot(testdata, label='Test')
plt.plot(predictions, label='Predictions', color='red')
plt.legend()
plt.savefig('plots/sarima_model_predictions.png')
plt.show()