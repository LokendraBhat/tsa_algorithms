import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf

weather_data = pd.read_csv('data/weather-ktm.csv')
weather_tavg = pd.to_numeric(weather_data["tavg"], errors='coerce')
weather_tavg.index = pd.to_datetime(weather_data["date"])
weather_tavg = weather_tavg.sort_index()

data_series = pd.Series(weather_tavg.values)


# Split the data into train and test sets
train_size = int(len(data_series) * 0.8)
traindata = data_series[:train_size]
testdata = data_series[train_size:]

# Check stationarity
sr = adfuller(data_series.dropna())
print("p-value:", sr[1])

# Plot ACF to determine the order of the SARIMA model
plot_acf(data_series, lags=100)
plt.show()

# Fit the SARIMA model
model = SARIMAX(traindata, order=(5, 1, 2), seasonal_order=(1,1,1,365))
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
plt.savefig('plots/05_sarima_model_predictions.png')
plt.show()