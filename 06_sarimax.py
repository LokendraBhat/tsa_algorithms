import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error

# Load data
weather_data = pd.read_csv('data/weather-ktm.csv')
weather_tavg = pd.to_numeric(weather_data["tavg"], errors='coerce')
weather_tavg.index = pd.to_datetime(weather_data["date"])
weather_tavg = weather_tavg.sort_index()

data_series = pd.Series(weather_tavg.values)

# Parse date
weather_data["date"] = pd.to_datetime(weather_data["date"])
df = weather_data.set_index("date").sort_index()

# Drop rows with missing target
df = df.dropna(subset=["tavg"])
df = df.asfreq("D")
df = df.interpolate(method="time") # fill missing values properly

# Feature engineering (yearly seasonality)
df["day_of_year"] = df.index.dayofyear
df["sin_year"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
df["cos_year"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

# Target
y = df["tavg"]
# Exogenous variables
X = df[["tmin", "tmax", "prcp", "wspd", "pres", "sin_year", "cos_year"]].interpolate(method='linear').ffill().bfill()

# Train-test split
split = int(len(df) * 0.8)
y_train, y_test = y[:split], y[split:]
X_train, X_test = X[:split], X[split:]

# SARIMAX model
model = SARIMAX(y_train, 
                exog=X_train,
                order=(1,1,1),
                seasonal_order=(1,0,1,7)
                )

result = model.fit(disp=False)

# Predictions
pred = result.predict(
    start=len(y_train),
    end=len(y_train) + len(y_test) - 1,
    exog=X_test
)

# Calculate error
error = mean_squared_error(y_test, pred)
print(f'Mean Squared Error: {error}')

pred.index = y_test.index

# Plot the results
plt.figure(figsize=(10, 6))
plt.plot(y_train, label='Train')
plt.plot(y_test, label='Test')
plt.plot(pred, label='Predictions', color='red')
plt.title('SARIMAX Model: Actual vs Predicted')
plt.legend()
plt.savefig('plots/06_sarimax_model_predictions.png')
plt.show()


## Summary - in this Exogenous Regressor version of SARIMA (SARIMAX), 
# we fit a model to the Kathmandu weather temperature data, incorporating exogenous variables like 
# min/max temperature, precipitation, wind speed, pressure, and seasonal components (sine and cosine of day of year).
# We evaluate the model's performance using Mean Squared Error. 
# The predictions are visualized against the actual test data to assess the model's accuracy.
