import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AutoReg
from sklearn.metrics import mean_squared_error

# Load data - Currency rate in Nepal
currency_rate = pd.read_csv('data/currencyRate-in-Nepal-From_2000-01-09_To_2026-04-09.csv')
usd_npr = currency_rate["usd_buy"].copy()
usd_npr = pd.to_numeric(usd_npr, errors='coerce')
usd_npr.index = pd.to_datetime(currency_rate["Date"])
usd_npr = usd_npr.sort_index()

# Visualize the USD to NPR exchange rate over time
plt.figure(figsize=(12, 6))
plt.plot(usd_npr, label='USD to NPR Exchange Rate')
plt.title('USD to NPR Exchange Rate Over Time')
plt.xlabel('Date')
plt.ylabel('Exchange Rate (USD/NPR)')
plt.legend()
plt.grid()
plt.savefig('plots/00_usd_npr_exchange_rate.png')
plt.show()

# Load data - Weather data
weather_data = pd.read_csv('data/weather-ktm.csv')
weather_tavg = pd.to_numeric(weather_data["tavg"], errors='coerce')
weather_tavg.index = pd.to_datetime(weather_data["date"])
weather_tavg = weather_tavg.sort_index()

# Visualize the average temperature in Kathmandu over time
plt.figure(figsize=(12, 6))
plt.plot(weather_tavg, label='Average Temperature in Kathmandu', color='green')
plt.title('Average Temperature in Kathmandu Over Time')
plt.xlabel('Date')
plt.ylabel('Average Temperature (°C)')
plt.legend()
plt.grid()
plt.savefig('plots/00_average_temperature_kathmandu.png')
plt.show()
