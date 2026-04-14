import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.varmax import VARMAX
from sklearn.metrics import mean_squared_error

# Load currency data (multivariate)
currency_rate = pd.read_csv('data/currencyRate-in-Nepal-From_2000-01-09_To_2026-04-09.csv')
currency_rate['Date'] = pd.to_datetime(currency_rate['Date'])
currency_rate = currency_rate.set_index('Date').sort_index()

# Select relevant currency columns (exclude those with many zeros)
selected_columns = ['usd_buy', 'eur_buy', 'gbp_buy', 'chf_buy', 'aud_buy', 'cad_buy', 'sgd_buy', 'jpy_buy']
data = currency_rate[selected_columns].dropna()

# Train/test split
train_size = int(len(data) * 0.8)
train_data = data[:train_size]
test_data = data[train_size:]

# Fit a simpler VARMAX/VAR model
var_model = VARMAX(train_data, order=(1, 0), trend='c')
var_fit = var_model.fit(disp=False, maxiter=50)

# Forecast
forecast_steps = len(test_data)
forecast = var_fit.forecast(steps=forecast_steps)
forecast_df = pd.DataFrame(forecast, index=test_data.index, columns=selected_columns)

# Print a short summary of model performance
print('\n=== VARMAX model summary ===')
print(var_fit.summary().tables[0])


# Evaluate for one variable (e.g., usd_buy)
mse = mean_squared_error(test_data['usd_buy'], forecast_df['usd_buy'])
print(f'VAR Model MSE for usd_buy: {mse}')

# Plot for usd_buy
plt.figure(figsize=(10, 6))
plt.plot(train_data['usd_buy'], label='Train')
plt.plot(test_data['usd_buy'], label='Test')
plt.plot(forecast_df['usd_buy'], label='Forecast', color='red')
plt.title('VAR Model: usd_buy Actual vs Forecast')
plt.legend()
plt.savefig('plots/08_varmax_usd_buy_forecast.png')
plt.show()