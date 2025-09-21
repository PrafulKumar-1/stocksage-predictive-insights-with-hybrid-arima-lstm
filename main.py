import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Generate synthetic stock data
np.random.seed(42)
dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
prices = np.cumsum(np.random.normal(0, 1, 100)) + 100  # Simulate stock prices
data = pd.DataFrame({'Date': dates, 'Price': prices})
data.set_index('Date', inplace=True)

# Scale the data
scaler = MinMaxScaler()
data['Price'] = scaler.fit_transform(data['Price'].values.reshape(-1, 1))

# Split data into training and testing sets
train_size = int(len(data) * 0.8)
train, test = data.iloc[:train_size], data.iloc[train_size:]

# ARIMA Model
arima_model = ARIMA(train['Price'], order=(5, 1, 0))  # Example order, tune as needed
arima_fit = arima_model.fit()
arima_predictions = arima_fit.predict(start=len(train), end=len(data)-1)

# LSTM Model
def create_dataset(dataset, time_step=1):
    X, Y = [], []
    for i in range(len(dataset)-time_step-1):
        a = dataset[i:(i+time_step), 0]   ###i=0, 0,1,2,3-----99   100
        X.append(a)
        Y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(Y)

time_step = 10
X_train, y_train = create_dataset(train['Price'].values.reshape(-1, 1), time_step)
X_test, y_test = create_dataset(test['Price'].values.reshape(-1, 1), time_step)

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

lstm_model = Sequential()
lstm_model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1)))
lstm_model.add(LSTM(50, return_sequences=True))
lstm_model.add(LSTM(50))
lstm_model.add(Dense(1))
lstm_model.compile(loss='mean_squared_error', optimizer='adam')
lstm_model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

lstm_predictions = lstm_model.predict(X_test)
lstm_predictions = lstm_predictions.flatten()

# Inverse transform predictions
arima_predictions = scaler.inverse_transform(arima_predictions.reshape(-1, 1)).flatten()
lstm_predictions = scaler.inverse_transform(lstm_predictions.reshape(-1, 1)).flatten()
actual_prices = scaler.inverse_transform(test['Price'].values.reshape(-1, 1)).flatten()

# Combine predictions (simple average)
combined_predictions = (arima_predictions + lstm_predictions) / 2

# Plotting the results
plt.figure(figsize=(12, 6))
plt.plot(data.index[train_size:], actual_prices, label='Actual Prices', color='blue')
plt.plot(data.index[train_size:], arima_predictions, label='ARIMA Predictions', color='orange')
plt.plot(data.index[train_size+time_step+1:], combined_predictions[time_step+1:], label='Combined Predictions', color='green') # Adjust index for LSTM time_step
plt.xlabel('Date')
plt.ylabel('Stock Price')
plt.title('Stock Price Prediction using Hybrid ARIMA-LSTM')
plt.legend()
plt.grid(True)
plt.show()