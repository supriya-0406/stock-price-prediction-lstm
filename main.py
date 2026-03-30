import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import LSTM, Dense # type: ignore

# Load dataset
df = pd.read_csv("stock_data.csv")
data = df['Close'].values.reshape(-1,1)

# Normalize data
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Create sequences
X = []
y = []
for i in range(3, len(data_scaled)):
    X.append(data_scaled[i-3:i])
    y.append(data_scaled[i])

X, y = np.array(X), np.array(y)

# Build LSTM model
model = Sequential([
    LSTM(50, activation='relu', input_shape=(X.shape[1],1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')

# Train
model.fit(X, y, epochs=50, verbose=0)

# Predict
predicted = model.predict(X)

# Convert back to original scale
predicted_prices = scaler.inverse_transform(predicted)
actual_prices = scaler.inverse_transform(y)

# Plot
plt.plot(actual_prices, label="Actual Price")
plt.plot(predicted_prices, label="Predicted Price")
plt.legend()
plt.title("Stock Price Prediction using LSTM")
plt.show()