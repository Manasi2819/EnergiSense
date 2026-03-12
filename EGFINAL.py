import pandas as pd

df_csv = pd.read_csv('/content/energy_data 2.csv')

# Convert 'Timestep' to datetime format
df_csv['Timestamp'] = pd.to_datetime(df_csv['Timestamp'], format='%Y-%m-%d %H:%M:%S')

# Group by hourly Timestampand sum energy consumption
df_hourly_csv = df_csv.groupby(pd.Grouper(key='Timestamp', freq='H')).agg({
    'Energy_Consumption_kWh': 'sum'
}).reset_index()

# Add time features
df_hourly_csv['Hour'] = df_hourly_csv['Timestamp'].dt.hour
df_hourly_csv['DayOfWeek'] = df_hourly_csv['Timestamp'].dt.dayofweek
df_hourly_csv['IsWeekend'] = df_hourly_csv['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)

# Preview processed data ready for normalization and LSTM
df_hourly_csv.head()


import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Step 1: Normalize energy consumption (0–1 scale)
scaler = MinMaxScaler()
df_hourly_csv['Energy_Norm'] = scaler.fit_transform(df_hourly_csv[['Energy_Consumption_kWh']])

# Step 2: Create sequences for LSTM (past 24 time steps -> next 24 time steps)
sequence_length = 24  # past 24 hours
forecast_horizon = 24  # predict next 24 hours

sequences = []
labels = []

energy_series = df_hourly_csv['Energy_Norm'].values

for i in range(len(energy_series) - sequence_length - forecast_horizon + 1):
    seq = energy_series[i:i+sequence_length]
    label = energy_series[i+sequence_length:i+sequence_length+forecast_horizon]
    sequences.append(seq)
    labels.append(label)

# Convert to numpy arrays and reshape for LSTM
X = np.array(sequences)
y = np.array(labels)
X = X.reshape((X.shape[0], X.shape[1], 1))  # [samples, time steps, features]

# Step 3: Build LSTM model
model = Sequential()
model.add(LSTM(100, activation='relu', input_shape=(sequence_length, 1)))
model.add(Dense(forecast_horizon))  # Output 24 future values
model.compile(optimizer='adam', loss='mse')

# Train the model (increase epochs for better performance with real data)
model.fit(X, y, epochs=50, verbose=1)

# Step 4: Predict next 24 hours energy consumption
# Use the last 24 real data points as input
last_seq = energy_series[-sequence_length:]  # last 24 data points
last_seq = last_seq.reshape((1, sequence_length, 1))

# Predict normalized values for next 24 hours
predicted_norm = model.predict(last_seq)[0]  # shape (24,)

# Inverse transform each predicted value to get kWh
predicted_kWh = scaler.inverse_transform(predicted_norm.reshape(-1, 1)).flatten()

# Fix: Ensure demand is non-negative
predicted_kWh = np.clip(predicted_kWh, 0, None)  # Replace negatives with 0

# Display predicted 24-hour energy consumption
print("Predicted energy consumption for next 24 hours (in kWh):")
for i, val in enumerate(predicted_kWh, start=1):
    print(f"Hour {i}: {val:.3f} kWh")

# Calculate total predicted energy demand
total_kWh = np.sum(predicted_kWh)

# Display result as sentence
print(f"\n\nThe energy demand prediction for the next day is {total_kWh:.2f} kWh.")

np.save('predicted_demand.npy', predicted_kWh)



import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import ConvLSTM2D, Flatten, Dense, Reshape

# Load synthetic renewable data
df = pd.read_csv('synthetic_renewable_data.csv')

# Features (input) and Targets (output)
features = ['Sunlight_Intensity_Wm2', 'Wind_Speed_mps', 'Cloud_Cover_pct']
targets = ['Solar_Output_kWh', 'Wind_Output_kWh']

# Step 1: Normalize both inputs and outputs
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_x.fit_transform(df[features])
Y_scaled = scaler_y.fit_transform(df[targets])

# Step 2: Create rolling windows
# Input: Past 30 hours of features
# Output: Next 24 hours of targets
X_train, Y_train = [], []
for i in range(len(df) - 54):  # 30 inputs + 24 outputs = 54 total window
    X_seq = X_scaled[i:i+30]              # Shape: (30, 3)
    Y_seq = Y_scaled[i+30:i+54]           # Shape: (24, 2)
    X_train.append(X_seq)
    Y_train.append(Y_seq)

# Convert to numpy arrays and reshape for ConvLSTM2D
# ConvLSTM2D input shape: (samples, 30, 1, 1, 3) => [time, rows, cols, channels]
X_train = np.array(X_train).reshape(-1, 30, 1, 1, 3)
Y_train = np.array(Y_train).reshape(-1, 24, 2)  # 24 time steps, 2 outputs per step

# Step 3: Build ConvLSTM2D Model
model = Sequential()
model.add(ConvLSTM2D(filters=32, kernel_size=(1,1), input_shape=(30,1,1,3), return_sequences=False))
model.add(Flatten())
model.add(Dense(48))              # 24*2 = 48 outputs flattened
model.add(Reshape((24, 2)))       # Reshape back to (24 hours, 2 outputs)

model.compile(optimizer='adam', loss='mse')
model.fit(X_train, Y_train, epochs=50, verbose=1)

# Step 4: Predict next 24 hours using the last 30 hours of data
X_input = X_scaled[-30:].reshape(1, 30, 1, 1, 3)  # Most recent 30 time steps
forecast_scaled = model.predict(X_input)         # Shape: (1, 24, 2)

# Inverse scale to original kWh values
forecast = scaler_y.inverse_transform(forecast_scaled[0])  # Shape: (24, 2)

# Optional: Display total and hourly values
total_solar = np.sum(forecast[:, 0])
total_wind = np.sum(forecast[:, 1])

print(f"\nForecasted Renewable Output for Next Day (24 hours):")
for i in range(24):
    print(f"Hour {i+1}: Solar = {forecast[i,0]:.2f} kWh, Wind = {forecast[i,1]:.2f} kWh")

print(f"\nTotal Solar Generation = {total_solar:.2f} kWh")
print(f"Total Wind Generation  = {total_wind:.2f} kWh")

np.save('solar_forecast.npy', forecast[:,0])
np.save('wind_forecast.npy', forecast[:,1])