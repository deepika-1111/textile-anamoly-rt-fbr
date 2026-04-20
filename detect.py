import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
import time
from model import Autoencoder

# Load data
df = pd.read_csv("synthetic_textile_sensor_data.csv")

# Load scaler
scaler = joblib.load("scaler.pkl")

# Load model
model = Autoencoder(input_dim=2)
model.load_state_dict(torch.load("model.pth"))
model.eval()

# Loss
criterion = nn.MSELoss(reduction='none')

# Threshold (pre-calc using full data once)
data = df[["vibration", "tension"]].values
data_scaled = scaler.transform(data)
data_tensor = torch.tensor(data_scaled, dtype=torch.float32)

with torch.no_grad():
    reconstructed = model(data_tensor)

errors = torch.mean((data_tensor - reconstructed) ** 2, dim=1).numpy()
threshold = np.mean(errors) + 3 * np.std(errors)

print("Threshold:", threshold)
print("Starting real-time simulation...\n")

# 🚀 STREAMING LOOP
for i in range(len(df)):
    row = df.iloc[i]

    # Prepare single data point
    input_data = np.array([[row["vibration"], row["tension"]]])
    input_scaled = scaler.transform(input_data)
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    # Predict
    with torch.no_grad():
        output = model(input_tensor)

    error = torch.mean((input_tensor - output) ** 2).item()

    # Detect anomaly
    if error > threshold:
        print(f"[ALERT] Time {row['timestamp_sec']:.2f} → ANOMALY (Error: {error:.4f})")
    else:
        print(f"Time {row['timestamp_sec']:.2f} → Normal (Error: {error:.4f})")

    # Simulate real-time delay
    time.sleep(0.05)   # adjust speed here