# train.py

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from model import Autoencoder

# Load normal data
df = pd.read_csv("normal_data.csv")

# Use only sensor columns
data = df[["vibration", "tension"]].values

# Normalize data
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)

# Convert to tensor
data_tensor = torch.tensor(data_scaled, dtype=torch.float32)

# Initialize model
model = Autoencoder(input_dim=2)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
epochs = 50
for epoch in range(epochs):
    model.train()

    output = model(data_tensor)
    loss = criterion(output, data_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}")

# Save model
torch.save(model.state_dict(), "model.pth")

# Save scaler
import joblib
joblib.dump(scaler, "scaler.pkl")

print("Training complete. Model saved as model.pth")