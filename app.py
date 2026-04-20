import streamlit as st
import pandas as pd
import numpy as np
import torch
import joblib
import time
import matplotlib.pyplot as plt
from model import Autoencoder
import pyttsx3

engine = pyttsx3.init()

st.set_page_config(layout="wide")

st.title("Real-Time Textile Anomaly Detection")
status_placeholder = st.empty()
# Load data
df = pd.read_csv("synthetic_textile_sensor_data.csv")

# Load scaler & model
scaler = joblib.load("scaler.pkl")
model = Autoencoder(input_dim=2)
model.load_state_dict(torch.load("model.pth"))
model.eval()

# Pre-calculate threshold
data = df[["vibration", "tension"]].values
data_scaled = scaler.transform(data)
data_tensor = torch.tensor(data_scaled, dtype=torch.float32)

with torch.no_grad():
    reconstructed = model(data_tensor)

errors = torch.mean((data_tensor - reconstructed) ** 2, dim=1).numpy()
threshold = np.mean(errors) + 1.0 * np.std(errors)

st.write(f"Threshold: {threshold:.5f}")

# Placeholders for live update
chart_placeholder = st.empty()
error_placeholder = st.empty()
alert_placeholder = st.empty()

# Store history
vibration_list = []
tension_list = []
error_list = []
time_list = []

window_size = 20  # sliding window

for i in range(len(df)):

    row = df.iloc[i]

    # Prepare input
    input_data = np.array([[row["vibration"], row["tension"]]])
    input_scaled = scaler.transform(input_data)
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    # Predict
    with torch.no_grad():
        output = model(input_tensor)

    error = torch.mean((input_tensor - output) ** 2).item()

    # Store values
    vibration_list.append(row["vibration"])
    tension_list.append(row["tension"])
    error_list.append(error)
    time_list.append(row["timestamp_sec"])

    # Keep only last N points (sliding window)
    vibration_plot = vibration_list[-window_size:]
    tension_plot = tension_list[-window_size:]
    error_plot = error_list[-window_size:]
    time_plot = time_list[-window_size:]

    # Plot sensor data
    fig1, ax1 = plt.subplots()
    ax1.plot(time_plot, vibration_plot, label="Vibration")
    ax1.plot(time_plot, tension_plot, label="Tension")

    # Highlight anomaly
    if error > threshold:
        ax1.scatter(time_plot[-1], vibration_plot[-1], color='red')

    ax1.legend()
    ax1.set_title("Live Sensor Data")

    chart_placeholder.pyplot(fig1)
    plt.close(fig1)

    # Plot error
    fig2, ax2 = plt.subplots()
    ax2.plot(time_plot, error_plot, label="Reconstruction Error")
    ax2.axhline(y=threshold, color='red', linestyle='--', label="Threshold")
    ax2.legend()
    ax2.set_title("Live Error")

    error_placeholder.pyplot(fig2)
    plt.close(fig2)

    # Alert
    if error > threshold:
        alert_placeholder.error(f"ALERT at time {row['timestamp_sec']:.2f} (Error: {error:.4f})")

        # 🔊 SOUND ALERT (simple browser beep)
        if error > threshold:
            status_placeholder.metric("System Status", "FAULT DETECTED", delta="Anomaly")
            alert_placeholder.error(f"Anomaly at time {row['timestamp_sec']:.2f}")

            engine.say("Anomaly detected")
            engine.runAndWait()
        else:
            status_placeholder.metric("System Status", "NORMAL")
            alert_placeholder.info("System Operating Normally")
    else:
        alert_placeholder.success("System Normal")

    time.sleep(0.1)