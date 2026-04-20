## Textile Anomaly Detection System
This project implements an anomaly detection system for textile manufacturing using sensor data (vibration and tension) and an autoencoder neural network.

## Project Flow
1. Generate synthetic sensor data
2. Train autoencoder on normal data
3. Detect anomalies using reconstruction error
4. Visualize results using a Streamlit dashboard

## Project Structure
textile-anomaly-detection/
│
├── data.py              # Generate synthetic data
├── model.py             # Autoencoder model
├── train.py             # Train model
├── detect.py            # Detect anomalies
├── app.py               # Streamlit dashboard
├── requirements.txt     # Dependencies
├── README.md            # Project documentation

## Installation
Install required libraries:
pip install -r requirements.txt

## Execution Steps
### 1. Generate Data
python data.py
### 2. Train Model
python train.py
### 3. Detect Anomalies
python detect.py
### 4. Launch Dashboard
streamlit run app.py

## Output

* CSV files containing sensor data and anomaly detection results
* Interactive dashboard displaying sensor trends and detected anomalies

## Features

* Unsupervised anomaly detection using autoencoder
* Sensor-based analysis (vibration and tension)
* Simulated real-time monitoring
* Visualization of anomalies and reconstruction error

## Technologies Used

* Python
* PyTorch
* Pandas, NumPy
* Scikit-learn
* Streamlit

## Note

This project simulates an industrial IoT anomaly detection system using synthetic data. It can be extended to work with real sensor streams in production environments.

## Team Members
T.Manideepika
Siri Regonda
Gopu Srija
