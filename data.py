import numpy as np
import pandas as pd


def generate_synthetic_data(
    n_samples=5000,
    sampling_rate_hz=10,
    spike_ratio=0.01,
    drop_ratio=0.01,
    random_seed=42,
    output_csv="synthetic_textile_sensor_data.csv",
):
    rng = np.random.default_rng(random_seed)

    # Time axis
    t = np.arange(n_samples) / sampling_rate_hz

    # ---- Normal patterns (periodic + noise + slight drift) ----
    vibration = (
        5.0
        + 0.8 * np.sin(2 * np.pi * 0.15 * t)   # low-frequency oscillation
        + 0.3 * np.sin(2 * np.pi * 1.20 * t)   # machine harmonics
        + 0.2 * np.linspace(0, 1, n_samples)   # slow drift
        + rng.normal(0, 0.25, n_samples)       # sensor noise
    )

    tension = (
        50.0
        + 2.0 * np.sin(2 * np.pi * 0.08 * t + 0.5)
        + 0.7 * np.sin(2 * np.pi * 0.9 * t)
        - 0.5 * np.linspace(0, 1, n_samples)
        + rng.normal(0, 0.6, n_samples)
    )

    # Labels: 0 = normal, 1 = anomaly
    anomaly_label = np.zeros(n_samples, dtype=int)
    anomaly_type = np.array(["normal"] * n_samples, dtype=object)

    # ---- Inject anomalies: spikes and drops ----
    n_spikes = int(n_samples * spike_ratio)
    n_drops = int(n_samples * drop_ratio)

    # Ensure no overlap between selected anomaly indices
    all_indices = np.arange(n_samples)
    spike_idx = rng.choice(all_indices, size=n_spikes, replace=False)
    remaining = np.setdiff1d(all_indices, spike_idx)
    drop_idx = rng.choice(remaining, size=n_drops, replace=False)

    # Spikes: sudden upward jumps
    vibration[spike_idx] += rng.uniform(3.0, 7.0, size=n_spikes)
    tension[spike_idx] += rng.uniform(8.0, 15.0, size=n_spikes)
    anomaly_label[spike_idx] = 1
    anomaly_type[spike_idx] = "spike"

    # Drops: sudden downward dips
    vibration[drop_idx] -= rng.uniform(3.0, 6.0, size=n_drops)
    tension[drop_idx] -= rng.uniform(7.0, 14.0, size=n_drops)
    anomaly_label[drop_idx] = 1
    anomaly_type[drop_idx] = "drop"

    # Optional clipping to keep values realistic
    vibration = np.clip(vibration, 0, None)
    tension = np.clip(tension, 0, None)

    # Build DataFrame
    df = pd.DataFrame(
        {
            "timestamp_sec": t,
            "vibration": vibration,
            "tension": tension,
            "anomaly_label": anomaly_label,
            "anomaly_type": anomaly_type,
        }
    )

    # Save to CSV
    df.to_csv(output_csv, index=False)
    df[df["anomaly_label"] == 0].to_csv("normal_data.csv", index=False)
    print(f"Saved {len(df)} rows to {output_csv}")
    print(df["anomaly_type"].value_counts())
    return df


if __name__ == "__main__":
    generate_synthetic_data()