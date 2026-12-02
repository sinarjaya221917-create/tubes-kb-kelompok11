import os
import numpy as np
import pandas as pd

SENSOR_SPECS = [
    ("PS1", 100, "Pressure 1 (bar)"),
    ("PS2", 100, "Pressure 2 (bar)"),
    ("PS3", 100, "Pressure 3 (bar)"),
    ("PS4", 100, "Pressure 4 (bar)"),
    ("PS5", 100, "Pressure 5 (bar)"),
    ("PS6", 100, "Pressure 6 (bar)"),
    ("EPS1", 100, "Motor Power (W)"),
    ("FS1", 10, "Volume Flow 1 (l/min)"),
    ("FS2", 10, "Volume Flow 2 (l/min)"),
    ("TS1", 1, "Temperature 1 (°C)"),
    ("TS2", 1, "Temperature 2 (°C)"),
    ("TS3", 1, "Temperature 3 (°C)"),
    ("TS4", 1, "Temperature 4 (°C)"),
    ("VS1", 1, "Vibration (mm/s)"),
    ("CE", 1, "Cooling Efficiency (%)"),
    ("CP", 1, "Cooling Power (kW)"),
    ("SE", 1, "Efficiency Factor (%)"),
]

CLASS_NAMES = [
    "Healthy",
    "Minor Degradation",
    "Maintenance Required",
    "Critical"
]


def resample_cycle_matrix(raw: np.ndarray, freq: int) -> np.ndarray:
    """Resampling satu sensor (n_cycles, 60*freq) -> (n_cycles, 60) dengan rata-rata per detik."""
    n_cycles = raw.shape[0]
    if freq > 1:
        return raw.reshape(n_cycles, 60, freq).mean(axis=2)
    return raw[:, :60]


def load_hydraulic_dataset(data_dir: str = "data/raw"):
    """
    Memuat 17 file sensor UCI ID 447, melakukan resampling ke 1 Hz (60 langkah waktu),
    dan membentuk 4 kelas status kesehatan komponen dari profile.txt.
    """
    channel_arrays = []
    missing_report = {}

    for name, freq, _ in SENSOR_SPECS:
        filepath = os.path.join(data_dir, f"{name}.txt")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File sensor tidak ditemukan: {filepath}")

        raw = pd.read_csv(filepath, sep=r"\s+", header=None).values
        missing_report[name] = int(np.isnan(raw).sum())
        channel_arrays.append(resample_cycle_matrix(raw, freq))

    # Shape akhir X: (2205, 60, 17)
    X = np.stack(channel_arrays, axis=-1).astype(np.float32)

    # Kolom profile: [0: Cooler, 1: Valve, 2: Pump Leakage, 3: Accumulator, 4: Stable Flag]
    profile_path = os.path.join(data_dir, "profile.txt")
    profile = pd.read_csv(profile_path, sep=r"\s+", header=None).values

    cooler_map = {100: 0, 20: 1, 3: 3}
    valve_map = {100: 0, 90: 1, 80: 2, 73: 3}
    pump_map = {0: 0, 1: 1, 2: 3}
    acc_map = {130: 0, 115: 1, 100: 2, 90: 3}

    s_cooler = np.vectorize(cooler_map.get)(profile[:, 0])
    s_valve = np.vectorize(valve_map.get)(profile[:, 1])
    s_pump = np.vectorize(pump_map.get)(profile[:, 2])
    s_acc = np.vectorize(acc_map.get)(profile[:, 3])

    # Status kesehatan sistem = kondisi komponen terburuk pada siklus tsb
    y = np.maximum.reduce([s_cooler, s_valve, s_pump, s_acc]).astype(np.int64)

    sensor_names = [s[0] for s in SENSOR_SPECS]
    return X, y, profile, sensor_names, missing_report
