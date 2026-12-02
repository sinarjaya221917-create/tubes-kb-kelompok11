import os
import json
import joblib
import numpy as np
import pandas as pd
from src.data_loader import load_hydraulic_dataset, CLASS_NAMES
from src.preprocessing import split_and_scale
from src.model_cnn import train_and_evaluate_cnn

os.makedirs("artifacts", exist_ok=True)

# 1. Load & Validasi Dataset
X, y, profile, sensor_names, missing_report = load_hydraulic_dataset("data/raw")
print(f"Dataset loaded: X={X.shape}, y={y.shape}")

# 2. Statistik Deskriptif & Distribusi Kelas untuk EDA
class_counts = {CLASS_NAMES[i]: int((y == i).sum()) for i in range(len(CLASS_NAMES))}
sensor_stats = []
for idx, name in enumerate(sensor_names):
    vals = X[:, :, idx]
    sensor_stats.append({
        "sensor": name,
        "mean": round(float(vals.mean()), 4),
        "std": round(float(vals.std()), 4),
        "min": round(float(vals.min()), 4),
        "max": round(float(vals.max()), 4),
        "missing": missing_report[name]
    })

eda_summary = {
    "n_samples": int(X.shape[0]),
    "time_steps": int(X.shape[1]),
    "n_channels": int(X.shape[2]),
    "class_distribution": class_counts,
    "sensor_stats": sensor_stats
}
with open("artifacts/w12_eda_summary.json", "w") as f:
    json.dump(eda_summary, f, indent=2)

# 3. Split Aman (70/15/15) & Scaling
(X_tr, y_tr), (X_va, y_va), (X_te, y_te), scaler = split_and_scale(X, y, seed=42)
joblib.dump(scaler, "artifacts/scaler_w12.pkl")

# 4. Training Baseline 1D-CNN (17 Sensor)
baseline_model, history, baseline_metrics = train_and_evaluate_cnn(
    X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=40, batch_size=32, seed=42, verbose=1
)
baseline_model.save("artifacts/baseline_1dcnn.keras")

with open("artifacts/w12_baseline_results.json", "w") as f:
    json.dump({"history": history, "metrics": baseline_metrics}, f, indent=2)

print("\n=== HASIL BASELINE 1D-CNN (17 SENSOR) ===")
print("Validation Metrics:", baseline_metrics["val"])
print("Test Metrics:", baseline_metrics["test"])
