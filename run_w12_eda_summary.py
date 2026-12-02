"""Membuat ulang artifacts/w12_eda_summary.json (format sama dengan run_w12_baseline.py) tanpa training."""
import json
from src.data_loader import load_hydraulic_dataset, CLASS_NAMES
X, y, _, sensor_names, missing = load_hydraulic_dataset("data/raw")
json.dump({
    "n_samples": int(X.shape[0]), "time_steps": int(X.shape[1]), "n_channels": int(X.shape[2]),
    "class_distribution": {CLASS_NAMES[i]: int((y == i).sum()) for i in range(4)},
    "sensor_stats": [{"sensor": n, "mean": round(float(X[:, :, i].mean()), 4), "std": round(float(X[:, :, i].std()), 4),
                      "min": round(float(X[:, :, i].min()), 4), "max": round(float(X[:, :, i].max()), 4),
                      "missing": missing[n]} for i, n in enumerate(sensor_names)]
}, open("artifacts/w12_eda_summary.json", "w"), indent=2)
