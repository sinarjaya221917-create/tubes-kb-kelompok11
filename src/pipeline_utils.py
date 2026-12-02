import os
import numpy as np
from src.data_loader import load_hydraulic_dataset
from src.preprocessing import split_and_scale

CACHE = "data/processed/hydraulic_1hz.npz"


def load_and_split(data_dir: str = "data/raw", seed: int = 42):
    """Load (dengan cache npz hasil resampling 1 Hz) + split 70/15/15 identik dengan W12/W13."""
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        X, y, sensor_names = d["X"], d["y"], list(d["sensor_names"])
    else:
        X, y, _, sensor_names, _ = load_hydraulic_dataset(data_dir)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        np.savez_compressed(CACHE, X=X, y=y, sensor_names=np.array(sensor_names))
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te), scaler = split_and_scale(X, y, seed=seed)
    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te), scaler, sensor_names
