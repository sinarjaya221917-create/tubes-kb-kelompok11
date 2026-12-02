"""Pipeline inference: raw cycle (60 x 17, 1 Hz) -> scaler -> subset sensor -> 1D-CNN -> probabilitas kelas."""
import json
import joblib
import numpy as np
import tensorflow as tf

from src.data_loader import resample_cycle_matrix


class HydraulicPredictor:
    def __init__(self, pipeline_path: str = "artifacts/inference_pipeline.json", model_name: str = None):
        with open(pipeline_path) as f:
            self.cfg = json.load(f)
        self.scaler = joblib.load("artifacts/scaler_17ch.pkl")
        self.model_name = model_name or self.cfg["final_model_for_dashboard"]
        m = self.cfg["models"][self.model_name]
        self.sensor_idx = np.array(m["sensor_idx"])
        self.model = tf.keras.models.load_model(m["file"])
        self.class_names = self.cfg["class_names"]
        self.sensor_names = [s["name"] for s in self.cfg["sensor_specs"]]

    @staticmethod
    def from_raw_rates(sensor_dict: dict, specs: list) -> np.ndarray:
        """sensor_dict: {nama: array panjang 60*freq} -> matriks (60, 17) 1 Hz."""
        cols = [resample_cycle_matrix(np.asarray(sensor_dict[s["name"]], float)[None, :], s["freq_hz"])[0]
                for s in specs]
        return np.stack(cols, axis=-1)

    def predict_proba(self, X_1hz: np.ndarray) -> np.ndarray:
        """X_1hz: (n, 60, 17) atau (60, 17), nilai fisik (belum di-scale)."""
        X = np.asarray(X_1hz, dtype=np.float32)
        if X.ndim == 2:
            X = X[None]
        n, t, c = X.shape
        Xs = self.scaler.transform(X.reshape(-1, c)).reshape(n, t, c)[:, :, self.sensor_idx]
        return self.model.predict(Xs, verbose=0)

    def predict(self, X_1hz):
        p = self.predict_proba(X_1hz)
        return [self.class_names[i] for i in p.argmax(1)], p
