"""
Minggu 14 - Perbandingan 4 konfigurasi dengan protokol identik:
  A Baseline NN | B GA+NN | C PSO+NN | D GA+PSO+NN
Protokol: split 70/15/15 (seed 42) sama, scaler fit pada train, maks 60 epoch + EarlyStopping
(val_loss, patience 10, restore best), 3 seed training (42, 77, 123) -> mean ± std.
Checkpoint final tiap konfigurasi = seed dengan Macro-F1 VALIDATION tertinggi (bukan test).
"""
import os
import json
import time
import joblib
import numpy as np
import tensorflow as tf
from src.pipeline_utils import load_and_split
from src.model_cnn import train_and_evaluate_cnn, DEFAULT_HPARAMS
from src.data_loader import SENSOR_SPECS, CLASS_NAMES

os.makedirs("artifacts/models", exist_ok=True)
(X_tr, y_tr), (X_va, y_va), (X_te, y_te), scaler, sensor_names = load_and_split("data/raw", seed=42)
joblib.dump(scaler, "artifacts/scaler_17ch.pkl")

ga = json.load(open("artifacts/w13_ga_results.json"))
pso = json.load(open("artifacts/w14_pso_results.json"))
ga_idx = list(ga["selected_idx"])
all_idx = list(range(17))

CONFIGS = {
    "Baseline NN": {"code": "A", "idx": all_idx, "hparams": dict(DEFAULT_HPARAMS), "file": "A_baseline_1dcnn.keras"},
    "GA+NN": {"code": "B", "idx": ga_idx, "hparams": dict(DEFAULT_HPARAMS), "file": "B_ga_1dcnn.keras"},
    "PSO+NN": {"code": "C", "idx": all_idx, "hparams": pso["experiments"]["PSO+NN"]["best_hparams"], "file": "C_pso_1dcnn.keras"},
    "GA+PSO+NN": {"code": "D", "idx": ga_idx, "hparams": pso["experiments"]["GA+PSO+NN"]["best_hparams"], "file": "D_ga_pso_1dcnn.keras"},
}
TRAIN_SEEDS = [42, 77, 123]
EPOCHS, PATIENCE = 60, 10
SCALAR_KEYS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]

results = {"protocol": {"split": "stratified 70/15/15, random_state=42", "epochs_max": EPOCHS,
                        "early_stopping": f"val_loss, patience={PATIENCE}, restore_best_weights",
                        "train_seeds": TRAIN_SEEDS,
                        "checkpoint_rule": "seed dengan F1-macro validation tertinggi",
                        "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te))},
           "models": {}}

for name, cfg in CONFIGS.items():
    idx = cfg["idx"]
    runs, best = [], None
    for s in TRAIN_SEEDS:
        tf.keras.backend.clear_session()
        model, hist, met = train_and_evaluate_cnn(
            X_tr[:, :, idx], y_tr, X_va[:, :, idx], y_va, X_te[:, :, idx], y_te,
            epochs=EPOCHS, seed=s, hparams=cfg["hparams"], patience=PATIENCE
        )
        met["seed"] = s
        runs.append({"metrics": met, "history": hist})
        print(f"{name} seed {s}: val F1={met['val']['f1_macro']:.4f} test F1={met['test']['f1_macro']:.4f} "
              f"test acc={met['test']['accuracy']:.4f} t={met['train_time_sec']}s ep={met['epochs_run']}", flush=True)
        if best is None or met["val"]["f1_macro"] > best[0]["val"]["f1_macro"]:
            best = (met, hist)
            model.save(f"artifacts/models/{cfg['file']}")

    def agg(split, key):
        v = [r["metrics"][split][key] for r in runs]
        return {"mean": float(np.mean(v)), "std": float(np.std(v)), "best": float(np.max(v))}

    results["models"][name] = {
        "code": cfg["code"], "file": f"artifacts/models/{cfg['file']}",
        "sensor_idx": idx, "sensors": [sensor_names[i] for i in idx], "n_sensors": len(idx),
        "hparams": cfg["hparams"],
        "summary": {split: {k: agg(split, k) for k in SCALAR_KEYS} for split in ["val", "test"]},
        "train_time_sec": {"mean": float(np.mean([r["metrics"]["train_time_sec"] for r in runs])),
                           "std": float(np.std([r["metrics"]["train_time_sec"] for r in runs]))},
        "n_params": runs[0]["metrics"]["n_params"],
        "checkpoint_seed": best[0]["seed"],
        "checkpoint_metrics": best[0],
        "checkpoint_history": best[1],
        "runs": [r["metrics"] for r in runs],
    }

# Waktu optimasi (biaya pencarian)
results["models"]["GA+NN"]["optimization_time_sec"] = float(sum(r["elapsed_sec"] for r in ga["seed_runs"]))
results["models"]["PSO+NN"]["optimization_time_sec"] = pso["experiments"]["PSO+NN"]["total_time_sec"]
results["models"]["GA+PSO+NN"]["optimization_time_sec"] = (
    results["models"]["GA+NN"]["optimization_time_sec"] + pso["experiments"]["GA+PSO+NN"]["total_time_sec"])
results["models"]["Baseline NN"]["optimization_time_sec"] = 0.0

with open("artifacts/w14_comparison_results.json", "w") as f:
    json.dump(results, f, indent=2)

# Pipeline inference (dipakai dashboard): urutan sensor, frekuensi asli, scaler, model per konfigurasi
pipeline = {
    "sensor_specs": [{"name": n, "freq_hz": fq, "desc": d} for n, fq, d in SENSOR_SPECS],
    "time_steps": 60, "resampling": "rata-rata per 1 detik -> 60 x 17",
    "scaler": "artifacts/scaler_17ch.pkl (StandardScaler per channel, fit pada train 17 channel; subset diambil SETELAH scaling)",
    "class_names": CLASS_NAMES,
    "models": {k: {"file": v["file"], "sensor_idx": v["sensor_idx"], "hparams": v["hparams"]}
               for k, v in results["models"].items()},
    "final_model_for_dashboard": "GA+PSO+NN",
}
with open("artifacts/inference_pipeline.json", "w") as f:
    json.dump(pipeline, f, indent=2)

# Sampel demo (unscaled, 1 Hz) dari TEST set untuk halaman Prediction beta
d = np.load("data/processed/hydraulic_1hz.npz")
from sklearn.model_selection import train_test_split
ids = np.arange(len(d["y"]))
_, tmp = train_test_split(ids, test_size=0.30, random_state=42, stratify=d["y"])
_, test_ids = train_test_split(tmp, test_size=0.50, random_state=42, stratify=d["y"][tmp])
rng = np.random.default_rng(0)
demo = []
for c in range(4):
    cand = test_ids[d["y"][test_ids] == c]
    demo += list(rng.choice(cand, size=min(5, len(cand)), replace=False))
demo = np.array(sorted(demo))
np.savez_compressed("artifacts/demo_test_samples.npz", X=d["X"][demo], y=d["y"][demo], cycle_id=demo)

print("\n=== TABEL 4 MODEL (TEST, mean ± std 3 seed) ===")
for k, v in results["models"].items():
    t = v["summary"]["test"]
    print(f"{v['code']} {k:12s} sensors={v['n_sensors']:2d} acc={t['accuracy']['mean']:.4f}±{t['accuracy']['std']:.4f} "
          f"F1m={t['f1_macro']['mean']:.4f}±{t['f1_macro']['std']:.4f} time={v['train_time_sec']['mean']:.1f}s")
