"""
Minggu 14 - PSO hyperparameter optimization 1D-CNN.
  Eksperimen C (PSO + NN)      : PSO pada 17 sensor
  Eksperimen D (GA + PSO + NN) : PSO pada subset sensor hasil GA (artifacts/w13_ga_results.json)
Fitness = Macro-F1 validation. Test set TIDAK digunakan di sini.
"""
import os
import json
import numpy as np
from src.pipeline_utils import load_and_split
from src.pso_optimizer import PSOHyperparameterOptimizer, SEARCH_SPACE, BATCH_CHOICES

os.makedirs("artifacts", exist_ok=True)
(X_tr, y_tr), (X_va, y_va), _, _, sensor_names = load_and_split("data/raw", seed=42)

with open("artifacts/w13_ga_results.json") as f:
    ga = json.load(f)
ga_idx = np.array(ga["selected_idx"])

PSO_SEEDS = [42, 77, 123]
PSO_KW = dict(n_particles=8, max_iter=10, w_max=0.9, w_min=0.4, c1=1.5, c2=1.5,
              v_max_frac=0.2, eval_epochs=20, eval_patience=5, patience=4)

experiments = {
    "PSO+NN": np.arange(17),
    "GA+PSO+NN": ga_idx,
}

out = {
    "search_space": [{"name": n, "low": lo, "high": hi, "type": t} for n, lo, hi, t in SEARCH_SPACE],
    "batch_choices": BATCH_CHOICES,
    "pso_params": PSO_KW,
    "fitness": "Macro-F1 pada validation set (model dilatih pada train set, maks 20 epoch + EarlyStopping patience 5)",
    "seeds": PSO_SEEDS,
    "experiments": {},
}

for label, idx in experiments.items():
    runs = []
    for s in PSO_SEEDS:
        print(f"\n=== {label} | seed {s} | {len(idx)} sensor ===", flush=True)
        pso = PSOHyperparameterOptimizer(seed=s, **PSO_KW)
        res = pso.optimize(X_tr[:, :, idx], y_tr, X_va[:, :, idx], y_va, label=label)
        runs.append(res)
        print(f"{label} seed {s}: best F1={res['best_fitness']} | {res['best_hparams']} | {res['elapsed_sec']} s", flush=True)
    fits = [r["best_fitness"] for r in runs]
    best = max(runs, key=lambda r: r["best_fitness"])
    out["experiments"][label] = {
        "sensor_idx": [int(i) for i in idx],
        "sensors": [sensor_names[i] for i in idx],
        "stats": {"best": float(np.max(fits)), "mean": float(np.mean(fits)), "std": float(np.std(fits))},
        "best_seed": best["seed"],
        "best_hparams": best["best_hparams"],
        "total_model_trainings": int(sum(r["n_model_trainings"] for r in runs)),
        "total_time_sec": float(sum(r["elapsed_sec"] for r in runs)),
        "runs": runs,
    }
    with open("artifacts/w14_pso_results.json", "w") as f:
        json.dump(out, f, indent=2)

print("\n=== RINGKASAN PSO ===")
for k, v in out["experiments"].items():
    print(k, v["stats"], v["best_hparams"])
