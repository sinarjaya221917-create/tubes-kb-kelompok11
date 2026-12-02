"""
Revisi Minggu 14: jalankan ulang hanya konfigurasi yang bergantung pada GA (B: GA+NN, D: GA+PSO+NN)
memakai subset sensor GA ASLI Minggu 13 (artifacts/w13_ga_results.json, 8 sensor).
Model A (Baseline) dan C (PSO+NN, 17 sensor) tidak bergantung pada GA sehingga hasilnya dipertahankan.
Protokol identik dengan run_w14_pso.py dan run_w14_experiments.py.
"""
import json, sys, time
import numpy as np
import tensorflow as tf
from src.pipeline_utils import load_and_split
from src.pso_optimizer import PSOHyperparameterOptimizer
from src.model_cnn import train_and_evaluate_cnn, DEFAULT_HPARAMS

stage = sys.argv[1] if len(sys.argv) > 1 else "all"
(X_tr, y_tr), (X_va, y_va), (X_te, y_te), scaler, sensor_names = load_and_split("data/raw", seed=42)
ga = json.load(open("artifacts/w13_ga_results.json"))
ga_idx = list(ga["selected_idx"])
print("Subset GA:", [sensor_names[i] for i in ga_idx], flush=True)

pso_all = json.load(open("artifacts/w14_pso_results.json"))
PSO_KW = pso_all["pso_params"]; PSO_SEEDS = pso_all["seeds"]

if stage in ("all", "pso"):
    runs = []
    idx = np.array(ga_idx)
    for s in PSO_SEEDS:
        print(f"\n=== GA+PSO+NN | seed {s} | {len(idx)} sensor ===", flush=True)
        pso = PSOHyperparameterOptimizer(seed=s, **PSO_KW)
        res = pso.optimize(X_tr[:, :, idx], y_tr, X_va[:, :, idx], y_va, label="GA+PSO+NN")
        runs.append(res)
        print(f"GA+PSO+NN seed {s}: best F1={res['best_fitness']} | {res['best_hparams']} | {res['elapsed_sec']} s", flush=True)
    fits = [r["best_fitness"] for r in runs]
    best = max(runs, key=lambda r: r["best_fitness"])
    pso_all["experiments"]["GA+PSO+NN"] = {
        "sensor_idx": [int(i) for i in idx], "sensors": [sensor_names[i] for i in idx],
        "stats": {"best": float(np.max(fits)), "mean": float(np.mean(fits)), "std": float(np.std(fits))},
        "best_seed": best["seed"], "best_hparams": best["best_hparams"],
        "total_model_trainings": int(sum(r["n_model_trainings"] for r in runs)),
        "total_time_sec": float(sum(r["elapsed_sec"] for r in runs)), "runs": runs,
    }
    json.dump(pso_all, open("artifacts/w14_pso_results.json", "w"), indent=2)
    print("PSO selesai:", pso_all["experiments"]["GA+PSO+NN"]["stats"], best["best_hparams"], flush=True)

if stage in ("all", "train"):
    cmp_ = json.load(open("artifacts/w14_comparison_results.json"))
    SCALAR_KEYS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]
    TRAIN_SEEDS = cmp_["protocol"]["train_seeds"]; EPOCHS = cmp_["protocol"]["epochs_max"]; PATIENCE = 10
    cfgs = {"GA+NN": ("B", dict(DEFAULT_HPARAMS), "B_ga_1dcnn.keras"),
            "GA+PSO+NN": ("D", pso_all["experiments"]["GA+PSO+NN"]["best_hparams"], "D_ga_pso_1dcnn.keras")}
    for name, (code, hp, fn) in cfgs.items():
        runs, best = [], None
        for s in TRAIN_SEEDS:
            tf.keras.backend.clear_session()
            model, hist, met = train_and_evaluate_cnn(X_tr[:, :, ga_idx], y_tr, X_va[:, :, ga_idx], y_va,
                                                      X_te[:, :, ga_idx], y_te, epochs=EPOCHS, seed=s,
                                                      hparams=hp, patience=PATIENCE)
            met["seed"] = s
            runs.append({"metrics": met, "history": hist})
            print(f"{name} seed {s}: val F1={met['val']['f1_macro']:.4f} test F1={met['test']['f1_macro']:.4f} "
                  f"test acc={met['test']['accuracy']:.4f} t={met['train_time_sec']}s ep={met['epochs_run']}", flush=True)
            if best is None or met["val"]["f1_macro"] > best[0]["val"]["f1_macro"]:
                best = (met, hist); model.save(f"artifacts/models/{fn}")
        agg = lambda sp, k: {"mean": float(np.mean([r["metrics"][sp][k] for r in runs])),
                             "std": float(np.std([r["metrics"][sp][k] for r in runs])),
                             "best": float(np.max([r["metrics"][sp][k] for r in runs]))}
        cmp_["models"][name] = {
            "code": code, "file": f"artifacts/models/{fn}", "sensor_idx": ga_idx,
            "sensors": [sensor_names[i] for i in ga_idx], "n_sensors": len(ga_idx), "hparams": hp,
            "summary": {sp: {k: agg(sp, k) for k in SCALAR_KEYS} for sp in ["val", "test"]},
            "train_time_sec": {"mean": float(np.mean([r["metrics"]["train_time_sec"] for r in runs])),
                               "std": float(np.std([r["metrics"]["train_time_sec"] for r in runs]))},
            "n_params": runs[0]["metrics"]["n_params"], "checkpoint_seed": best[0]["seed"],
            "checkpoint_metrics": best[0], "checkpoint_history": best[1], "runs": [r["metrics"] for r in runs],
        }
    ga_t = float(sum(r["elapsed_sec"] for r in ga["seed_runs"]))
    cmp_["models"]["GA+NN"]["optimization_time_sec"] = ga_t
    cmp_["models"]["GA+PSO+NN"]["optimization_time_sec"] = ga_t + pso_all["experiments"]["GA+PSO+NN"]["total_time_sec"]
    cmp_["models"] = {k: cmp_["models"][k] for k in ["Baseline NN", "GA+NN", "PSO+NN", "GA+PSO+NN"]}
    cmp_["revision"] = "2026-12-02: B dan D dilatih ulang dengan subset GA asli Minggu 13 (8 sensor); A dan C tidak berubah."
    json.dump(cmp_, open("artifacts/w14_comparison_results.json", "w"), indent=2)
    pipe = json.load(open("artifacts/inference_pipeline.json"))
    for k in ["GA+NN", "GA+PSO+NN"]:
        pipe["models"][k] = {"file": cmp_["models"][k]["file"], "sensor_idx": ga_idx, "hparams": cmp_["models"][k]["hparams"]}
    json.dump(pipe, open("artifacts/inference_pipeline.json", "w"), indent=2)
    for k, v in cmp_["models"].items():
        t = v["summary"]["test"]
        print(f"{v['code']} {k:12s} n={v['n_sensors']:2d} acc={t['accuracy']['mean']:.4f}±{t['accuracy']['std']:.4f} "
              f"F1m={t['f1_macro']['mean']:.4f}±{t['f1_macro']['std']:.4f}", flush=True)
