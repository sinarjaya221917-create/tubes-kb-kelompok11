"""Minggu 13 - GA seleksi channel sensor (dijalankan ulang untuk W14 karena artefak W13 belum tersimpan)."""
import os
import json
import numpy as np
from src.pipeline_utils import load_and_split
from src.ga_selector import GeneticSensorSelector
from src.model_cnn import train_and_evaluate_cnn

os.makedirs("artifacts", exist_ok=True)

# 1. Load & split tetap (identik dengan Minggu 12 agar perbandingan adil)
(X_tr, y_tr), (X_va, y_va), (X_te, y_te), _, sensor_names = load_and_split("data/raw", seed=42)

# 2. GA multi-seed
seeds = [42, 77, 123]
seed_runs = []
for s in seeds:
    print(f"\n--- Menjalankan GA Seleksi Sensor (Seed = {s}) ---", flush=True)
    ga = GeneticSensorSelector(
        n_channels=17, pop_size=14, n_generations=15, crossover_rate=0.8, mutation_rate=0.1,
        elitism_count=2, alpha_penalty=0.05, eval_epochs=12, seed=s
    )
    res = ga.fit(X_tr, y_tr, X_va, y_va)
    res["selected_sensors"] = [sensor_names[i] for i in np.where(np.array(res["best_chromosome"]) == 1)[0]]
    seed_runs.append(res)
    print(f"Seed {s} selesai | Best Fitness: {res['best_fitness']} | Sensor: {res['n_selected']}/17 | {res['elapsed_sec']} s", flush=True)

best_fitness_list = [r["best_fitness"] for r in seed_runs]
best_run = max(seed_runs, key=lambda r: r["best_fitness"])
best_chrom = np.array(best_run["best_chromosome"])
selected_idx = np.where(best_chrom == 1)[0]
selected_sensors = [sensor_names[i] for i in selected_idx]
eliminated_sensors = [sensor_names[i] for i in range(17) if best_chrom[i] == 0]

# Frekuensi terpilihnya setiap sensor lintas seed (indikator stabilitas)
selection_frequency = {n: int(sum(r["best_chromosome"][i] for r in seed_runs)) for i, n in enumerate(sensor_names)}

# 3. Training GA + 1D-CNN (hyperparameter default) pada subset terbaik
ga_model, ga_history, ga_metrics = train_and_evaluate_cnn(
    X_tr[:, :, selected_idx], y_tr, X_va[:, :, selected_idx], y_va, X_te[:, :, selected_idx], y_te,
    epochs=40, batch_size=32, seed=42, verbose=0
)
ga_model.save("artifacts/ga_1dcnn_w13.keras")

w13_summary = {
    "ga_params": {
        "encoding": "Binary 17-bit (1 per sensor channel)", "pop_size": 14, "max_generations": 15,
        "selection": "Tournament (k=3)", "crossover": "Uniform (pc=0.8)", "mutation": "Bit-flip (pm=0.1)",
        "elitism": 2, "alpha_penalty": 0.05, "fitness": "F1_macro(val) - 0.05 * n_selected/17",
        "eval_epochs": 12, "stopping": "max 15 generasi atau 5 generasi stagnan", "seeds": seeds
    },
    "stochastic_stats": {
        "best_fitness": round(float(np.max(best_fitness_list)), 4),
        "mean_fitness": round(float(np.mean(best_fitness_list)), 4),
        "std_fitness": round(float(np.std(best_fitness_list)), 4)
    },
    "best_seed": best_run["seed"],
    "best_chromosome": best_chrom.tolist(),
    "selected_idx": selected_idx.tolist(),
    "selected_sensors": selected_sensors,
    "eliminated_sensors": eliminated_sensors,
    "selection_frequency": selection_frequency,
    "seed_runs": seed_runs,
    "ga_cnn_history": ga_history,
    "ga_cnn_metrics": ga_metrics
}
with open("artifacts/w13_ga_results.json", "w") as f:
    json.dump(w13_summary, f, indent=2)

print("\n=== RINGKASAN GA ===")
print(f"Sensor Terpilih ({len(selected_sensors)}/17): {selected_sensors}")
print("GA+1D-CNN Val:", {k: round(v, 4) for k, v in ga_metrics["val"].items() if k != "confusion_matrix"})
