"""Membuat gambar & tabel untuk laporan W14 dari artefak JSON."""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("reports/figures", exist_ok=True)
ga = json.load(open("artifacts/w13_ga_results.json"))
pso = json.load(open("artifacts/w14_pso_results.json"))
cmp_ = json.load(open("artifacts/w14_comparison_results.json"))
CLASSES = ["Healthy", "Minor Deg.", "Maint. Req.", "Critical"]
COL = {"Baseline NN": "#6b7280", "GA+NN": "#2563eb", "PSO+NN": "#d97706", "GA+PSO+NN": "#059669"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# 1. Kurva gbest PSO per seed
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, (label, exp) in zip(axes, pso["experiments"].items()):
    for r, c in zip(exp["runs"], ["#2563eb", "#d97706", "#059669"]):
        h = pd.DataFrame(r["history"])
        ax.plot(h["iteration"], h["gbest_fitness"], marker="o", ms=3, color=c, label=f"gbest seed {r['seed']}")
        ax.plot(h["iteration"], h["iter_mean_fitness"], ls=":", lw=1, alpha=.7, color=c)
    ax.set_title(f"PSO - {label} ({len(exp['sensor_idx'])} sensor)")
    ax.set_xlabel("Iterasi"); ax.grid(alpha=.3)
axes[0].set_ylabel("Macro-F1 validation"); axes[0].legend(fontsize=7)
fig.text(0.5, -0.02, "Garis putus-putus = rata-rata fitness swarm per iterasi", ha="center", fontsize=7)
fig.tight_layout(); fig.savefig("reports/figures/pso_gbest_curves.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# 2. GA convergence
fig, ax = plt.subplots(figsize=(5.5, 3.2))
for r in ga["seed_runs"]:
    h = pd.DataFrame(r["history"])
    ax.plot(h["generation"], h["best_fitness"], marker="o", ms=3, label=f"seed {r['seed']}")
ax.set_xlabel("Generasi"); ax.set_ylabel("Fitness"); ax.set_title("Konvergensi GA (best per generasi)")
ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("reports/figures/ga_convergence.png", dpi=160); plt.close(fig)

# 3. Training/validation curves checkpoint tiap model
fig, axes = plt.subplots(2, 4, figsize=(13, 5.2))
for j, (name, m) in enumerate(cmp_["models"].items()):
    h = m["checkpoint_history"]
    axes[0, j].plot(h["loss"], label="train"); axes[0, j].plot(h["val_loss"], label="val")
    axes[0, j].set_title(f"{m['code']} {name} (seed {m['checkpoint_seed']})"); axes[0, j].set_ylabel("loss")
    axes[1, j].plot(h["accuracy"], label="train"); axes[1, j].plot(h["val_accuracy"], label="val")
    axes[1, j].set_ylabel("accuracy"); axes[1, j].set_xlabel("epoch")
    for a in axes[:, j]: a.grid(alpha=.3)
axes[0, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig("reports/figures/training_curves_4models.png", dpi=160); plt.close(fig)

# 4. Confusion matrix test (checkpoint)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
for ax, (name, m) in zip(axes, cmp_["models"].items()):
    cm = np.array(m["checkpoint_metrics"]["test"]["confusion_matrix"])
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for k in range(4):
            ax.text(k, i, cm[i, k], ha="center", va="center", color="white" if cm[i, k] > cm.max() / 2 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CLASSES, rotation=35, ha="right", fontsize=7); ax.set_yticklabels(CLASSES, fontsize=7)
    ax.set_title(f"{m['code']} {name}", fontsize=9); ax.set_xlabel("Prediksi")
axes[0].set_ylabel("Aktual")
fig.tight_layout(); fig.savefig("reports/figures/confusion_matrices_test.png", dpi=160); plt.close(fig)

# 5. Bar perbandingan (mean ± std test)
names = list(cmp_["models"].keys())
metrics = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("f1_weighted", "Weighted-F1")]
fig, ax = plt.subplots(figsize=(8, 3.4))
x = np.arange(len(metrics)); wbar = 0.2
for i, n in enumerate(names):
    t = cmp_["models"][n]["summary"]["test"]
    ax.bar(x + (i - 1.5) * wbar, [t[k]["mean"] for k, _ in metrics], wbar,
           yerr=[t[k]["std"] for k, _ in metrics], capsize=3, label=n, color=COL[n])
ax.set_xticks(x); ax.set_xticklabels([l for _, l in metrics]); ax.set_ylim(0, 1.05)
ax.set_title("Test set - mean ± std (3 seed training)"); ax.legend(fontsize=7, ncol=4, loc="lower center")
ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig("reports/figures/comparison_4models.png", dpi=160); plt.close(fig)

# 6. Tabel CSV
rows = []
for n, m in cmp_["models"].items():
    v, t = m["summary"]["val"], m["summary"]["test"]
    hp = m["hparams"]
    rows.append({
        "Kode": m["code"], "Model": n, "Jumlah sensor": m["n_sensors"], "Sensor": " ".join(m["sensors"]),
        "filters": f"{hp['filters_1']}/{hp['filters_2']}", "kernel": hp["kernel_size"], "dense": hp["dense_units"],
        "dropout": hp["dropout_rate"], "lr": f"{hp['learning_rate']:.2e}", "batch": hp["batch_size"],
        "Param": m["n_params"],
        "Val F1-macro": f"{v['f1_macro']['mean']:.4f} ± {v['f1_macro']['std']:.4f}",
        "Test Acc": f"{t['accuracy']['mean']:.4f} ± {t['accuracy']['std']:.4f}",
        "Test Prec-macro": f"{t['precision_macro']['mean']:.4f} ± {t['precision_macro']['std']:.4f}",
        "Test Rec-macro": f"{t['recall_macro']['mean']:.4f} ± {t['recall_macro']['std']:.4f}",
        "Test F1-macro": f"{t['f1_macro']['mean']:.4f} ± {t['f1_macro']['std']:.4f}",
        "Test F1-weighted": f"{t['f1_weighted']['mean']:.4f} ± {t['f1_weighted']['std']:.4f}",
        "Train time (s)": f"{m['train_time_sec']['mean']:.1f}",
        "Optimasi (s)": f"{m['optimization_time_sec']:.0f}",
    })
pd.DataFrame(rows).to_csv("reports/w14_tabel_4_model.csv", index=False)
print(pd.DataFrame(rows).drop(columns=["Sensor"]).to_string())
