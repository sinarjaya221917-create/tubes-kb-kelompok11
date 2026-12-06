"""Minggu 15: evaluasi Fuzzy Inference System + pipeline end-to-end (preprocessing -> 1D-CNN -> FIS).

- Rule base dikunci sebelum melihat test set; validasi keputusan dilakukan pada validation lalu dilaporkan sekali pada test.
- Ablation: A/B/C/D (argmax NN) vs D + Fuzzy (beberapa varian input) -> artifacts/w15_fuzzy_results.json
- Gambar: reports/figures/w15_*.png

Butuh dataset di data/raw (lihat README). Dashboard hanya membaca JSON hasilnya.
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from src.data_loader import load_hydraulic_dataset  # noqa: E402
from src.fuzzy_system import (CLASS_NAMES, OUTPUT, RULES, VARIABLES, HydraulicFuzzySystem,  # noqa: E402
                              check_rule_base)
from src.inference import HydraulicPredictor  # noqa: E402

SE_IDX = 16
t0 = time.time()
X, y, _, sensor_names, _ = load_hydraulic_dataset("data/raw")
idx = np.arange(len(y))
i_tr, i_tmp = train_test_split(idx, test_size=0.30, random_state=42, stratify=y)
i_va, i_te = train_test_split(i_tmp, test_size=0.50, random_state=42, stratify=y[i_tmp])  # identik split_and_scale
se_mean = X[:, :, SE_IDX].mean(axis=1)

cfg = json.load(open("artifacts/inference_pipeline.json"))
codes = {"Baseline NN": "A", "GA+NN": "B", "PSO+NN": "C", "GA+PSO+NN": "D"}
proba = {}
for name in cfg["models"]:
    p = HydraulicPredictor(model_name=name)
    proba[name] = {"val": p.predict_proba(X[i_va]), "test": p.predict_proba(X[i_te])}

parts = {"val": i_va, "test": i_te}


def metrics(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall_critical": round(float(recall_score(y_true, y_pred, labels=[3], average="macro", zero_division=0)), 4),
        "under_alarm_rate": round(float(np.mean(y_pred < y_true)), 4),   # keputusan lebih ringan dari kondisi aktual
        "over_alarm_rate": round(float(np.mean(y_pred > y_true)), 4),    # keputusan lebih berat (konservatif)
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(4)).tolist(),
    }


fis_variants = {
    "E1": ("GA+PSO+NN + Fuzzy (severity saja)", dict(use_confidence=False, use_efficiency=False)),
    "E2": ("GA+PSO+NN + Fuzzy (severity + confidence)", dict(use_confidence=True, use_efficiency=False)),
    "E3": ("GA+PSO+NN + Fuzzy (severity + efficiency SE)", dict(use_confidence=False, use_efficiency=True)),
    "E": ("GA+PSO+NN + Fuzzy (lengkap, sistem final)", dict(use_confidence=True, use_efficiency=True)),
}

ablation = []
for name, code in codes.items():
    row = {"code": code, "system": f"{name} (argmax NN)", "n_sensors": len(cfg["models"][name]["sensor_idx"]),
           "decision_layer": "argmax"}
    for part, ii in parts.items():
        row[part] = metrics(y[ii], proba[name][part].argmax(1))
    ablation.append(row)

final_scores = {}
for code, (label, kw) in fis_variants.items():
    fis = HydraulicFuzzySystem(**kw)
    row = {"code": code, "system": label, "n_sensors": 8, "decision_layer": "Mamdani FIS", "fis_inputs": kw}
    for part, ii in parts.items():
        t1 = time.time()
        pred, score = fis.decide_batch(proba["GA+PSO+NN"][part], se_mean[ii])
        row[part] = metrics(y[ii], pred)
        row[part]["fis_ms_per_sample"] = round(1000 * (time.time() - t1) / len(ii), 3)
        if code == "E":
            final_scores[part] = (pred, score)
    ablation.append(row)

# Fuzzy juga dipasang di atas Baseline untuk melihat efek pada model yang lebih lemah
fis = HydraulicFuzzySystem()
row = {"code": "A+F", "system": "Baseline NN + Fuzzy (lengkap)", "n_sensors": 17, "decision_layer": "Mamdani FIS"}
for part, ii in parts.items():
    row[part] = metrics(y[ii], fis.decide_batch(proba["Baseline NN"][part], se_mean[ii])[0])
ablation.append(row)

# Stress test: noise Gaussian pada sinyal sensor (simulasi sensor degradasi/noise), test set
pD = HydraulicPredictor(model_name="GA+PSO+NN")
ch_std = X[i_tr].reshape(-1, X.shape[2]).std(axis=0)  # std per channel dari TRAIN
rng = np.random.default_rng(42)
stress = []
fis_full = HydraulicFuzzySystem()
for lvl in (0.0, 0.05, 0.1, 0.25, 0.5):
    Xn = X[i_te] + rng.normal(0, 1, X[i_te].shape) * ch_std * lvl
    pn = pD.predict_proba(Xn)
    se_n = Xn[:, :, SE_IDX].mean(axis=1)
    dD = metrics(y[i_te], pn.argmax(1))
    dE = metrics(y[i_te], fis_full.decide_batch(pn, se_n)[0])
    stress.append({"noise_std_factor": lvl,
                   "D_argmax": {k: dD[k] for k in ("accuracy", "f1_macro", "recall_critical", "under_alarm_rate", "over_alarm_rate")},
                   "E_fuzzy": {k: dE[k] for k in ("accuracy", "f1_macro", "recall_critical", "under_alarm_rate", "over_alarm_rate")},
                   "mean_confidence": round(float(pn.max(1).mean()), 4)})

# Skenario ekstrem / uji interpretasi (input FIS langsung)
fis = HydraulicFuzzySystem()
scenarios = [
    ("NN yakin Healthy, efisiensi tinggi", 0.00, 0.99, 59.5),
    ("NN yakin Critical, efisiensi tinggi", 1.00, 0.99, 59.5),
    ("NN yakin Critical, efisiensi sangat rendah", 1.00, 0.99, 25.0),
    ("NN ragu antara Healthy & Minor", 0.17, 0.50, 59.0),
    ("NN ragu, efisiensi rendah", 0.17, 0.50, 35.0),
    ("NN Minor yakin, efisiensi sedang", 0.33, 0.95, 51.0),
    ("NN Maintenance yakin", 0.67, 0.95, 58.0),
    ("NN Maintenance, ragu, efisiensi rendah", 0.60, 0.50, 40.0),
    ("Batas bawah semua input", 0.00, 0.25, 20.0),
    ("Batas atas semua input", 1.00, 1.00, 70.0),
]
scen = []
for desc, s, c, e in scenarios:
    r = fis.infer(s, c, e)
    scen.append({"scenario": desc, "severity": s, "confidence": c, "efficiency_SE": e,
                 "score": round(r["score"], 2), "decision": r["decision"],
                 "top_rule": r["fired_rules"][0]["rule"] if r["fired_rules"] else None})

# Sensitivitas/monotonisitas numerik: skor tidak boleh turun saat severity naik
grid_s = np.linspace(0, 1, 41)
max_drop = 0.0
for c in (0.4, 0.5, 0.7, 0.95):
    for e in (30, 40, 50, 59):
        sc = [fis.infer(s, c, e)["score"] for s in grid_s]
        max_drop = max(max_drop, float(-np.min(np.diff(sc))))
# Centroid Mamdani bisa turun sedikit di sekitar himpunan yang tersaturasi; toleransi 1 poin (1% skala)
mono_numeric = {"max_score_drop_when_severity_increases": round(max_drop, 3), "tolerance": 1.0,
                "pass": bool(max_drop <= 1.0)}

# Contoh inferensi lengkap (test set) — 1 per kelas
examples = []
pred_te, score_te = final_scores["test"]
for k in range(4):
    j = int(np.where(y[i_te] == k)[0][0])
    p = proba["GA+PSO+NN"]["test"][j]
    r = fis.decide(p, se_mean[i_te][j])
    examples.append({"cycle_id": int(i_te[j]), "true": CLASS_NAMES[k], "nn_proba": [round(float(v), 4) for v in p],
                     "nn_argmax": CLASS_NAMES[int(p.argmax())],
                     "inputs": {k2: round(v, 4) for k2, v in r["inputs"].items()},
                     "membership": {v: {t: round(m, 3) for t, m in d.items()} for v, d in r["membership"].items()},
                     "fired_rules": r["fired_rules"][:5], "score": round(r["score"], 2),
                     "decision": r["decision"], "action": r["action"]})

# Kasus berbeda antara argmax NN dan keputusan fuzzy (test)
nn_te = proba["GA+PSO+NN"]["test"].argmax(1)
diff = [{"cycle_id": int(i_te[j]), "true": CLASS_NAMES[y[i_te][j]], "nn": CLASS_NAMES[nn_te[j]],
         "fuzzy": CLASS_NAMES[pred_te[j]], "score": round(float(score_te[j]), 2),
         "confidence": round(float(proba["GA+PSO+NN"]["test"][j].max()), 3), "SE": round(float(se_mean[i_te][j]), 2)}
        for j in np.where(nn_te != pred_te)[0]]

pred_va, score_va = final_scores["val"]
nn_va = proba["GA+PSO+NN"]["val"].argmax(1)
diff_val = [{"cycle_id": int(i_va[j]), "true": CLASS_NAMES[y[i_va][j]], "nn": CLASS_NAMES[nn_va[j]],
             "fuzzy": CLASS_NAMES[pred_va[j]], "score": round(float(score_va[j]), 2),
             "nn_proba": [round(float(v), 3) for v in proba["GA+PSO+NN"]["val"][j]], "SE": round(float(se_mean[i_va][j]), 2)}
            for j in np.where(nn_va != pred_va)[0]]

out = {
    "description": "Mamdani FIS (min-max, centroid) di atas probabilitas 1D-CNN GA+PSO+NN + sensor SE",
    "variables": {k: {"label": v["label"], "universe": v["universe"],
                      "terms": {t: {"type": s[0], "params": s[1]} for t, s in v["terms"].items()}}
                  for k, v in VARIABLES.items()},
    "output": {"label": OUTPUT["label"], "universe": OUTPUT["universe"],
               "terms": {t: {"type": s[0], "params": s[1]} for t, s in OUTPUT["terms"].items()}},
    "rules": RULES,
    "rule_check": {**check_rule_base(), "numeric_monotonicity": mono_numeric},
    "split": {"train": len(i_tr), "val": len(i_va), "test": len(i_te), "seed": 42},
    "ablation": ablation,
    "extreme_scenarios": scen,
    "noise_stress_test": stress,
    "examples_test": examples,
    "nn_vs_fuzzy_disagreements_test": diff,
    "nn_vs_fuzzy_disagreements_val": diff_val,
    "test_score_by_true_class": {CLASS_NAMES[k]: {"mean": round(float(score_te[y[i_te] == k].mean()), 2),
                                                  "min": round(float(score_te[y[i_te] == k].min()), 2),
                                                  "max": round(float(score_te[y[i_te] == k].max()), 2)}
                                 for k in range(4)},
    "runtime_sec": round(time.time() - t0, 1),
}
json.dump(out, open("artifacts/w15_fuzzy_results.json", "w"), indent=2)

# ---------------- Gambar laporan ----------------
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from src.fuzzy_system import _mf  # noqa: E402

os.makedirs("reports/figures", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(10, 6))
for ax, (var, spec) in zip(axes.flat, list(VARIABLES.items()) + [("output", OUTPUT)]):
    lo, hi = spec["universe"]
    g = np.linspace(lo, hi, 500)
    for t, s in spec["terms"].items():
        ax.plot(g, _mf(g, s), lw=2, label=t)
    ax.set_title(spec["label"]); ax.set_ylim(-0.03, 1.05); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("reports/figures/w15_membership_functions.png", dpi=160); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
S = np.linspace(0, 1, 41); C = np.linspace(0.25, 1, 31)
for ax, e in zip(axes, (30.0, 51.0, 59.5)):
    Z = np.array([[fis.infer(s, c, e)["score"] for s in S] for c in C])
    im = ax.contourf(S, C, Z, levels=np.linspace(0, 100, 21), cmap="RdYlGn_r")
    ax.set_title(f"Permukaan kontrol, SE = {e}%"); ax.set_xlabel("Severity NN")
axes[0].set_ylabel("Confidence NN")
fig.colorbar(im, ax=axes, label="Skor kondisi"); fig.savefig("reports/figures/w15_control_surface.png", dpi=160,
                                                            bbox_inches="tight"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
short = ["Healthy", "Minor", "Maint.", "Critical"]
for ax, (title, cm) in zip(axes, [("D: GA+PSO+NN argmax (test)", ablation[3]["test"]["confusion_matrix"]),
                                  ("E: GA+PSO+NN + Fuzzy (test)", ablation[-2]["test"]["confusion_matrix"])]):
    cm = np.array(cm)
    ax.imshow(cm, cmap="Blues")
    for a in range(4):
        for b in range(4):
            ax.text(b, a, cm[a, b], ha="center", va="center", color="white" if cm[a, b] > cm.max() / 2 else "black")
    ax.set_xticks(range(4), short); ax.set_yticks(range(4), short); ax.set_title(title)
    ax.set_xlabel("Keputusan"); ax.set_ylabel("Aktual")
fig.tight_layout(); fig.savefig("reports/figures/w15_confusion_D_vs_E.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 3.4))
for k, c in zip(range(4), ["#059669", "#2563eb", "#d97706", "#dc2626"]):
    ax.hist(score_te[y[i_te] == k], bins=np.linspace(0, 100, 41), alpha=.7, color=c, label=CLASS_NAMES[k])
ax.set_xlabel("Skor kondisi fuzzy (test)"); ax.set_ylabel("Jumlah siklus"); ax.set_yscale("log"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("reports/figures/w15_score_distribution.png", dpi=160); plt.close(fig)

print(json.dumps(out["rule_check"], indent=1))
for r in ablation:
    print(f"{r['code']:4s} {r['system']:48s} test acc={r['test']['accuracy']:.4f} F1m={r['test']['f1_macro']:.4f} "
          f"recC={r['test']['recall_critical']:.4f} under={r['test']['under_alarm_rate']:.4f} "
          f"over={r['test']['over_alarm_rate']:.4f} | val F1m={r['val']['f1_macro']:.4f}")
for r in stress: print(r)
print("disagreements test:", diff, "val:", diff_val, "runtime", out["runtime_sec"])
