"""
Audit label W16: memeriksa kemungkinan anomali "Critical = Healthy".

Pertanyaan yang dijawab:
  1. Apakah ada siklus berlabel Healthy padahal salah satu komponen pada profile.txt
     berada pada kondisi rusak/kritis (kesalahan pelabelan)?
  2. Apakah ada siklus berlabel Critical yang secara sinyal sensor "terlihat sehat"
     (tumpang tindih fisik), sehingga mudah tertukar dengan Healthy?
  3. Bagaimana pengaruh stable flag (kolom ke-5 profile.txt) pada kelas Healthy?
  4. Apakah model final (D = GA+PSO+NN) pernah memprediksi Critical sebagai Healthy
     atau sebaliknya pada validation/test set?

Keluaran: artifacts/w16_label_audit.json dan reports/figures/w16_label_audit.png
Jalankan: python run_w16_label_audit.py   (butuh dataset UCI 447 di data/raw/)
"""
import json
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import load_hydraulic_dataset, CLASS_NAMES
from src.preprocessing import split_and_scale

COMP = ["Cooler", "Valve", "Pump leakage", "Accumulator"]
MAPS = [{100: 0, 20: 1, 3: 3}, {100: 0, 90: 1, 80: 2, 73: 3}, {0: 0, 1: 1, 2: 3}, {130: 0, 115: 1, 100: 2, 90: 3}]
OPTIMAL = [100, 100, 0, 130]

X, y, profile, sensor_names, _ = load_hydraulic_dataset("data/raw")
profile = profile.astype(int)
sev = np.stack([np.vectorize(MAPS[j].get)(profile[:, j]) for j in range(4)], 1)
stable = profile[:, 4]
n = len(y)
idx_all = np.arange(n)

# ---------- 1. konsistensi label vs profile ----------
healthy = np.where(y == 0)[0]
crit = np.where(y == 3)[0]
healthy_not_optimal = [int(i) for i in healthy if list(profile[i, :4]) != OPTIMAL]
optimal_not_healthy = [int(i) for i in idx_all if list(profile[i, :4]) == OPTIMAL and y[i] != 0]
crit_without_fail = [int(i) for i in crit if sev[i].max() != 3]

cause = pd.Series(["+".join(c for c, v in zip(COMP, sev[i]) if v == 3) for i in crit]).value_counts()
acc_only = np.array([i for i in crit if sev[i, 3] == 3 and sev[i, :3].max() == 0])

# ---------- 2. kedekatan sinyal (rata-rata per siklus, 17 sensor, z-score) ----------
F = X.mean(axis=1)
Z = (F - F.mean(0)) / F.std(0)
d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
np.fill_diagonal(d, np.inf)
nn5 = np.argsort(d, 1)[:, :5]
healthy_nn = []
for i in healthy:
    labs = [int(v) for v in y[nn5[i]]]
    healthy_nn.append({"cycle": int(i), "stable_flag": int(stable[i]), "nn5_labels": [CLASS_NAMES[v] for v in labs],
                       "n_critical_in_nn5": int(sum(v == 3 for v in labs)),
                       "nn1_profile": [int(v) for v in profile[nn5[i][0], :4]]})
crit_nn1_healthy = [int(i) for i in crit if y[nn5[i][0]] == 0]

h_mean, a_mean, sd = F[healthy].mean(0), F[acc_only].mean(0), F.std(0)
sensor_gap = {s: {"healthy_mean": round(float(h_mean[k]), 4), "critical_acc_only_mean": round(float(a_mean[k]), 4),
                  "diff_in_std": round(float((a_mean[k] - h_mean[k]) / sd[k]), 3)} for k, s in enumerate(sensor_names)}

# ---------- 3. prediksi model D pada val/test ----------
pipe = json.load(open("artifacts/inference_pipeline.json"))
m = pipe["models"]["GA+PSO+NN"]
import tensorflow as tf
model = tf.keras.models.load_model(m["file"])
sidx = np.array(m["sensor_idx"])
(Xtr, ytr), (Xva, yva), (Xte, yte), _ = split_and_scale(X, y, seed=42)
# indeks asli siklus untuk val/test (split deterministik yang sama)
from sklearn.model_selection import train_test_split
i_tr, i_tmp = train_test_split(idx_all, test_size=0.30, random_state=42, stratify=y)
i_va, i_te = train_test_split(i_tmp, test_size=0.50, random_state=42, stratify=y[i_tmp])
assert (y[i_te] == yte).all() and (y[i_va] == yva).all()

pred = {}
for part, Xs, ids in [("val", Xva, i_va), ("test", Xte, i_te)]:
    p = model.predict(Xs[:, :, sidx], verbose=0)
    yp = p.argmax(1)
    pred[part] = (ids, yp, p)

def subgroup(part, mask_fn):
    ids, yp, _ = pred[part]
    sel = np.array([mask_fn(i) for i in ids])
    if sel.sum() == 0:
        return {"n": 0}
    return {"n": int(sel.sum()), "accuracy": round(float((yp[sel] == y[ids][sel]).mean()), 4),
            "pred_as_healthy": int((yp[sel] == 0).sum())}

acc_only_set = set(acc_only.tolist())
model_check = {}
for part in ["val", "test"]:
    ids, yp, p = pred[part]
    yt = y[ids]
    model_check[part] = {
        "critical_pred_healthy": [int(i) for i, a, b in zip(ids, yt, yp) if a == 3 and b == 0],
        "healthy_pred_critical": [int(i) for i, a, b in zip(ids, yt, yp) if a == 0 and b == 3],
        "healthy_samples": [{"cycle": int(i), "stable_flag": int(stable[i]), "pred": CLASS_NAMES[int(b)],
                             "p_healthy": round(float(pp[0]), 3)} for i, a, b, pp in zip(ids, yt, yp, p) if a == 0],
        "critical_acc_only": subgroup(part, lambda i: i in acc_only_set),
        "critical_other": subgroup(part, lambda i: y[i] == 3 and i not in acc_only_set),
    }

# pemindaian seluruh 2.205 siklus dengan model D (scaler train yang sama dengan dashboard)
import joblib
from sklearn.metrics import accuracy_score, f1_score
scaler = joblib.load("artifacts/scaler_17ch.pkl")
Xs_all = scaler.transform(X.reshape(-1, X.shape[2])).reshape(X.shape)[:, :, sidx]
p_all = model.predict(Xs_all, verbose=0)
yp_all = p_all.argmax(1)
F_ce = F[:, sensor_names.index("CE")]
anomalies = []
for i in np.where(((y == 3) & (yp_all == 0)) | ((y == 0) & (yp_all == 3)))[0]:
    part = "train" if i in set(i_tr) else ("val" if i in set(i_va) else "test")
    anomalies.append({"cycle": int(i), "label": CLASS_NAMES[int(y[i])], "pred_D": CLASS_NAMES[int(yp_all[i])],
                      "p_D": [round(float(v), 3) for v in p_all[i]], "profile": [int(v) for v in profile[i]],
                      "split": part, "CE_mean": round(float(F_ce[i]), 2),
                      "TS1_mean": round(float(F[i, sensor_names.index("TS1")]), 2)})
c3_stable = (profile[:, 0] == 3) & (stable == 0)
ref = {"CE_mean_healthy": round(float(F_ce[healthy].mean()), 2), "CE_min_healthy": round(float(F_ce[healthy].min()), 2),
       "CE_mean_cooler3_stable": round(float(F_ce[c3_stable].mean()), 2),
       "TS1_mean_healthy": round(float(F[healthy, sensor_names.index("TS1")].mean()), 2),
       "TS1_mean_cooler3_stable": round(float(F[c3_stable, sensor_names.index("TS1")].mean()), 2)}

anom_ids = {a["cycle"] for a in anomalies}
yte_pred = pred["test"][1]
keep = np.array([i not in anom_ids for i in i_te])
def mets(yt, yp):
    return {"n": int(len(yt)), "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "f1_macro": round(float(f1_score(yt, yp, average="macro")), 4),
            "f1_weighted": round(float(f1_score(yt, yp, average="weighted")), 4)}
test_effect = {"with_anomaly": mets(yte, yte_pred), "without_anomaly": mets(yte[keep], yte_pred[keep])}
model_check["all_cycles_accuracy_D"] = round(float((yp_all == y).mean()), 4)

ct = pd.crosstab(pd.Series([CLASS_NAMES[v] for v in y], name="kelas"), pd.Series(stable, name="stable_flag"))
out = {
    "description": "Audit label W16: cek anomali Critical = Healthy (profil komponen, kedekatan sinyal, stable flag, prediksi model D)",
    "label_rule": "kelas = kondisi komponen terburuk; Healthy hanya jika Cooler 100%, Valve 100%, Pump 0, Accumulator 130 bar",
    "class_distribution": {CLASS_NAMES[k]: int((y == k).sum()) for k in range(4)},
    "healthy_cycles": [int(i) for i in healthy],
    "check_profile": {"healthy_but_component_not_optimal": healthy_not_optimal,
                      "all_optimal_but_not_healthy": optimal_not_healthy,
                      "critical_without_component_at_failure": crit_without_fail},
    "critical_cause_counts": {k: int(v) for k, v in cause.items()},
    "critical_accumulator_only_n": int(len(acc_only)),
    "stable_flag_by_class": {c: {str(k): int(v) for k, v in ct.loc[c].items()} for c in CLASS_NAMES},
    "healthy_nearest_neighbours": healthy_nn,
    "critical_whose_nn1_is_healthy": crit_nn1_healthy,
    "sensor_gap_healthy_vs_critical_acc_only": sensor_gap,
    "model_D_check": model_check,
    "anomalies_critical_vs_healthy": anomalies,
    "physical_reference": ref,
    "test_metrics_D_with_without_anomaly": test_effect,
    "conclusion": ("Tidak ada kesalahan pelabelan terhadap profile.txt. Satu-satunya anomali Critical = Healthy adalah "
                   "siklus #0 (siklus pertama eksperimen, cooler baru diset 3%, stable flag = 1): label Critical benar menurut "
                   "profile.txt, tetapi sinyal sensor masih seperti kondisi sehat karena sistem belum mencapai kondisi tunak."),
}
os.makedirs("artifacts", exist_ok=True)
json.dump(out, open("artifacts/w16_label_audit.json", "w"), indent=2)

# ---------- gambar ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
cc = cause.sort_values()
ax[0].barh(cc.index, cc.values, color="#c0392b")
ax[0].set_title("Komponen penyebab label Critical")
ax[0].set_xlabel("Jumlah siklus")
for k, v in enumerate(cc.values):
    ax[0].text(v + 5, k, str(v), va="center", fontsize=8)

gap = pd.Series({s: v["diff_in_std"] for s, v in sensor_gap.items()})
cols = ["#2563eb" if s in [sensor_names[k] for k in sidx] else "#9ca3af" for s in gap.index]
ax[1].bar(gap.index, gap.values, color=cols)
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_title("Critical (hanya akumulator 90 bar) − Healthy\nselisih rata-rata per sensor (biru = sensor model D)")
ax[1].tick_params(axis="x", rotation=60)
ax[1].set_ylabel("Selisih / std")

ce = F[:, sensor_names.index("CE")]
k = np.arange(0, 40)
ax[2].plot(k, ce[k], "o-", ms=3, color="#c0392b", label="CE siklus 0–39 (label Critical, cooler 3%)")
ax[2].axhline(ref["CE_mean_healthy"], color="#16a34a", ls="--", label=f"Rata-rata Healthy ({ref['CE_mean_healthy']:.1f}%)")
ax[2].axhline(ref["CE_mean_cooler3_stable"], color="#6b7280", ls=":", label=f"Cooler 3% tunak ({ref['CE_mean_cooler3_stable']:.1f}%)")
ax[2].scatter([0], [ce[0]], s=120, facecolors="none", edgecolors="k", zorder=5)
ax[2].annotate("Siklus #0: Critical\ntapi diprediksi Healthy", (0, ce[0]), (8, 42), fontsize=8,
               arrowprops=dict(arrowstyle="->"))
ax[2].set_xlabel("Nomor siklus (stable flag = 1 pada seluruh rentang ini)")
ax[2].set_ylabel("CE rata-rata siklus (%)")
ax[2].set_title("Anomali transien: CE di awal eksperimen")
ax[2].legend(fontsize=7, loc="center right")
plt.tight_layout()
os.makedirs("reports/figures", exist_ok=True)
plt.savefig("reports/figures/w16_label_audit.png", dpi=150)

print(json.dumps({k: out[k] for k in ["class_distribution", "check_profile", "critical_accumulator_only_n",
                                     "stable_flag_by_class", "critical_whose_nn1_is_healthy"]}, indent=1))
print(json.dumps(model_check, indent=1))
print(json.dumps({k: out[k] for k in ["anomalies_critical_vs_healthy", "physical_reference", "test_metrics_D_with_without_anomaly"]}, indent=1))
