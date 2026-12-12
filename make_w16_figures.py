"""
Gambar revisi laporan akhir (W16):
  - reports/figures/w16_class_distribution.png : distribusi 4 status kesehatan + pembagian train/val/test
  - reports/figures/w16_ablation_chart.png     : grafik dari tabel ablation (Tabel 4.8)
Sumber data: artifacts/w12_eda_summary.json, artifacts/w15_fuzzy_results.json (tidak perlu dataset mentah).
"""
import json
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
STATUS = {"Healthy": "#0aac23", "Minor Degradation": "#fbb315", "Maintenance Required": "#f18a59", "Critical": "#dc3c3d"}
BLUE, BLUE_LIGHT, ORANGE = "#1b64be", "#84b9f3", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("reports/figures", exist_ok=True)

# ---------- 1. distribusi kelas ----------
eda = json.load(open("artifacts/w12_eda_summary.json"))
dist = eda["class_distribution"]
split = {"Healthy": (14, 3, 4), "Minor Degradation": (131, 28, 28), "Maintenance Required": (157, 34, 33),
         "Critical": (1241, 266, 266)}
names = list(dist)
total = sum(dist.values())
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
bars = ax[0].bar(names, [dist[n] for n in names], color=[STATUS[n] for n in names], width=0.6, edgecolor="white", linewidth=2)
for b, n in zip(bars, names):
    ax[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 25, f"{dist[n]:,}".replace(",", ".") +
               f"\n({100 * dist[n] / total:.2f}%)".replace(".", ","), ha="center", fontsize=8, color=TEXT)
ax[0].set_ylim(0, 2100)
ax[0].set_ylabel("Jumlah siklus")
ax[0].set_title("Distribusi kelas target (4 status kesehatan), n = 2.205", color=TEXT, loc="left")
ax[0].grid(axis="y", color=GRID, lw=0.6)
ax[0].set_axisbelow(True)
ax[0].tick_params(axis="x", labelsize=8)

parts = ["Train (70%)", "Validation (15%)", "Test (15%)"]
left = [0, 0, 0]
for n in names:
    vals = split[n]
    share = [100 * v / s for v, s in zip(vals, (1543, 331, 331))]
    ax[1].barh(parts, share, left=left, color=STATUS[n], edgecolor="white", linewidth=2, label=n)
    for k, (v, sh) in enumerate(zip(vals, share)):
        if sh > 6:
            ax[1].text(left[k] + sh / 2, k, str(v), ha="center", va="center", fontsize=8, color="white")
    left = [a + b for a, b in zip(left, share)]
ax[1].invert_yaxis()
ax[1].set_xlim(0, 100)
ax[1].set_xlabel("Proporsi kelas dalam partisi (%); angka = jumlah siklus (Healthy: 14 / 3 / 4)")
ax[1].set_title("Split stratified 70/15/15 (seed 42): proporsi kelas sama", color=TEXT, loc="left")
ax[1].legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
plt.tight_layout()
plt.savefig("reports/figures/w16_class_distribution.png", dpi=150)
plt.close()

# ---------- 2. grafik ablation ----------
fz = json.load(open("artifacts/w15_fuzzy_results.json"))
short = {"A": "A  Baseline NN", "B": "B  GA+NN", "C": "C  PSO+NN", "D": "D  GA+PSO+NN", "E1": "E1 D+Fuzzy (S)",
         "E2": "E2 D+Fuzzy (S+C)", "E3": "E3 D+Fuzzy (S+SE)", "E": "E  D+Fuzzy final", "A+F": "A+F Baseline+Fuzzy"}
rows = fz["ablation"]
labels = [short.get(r["code"], r["code"]) for r in rows]
y = list(range(len(rows)))[::-1]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
panels = [("f1_macro", "Test F1-macro", (0.6, 1.0)), ("accuracy", "Test accuracy", (0.9, 1.0))]
for a, (key, title, lim) in zip(ax[:2], panels):
    vals = [r["test"][key] for r in rows]
    cols = [BLUE if r["code"] in ("D", "E") else BLUE_LIGHT for r in rows]
    a.barh(y, vals, color=cols, height=0.6, edgecolor="white", linewidth=2)
    for yy, v in zip(y, vals):
        a.text(v + (lim[1] - lim[0]) * 0.01, yy, f"{v:.4f}".replace(".", ","), va="center", fontsize=7.5, color=TEXT)
    a.set_xlim(lim[0], lim[1] + (lim[1] - lim[0]) * 0.12)
    a.set_title(title, color=TEXT, loc="left")
    a.grid(axis="x", color=GRID, lw=0.6)
    a.set_axisbelow(True)
ax[0].set_yticks(y)
ax[0].set_yticklabels(labels)
h = 0.3
ua = [r["test"]["under_alarm_rate"] * 100 for r in rows]
oa = [r["test"]["over_alarm_rate"] * 100 for r in rows]
ax[2].barh([v + h / 2 for v in y], ua, height=h, color=ORANGE, label="Under-alarm (keputusan lebih ringan, berbahaya)")
ax[2].barh([v - h / 2 for v in y], oa, height=h, color=BLUE, label="Over-alarm (keputusan lebih berat, konservatif)")
for yy, u, o in zip(y, ua, oa):
    ax[2].text(u + 0.05, yy + h / 2, f"{u:.2f}%".replace(".", ","), va="center", fontsize=7, color=TEXT)
    ax[2].text(o + 0.05, yy - h / 2, f"{o:.2f}%".replace(".", ","), va="center", fontsize=7, color=TEXT)
ax[2].set_xlim(0, 3.4)
ax[2].set_title("Laju salah alarm pada test set (%)", color=TEXT, loc="left")
ax[2].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.08), frameon=False)
ax[2].grid(axis="x", color=GRID, lw=0.6)
ax[2].set_axisbelow(True)
fig.suptitle("Ablation study (checkpoint terbaik, test set n = 331): kontribusi GA, PSO, dan lapisan Fuzzy",
             x=0.01, ha="left", color=TEXT, fontsize=11)
plt.tight_layout()
plt.savefig("reports/figures/w16_ablation_chart.png", dpi=150)
plt.close()
print("ok")
