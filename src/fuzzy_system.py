"""
Fuzzy Inference System (Mamdani) — lapisan keputusan pemeliharaan (Minggu 15).

Input (3 variabel linguistik):
  1. severity   [0, 1]   : indeks keparahan dari probabilitas 1D-CNN,
                           S = sum_k p_k * k / 3  (k = 0 Healthy ... 3 Critical)
  2. confidence [0.25, 1]: keyakinan NN = max_k p_k
  3. efficiency [20, 70] : rata-rata Efficiency Factor SE (%) selama siklus (sensor fisik, nilai mentah)

Output:
  condition     [0, 100] : skor kondisi -> Healthy / Minor Degradation / Maintenance Required / Critical

Operator: AND = min, implikasi = min (clipping), agregasi = max, defuzzifikasi = centroid.
Implementasi murni NumPy (tanpa scikit-fuzzy) agar mudah diaudit dan ringan di Streamlit Cloud.
"""
from itertools import product

import numpy as np

CLASS_NAMES = ["Healthy", "Minor Degradation", "Maintenance Required", "Critical"]

ACTIONS = {
    "Healthy": "Operasi normal. Lanjutkan monitoring rutin.",
    "Minor Degradation": "Jadwalkan inspeksi pada perawatan terencana berikutnya; pantau tren sensor.",
    "Maintenance Required": "Rencanakan perbaikan/penggantian komponen dalam waktu dekat (≤ 1 minggu).",
    "Critical": "Hentikan/turunkan beban sistem dan lakukan perbaikan segera.",
}


def trimf(x, a, b, c):
    x = np.asarray(x, float)
    left = np.where(b > a, (x - a) / max(b - a, 1e-12), 1.0)
    right = np.where(c > b, (c - x) / max(c - b, 1e-12), 1.0)
    return np.clip(np.minimum(left, right), 0, 1)


def trapmf(x, a, b, c, d):
    x = np.asarray(x, float)
    left = np.ones_like(x) if b <= a else (x - a) / (b - a)
    right = np.ones_like(x) if d <= c else (d - x) / (d - c)
    return np.clip(np.minimum(np.minimum(left, 1.0), right), 0, 1)


def _mf(x, spec):
    kind, params = spec
    return trimf(x, *params) if kind == "tri" else trapmf(x, *params)


# ---------------------------------------------------------------------------
# Variabel linguistik & membership functions
# ---------------------------------------------------------------------------
VARIABLES = {
    "severity": {
        "label": "Severity index NN (0-1)",
        "universe": (0.0, 1.0),
        "terms": {
            "Low": ("trap", (0.0, 0.0, 0.05, 0.33)),
            "Medium": ("tri", (0.05, 0.33, 0.67)),
            "High": ("tri", (0.33, 0.67, 0.95)),
            "VeryHigh": ("trap", (0.67, 0.95, 1.0, 1.0)),
        },
    },
    "confidence": {
        "label": "Confidence NN = max probabilitas",
        "universe": (0.25, 1.0),
        "terms": {
            "Low": ("trap", (0.25, 0.25, 0.40, 0.60)),
            "Medium": ("tri", (0.40, 0.60, 0.85)),
            "High": ("trap", (0.60, 0.85, 1.0, 1.0)),
        },
    },
    "efficiency": {
        "label": "Efficiency factor SE (%)",
        "universe": (20.0, 70.0),
        "terms": {
            "Low": ("trap", (20.0, 20.0, 35.0, 48.0)),
            "Medium": ("tri", (35.0, 48.0, 57.0)),
            "High": ("trap", (48.0, 57.0, 70.0, 70.0)),
        },
    },
}

OUTPUT = {
    "label": "Skor kondisi (0-100)",
    "universe": (0.0, 100.0),
    "terms": {
        "Healthy": ("trap", (0.0, 0.0, 10.0, 25.0)),
        "Minor Degradation": ("tri", (15.0, 37.0, 55.0)),
        "Maintenance Required": ("tri", (45.0, 65.0, 85.0)),
        "Critical": ("trap", (75.0, 90.0, 100.0, 100.0)),
    },
}

SEV_TERMS = list(VARIABLES["severity"]["terms"])
CONF_TERMS = list(VARIABLES["confidence"]["terms"])
EFF_TERMS = list(VARIABLES["efficiency"]["terms"])


def _rule_consequent(sev, conf, eff):
    """Aturan pakar yang menghasilkan rule base lengkap 4 x 3 x 3 = 36 aturan.

    1. Dasar: severity Low/Medium/High/VeryHigh -> Healthy/Minor/Maintenance/Critical.
    2. Kehati-hatian: confidence Low -> minimal Minor Degradation (perlu inspeksi manual).
    3. Bukti fisik: efficiency Low (SE rendah = efisiensi sistem turun) dan NN tidak yakin penuh
       -> naik satu tingkat; efficiency Medium + confidence Low -> naik satu tingkat.
    """
    level = SEV_TERMS.index(sev)
    if conf == "Low":
        level = max(level, 1)
    if eff == "Low" and conf != "High":
        level += 1
    elif eff == "Medium" and conf == "Low":
        level += 1
    return CLASS_NAMES[min(level, 3)]


RULES = [
    {"severity": s, "confidence": c, "efficiency": e, "then": _rule_consequent(s, c, e)}
    for s, c, e in product(SEV_TERMS, CONF_TERMS, EFF_TERMS)
]


class HydraulicFuzzySystem:
    def __init__(self, use_confidence: bool = True, use_efficiency: bool = True, resolution: int = 501):
        self.use_confidence = use_confidence
        self.use_efficiency = use_efficiency
        lo, hi = OUTPUT["universe"]
        self.z = np.linspace(lo, hi, resolution)
        self.out_mf = {t: _mf(self.z, spec) for t, spec in OUTPUT["terms"].items()}

    # -- fuzzifikasi --------------------------------------------------------
    @staticmethod
    def fuzzify(var, value):
        return {t: float(_mf(value, spec)) for t, spec in VARIABLES[var]["terms"].items()}

    @staticmethod
    def inputs_from_nn(proba, se_mean):
        proba = np.asarray(proba, float)
        severity = float(np.dot(proba, np.arange(len(proba))) / (len(proba) - 1))
        confidence = float(proba.max())
        lo, hi = VARIABLES["efficiency"]["universe"]
        return {"severity": severity, "confidence": confidence, "efficiency": float(np.clip(se_mean, lo, hi))}

    # -- inferensi ----------------------------------------------------------
    def infer(self, severity, confidence, efficiency):
        mu_s = self.fuzzify("severity", severity)
        mu_c = self.fuzzify("confidence", confidence) if self.use_confidence else {t: 1.0 for t in CONF_TERMS}
        mu_e = self.fuzzify("efficiency", efficiency) if self.use_efficiency else {t: 1.0 for t in EFF_TERMS}

        fired = []
        agg = np.zeros_like(self.z)
        for i, r in enumerate(RULES):
            # Ablation: bila input dimatikan, hanya aturan "netral" yang dipakai
            if not self.use_confidence and r["confidence"] != "High":
                continue
            if not self.use_efficiency and r["efficiency"] != "High":
                continue
            w = min(mu_s[r["severity"]], mu_c[r["confidence"]], mu_e[r["efficiency"]])
            if w > 0:
                fired.append({"rule": i + 1, **{k: r[k] for k in ("severity", "confidence", "efficiency", "then")},
                              "strength": round(w, 4)})
                agg = np.maximum(agg, np.minimum(w, self.out_mf[r["then"]]))

        if agg.sum() == 0:  # tidak ada rule aktif (tidak terjadi bila rule base lengkap)
            score = 50.0
        else:
            score = float((self.z * agg).sum() / agg.sum())
        out_mu = {t: float(_mf(score, spec)) for t, spec in OUTPUT["terms"].items()}
        decision = max(out_mu, key=out_mu.get)
        fired.sort(key=lambda d: -d["strength"])
        return {
            "inputs": {"severity": severity, "confidence": confidence, "efficiency": efficiency},
            "membership": {"severity": mu_s, "confidence": mu_c, "efficiency": mu_e},
            "fired_rules": fired,
            "aggregated": agg,
            "score": score,
            "output_membership": out_mu,
            "decision": decision,
            "action": ACTIONS[decision],
        }

    def decide(self, proba, se_mean):
        return self.infer(**self.inputs_from_nn(proba, se_mean))

    def decide_batch(self, probas, se_means):
        res = [self.decide(p, s) for p, s in zip(probas, se_means)]
        return np.array([CLASS_NAMES.index(r["decision"]) for r in res]), np.array([r["score"] for r in res])


# ---------------------------------------------------------------------------
# Uji konsistensi rule base
# ---------------------------------------------------------------------------
def check_rule_base():
    """Mengembalikan dict hasil uji: kelengkapan, tanpa konflik, monotonisitas, cakupan universe."""
    combos = {(r["severity"], r["confidence"], r["efficiency"]) for r in RULES}
    complete = len(combos) == len(SEV_TERMS) * len(CONF_TERMS) * len(EFF_TERMS)
    conflicts = len(RULES) - len(combos)
    lvl = {(r["severity"], r["confidence"], r["efficiency"]): CLASS_NAMES.index(r["then"]) for r in RULES}
    mono_sev = all(lvl[(SEV_TERMS[i], c, e)] <= lvl[(SEV_TERMS[i + 1], c, e)]
                   for i in range(len(SEV_TERMS) - 1) for c in CONF_TERMS for e in EFF_TERMS)
    # efisiensi naik (Low -> High) tidak boleh menaikkan tingkat keparahan
    mono_eff = all(lvl[(s, c, EFF_TERMS[i])] >= lvl[(s, c, EFF_TERMS[i + 1])]
                   for i in range(len(EFF_TERMS) - 1) for s in SEV_TERMS for c in CONF_TERMS)
    coverage = {}
    for var, spec in VARIABLES.items():
        lo, hi = spec["universe"]
        grid = np.linspace(lo, hi, 1001)
        total = np.max([_mf(grid, s) for s in spec["terms"].values()], axis=0)
        coverage[var] = float(total.min())
    return {"n_rules": len(RULES), "complete": complete, "conflicting_rules": conflicts,
            "monotone_in_severity": mono_sev, "monotone_in_efficiency": mono_eff,
            "min_coverage_per_variable": coverage}
