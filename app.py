import os
import io
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Pastikan path relatif (artifacts/, src/) benar di mana pun app dijalankan, termasuk Streamlit Community Cloud
os.chdir(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="Kelompok 11 — Hydraulic Predictive Maintenance", layout="wide")

st.title("Intelligent Hydraulic Predictive Maintenance System")
st.caption("Kelompok 11 — Kecerdasan Buatan (TE2514031) | Institut Teknologi Kalimantan")

CLASS_NAMES = ["Healthy", "Minor Degradation", "Maintenance Required", "Critical"]


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_resource(show_spinner="Memuat model...")
def get_predictor(model_name):
    from src.inference import HydraulicPredictor
    return HydraulicPredictor(model_name=model_name)


eda = load_json("artifacts/w12_eda_summary.json")
ga_res = load_json("artifacts/w13_ga_results.json")
pso_res = load_json("artifacts/w14_pso_results.json")
cmp_res = load_json("artifacts/w14_comparison_results.json")
pipe = load_json("artifacts/inference_pipeline.json")
fz_res = load_json("artifacts/w15_fuzzy_results.json")
audit = load_json("artifacts/w16_label_audit.json")

SENSOR_ATTR = [
    ("PS1", "Tekanan", "bar", "100 Hz", 6000, "fisik"), ("PS2", "Tekanan", "bar", "100 Hz", 6000, "fisik"),
    ("PS3", "Tekanan", "bar", "100 Hz", 6000, "fisik"), ("PS4", "Tekanan", "bar", "100 Hz", 6000, "fisik"),
    ("PS5", "Tekanan", "bar", "100 Hz", 6000, "fisik"), ("PS6", "Tekanan", "bar", "100 Hz", 6000, "fisik"),
    ("EPS1", "Daya motor", "W", "100 Hz", 6000, "fisik"), ("FS1", "Laju aliran volume", "L/min", "10 Hz", 600, "fisik"),
    ("FS2", "Laju aliran volume", "L/min", "10 Hz", 600, "fisik"), ("TS1", "Temperatur", "°C", "1 Hz", 60, "fisik"),
    ("TS2", "Temperatur", "°C", "1 Hz", 60, "fisik"), ("TS3", "Temperatur", "°C", "1 Hz", 60, "fisik"),
    ("TS4", "Temperatur", "°C", "1 Hz", 60, "fisik"), ("VS1", "Getaran", "mm/s", "1 Hz", 60, "fisik"),
    ("CE", "Efisiensi pendinginan", "%", "1 Hz", 60, "virtual"), ("CP", "Daya pendinginan", "kW", "1 Hz", 60, "virtual"),
    ("SE", "Faktor efisiensi", "%", "1 Hz", 60, "fisik"),
]
CLASS_DEF = [
    {"Kelas": "0 — Healthy", "Syarat (komponen terburuk)": "Semua normal: Cooler 100%, Valve 100%, Pump 0, Accumulator 130 bar",
     "Arti operasional": "Layak operasi, tidak perlu tindakan"},
    {"Kelas": "1 — Minor Degradation", "Syarat (komponen terburuk)": "Tingkat 1: Cooler 20% / Valve 90% / Pump 1 / Accumulator 115 bar",
     "Arti operasional": "Penurunan ringan, pantau & jadwalkan inspeksi"},
    {"Kelas": "2 — Maintenance Required", "Syarat (komponen terburuk)": "Tingkat 2: Valve 80% / Accumulator 100 bar",
     "Arti operasional": "Degradasi nyata, jadwalkan perawatan"},
    {"Kelas": "3 — Critical", "Syarat (komponen terburuk)": "Tingkat 3: Cooler 3% / Valve 73% / Pump 2 / Accumulator 90 bar",
     "Arti operasional": "Mendekati gagal total, hentikan & perbaiki segera"},
]

tabs = st.tabs([
    "1. Overview", "2. Dataset Explorer", "3. GA Optimization", "4. PSO Optimization",
    "5. Neural Network", "6. Fuzzy Inference", "7. Prediction / Simulation", "8. Model Comparison"
])

# --- TAB 1: OVERVIEW ---
with tabs[0]:
    st.subheader("Profil Proyek & Arsitektur Hybrid")
    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown("""
**Permasalahan:** Degradasi komponen sistem hidrolik (cooler, valve, pompa internal, dan akumulator)
sering kali tidak terdeteksi hingga terjadi kegagalan total. Menggunakan seluruh 17 sensor berfrekuensi tinggi
secara bersamaan juga menimbulkan redundansi data dan beban komputasi.

**Tujuan:** Membangun sistem *predictive maintenance* berbasis AI hibrida yang menyeleksi sensor paling informatif
menggunakan **Genetic Algorithm (GA)**, mengoptimasi hyperparameter **1D-CNN** menggunakan **PSO**,
serta menerjemahkan prediksi menjadi rekomendasi pemeliharaan melalui **Fuzzy Inference System (FIS)**.

**Pipeline Sistem:**
`UCI Hydraulic Dataset (ID 447)` → `Resampling 1 Hz (60x17) & Scaling` → `GA Sensor Selection`
→ `PSO Hyperparameter Tuning` → `1D-CNN Classifier` → `Fuzzy Decision Layer`
""")
        st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", fontsize=10];
  data [label="UCI 447\n17 sensor, 2205 siklus"]; pre [label="Resampling 1 Hz\n60x17 + StandardScaler\n(fit train)"];
  ga [label="GA\nseleksi sensor\n8 dari 17", fillcolor="#dbeafe"]; pso [label="PSO\ntuning hyperparameter", fillcolor="#fef3c7"];
  nn [label="1D-CNN\n(GA+PSO+NN)", fillcolor="#d1fae5"]; fis [label="Fuzzy Mamdani\nseverity, confidence, SE", fillcolor="#fee2e2"];
  dec [label="Keputusan\nHealthy / Minor /\nMaintenance / Critical"]; ui [label="Streamlit\ndashboard online"];
  data -> pre -> ga -> nn; pso -> nn; ga -> pso [style=dashed]; nn -> fis -> dec -> ui; data -> fis [label="SE", style=dashed, fontsize=8];
}""")
    with col2:
        st.markdown("**Anggota Kelompok 11:**")
        st.table(pd.DataFrame([
            {"NIM": "04231035", "Nama": "Frisca Aulia Wibisono", "Peran Utama": "Data Pipeline, EDA & Dokumentasi"},
            {"NIM": "04231077", "Nama": "Rendy Muslim Arifin", "Peran Utama": "Arsitektur 1D-CNN & Evaluasi"},
            {"NIM": "04241008", "Nama": "Alfandi Dino Adhanul", "Peran Utama": "Optimasi GA & PSO"},
            {"NIM": "04231050", "Nama": "Muhammad Afdil Nurrahman", "Peran Utama": "Fuzzy Inference & Streamlit"},
        ]))

# --- TAB 2: DATASET EXPLORER ---
with tabs[1]:
    st.subheader("Dataset Explorer — Condition Monitoring of Hydraulic Systems (UCI ID 447)")
    if eda:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Siklus Kerja", eda["n_samples"])
        m2.metric("Durasi / Time-Steps", f"{eda['time_steps']} detik (1 Hz)")
        m3.metric("Jumlah Channel Sensor", eda["n_channels"])
        m4.metric("Total Missing Values", sum(s["missing"] for s in eda["sensor_stats"]))
        c1, c2 = st.columns(2)
        with c1:
            dist_df = pd.DataFrame(list(eda["class_distribution"].items()), columns=["Kondisi Sistem", "Jumlah Siklus"])
            st.plotly_chart(px.bar(dist_df, x="Kondisi Sistem", y="Jumlah Siklus", color="Kondisi Sistem",
                                   color_discrete_map={"Healthy": "#0aac23", "Minor Degradation": "#fbb315",
                                                       "Maintenance Required": "#f18a59", "Critical": "#dc3c3d"},
                                   text="Jumlah Siklus",
                                   title="Distribusi Kelas Target (4 Status Kesehatan)"), width="stretch")
        with c2:
            st.markdown("**Statistik Deskriptif 17 Channel Sensor (Setelah Resampling 1 Hz)**")
            st.dataframe(pd.DataFrame(eda["sensor_stats"]), width="stretch", height=360)
    else:
        st.warning("Jalankan `python run_w12_baseline.py` terlebih dahulu untuk memuat hasil EDA.")

    st.markdown("#### Atribut per sensor (dari `description.txt` & `documentation.txt` UCI)")
    st.caption("Satu siklus = beban konstan 60 detik. Berkas mentah: baris = siklus, kolom = titik waktu. "
               "Total 43.680 atribut/siklus; pada pipeline semua kanal dirata-ratakan per detik menjadi 60 × 17. "
               "Penjelasan lengkap: data/raw/README.md di repo.")
    st.dataframe(pd.DataFrame(SENSOR_ATTR, columns=["Sensor", "Besaran fisik", "Satuan", "Sampling",
                                                     "Kolom per siklus", "Jenis"]),
                 width="stretch", hide_index=True, height=35 * 18 + 3)

    st.markdown("#### Definisi 4 status kesehatan (label target)")
    st.markdown("UCI tidak menyediakan kelas Healthy/Critical; `profile.txt` hanya memuat kondisi 4 komponen. "
                "Setiap komponen diberi tingkat 0–3, lalu **status sistem = tingkat komponen terburuk** "
                "(`y = max(cooler, valve, pump, accumulator)`).")
    dfc = pd.DataFrame(CLASS_DEF)
    if eda:
        tot = sum(eda["class_distribution"].values())
        dfc["Jumlah siklus"] = list(eda["class_distribution"].values())
        dfc["Proporsi"] = [f"{100 * v / tot:.2f}%" for v in eda["class_distribution"].values()]
    st.dataframe(dfc, width="stretch", hide_index=True)
    st.dataframe(pd.DataFrame({
        "Tingkat": ["0 Normal", "1 Ringan", "2 Sedang", "3 Kritis"],
        "Cooler": ["100%", "20%", "—", "3%"], "Valve": ["100%", "90%", "80%", "73%"],
        "Pump leakage": ["0", "1", "—", "2"], "Accumulator": ["130 bar", "115 bar", "100 bar", "90 bar"]}),
        width="stretch", hide_index=True)

    if audit:
        st.markdown("#### Audit label: adakah anomali *Critical = Healthy*?")
        cp = audit["check_profile"]
        a1, a2, a3 = st.columns(3)
        a1.metric("Healthy dengan komponen tidak normal", len(cp["healthy_but_component_not_optimal"]))
        a2.metric("Critical tanpa komponen kritis", len(cp["critical_without_component_at_failure"]))
        a3.metric("Critical diprediksi Healthy (model D, 2.205 siklus)", len(audit["anomalies_critical_vs_healthy"]))
        for an in audit["anomalies_critical_vs_healthy"]:
            ref = audit["physical_reference"]
            st.info(f"Siklus #{an['cycle']} ({an['split']} set): label **{an['label']}** (profile {an['profile'][:4]}, "
                    f"stable flag {an['profile'][4]}), model D memprediksi **{an['pred_D']}**. Sinyal masih seperti kondisi sehat: "
                    f"CE {an['CE_mean']}% dan TS1 {an['TS1_mean']} °C (Healthy: {ref['CE_mean_healthy']}% / {ref['TS1_mean_healthy']} °C; "
                    f"cooler 3% tunak: {ref['CE_mean_cooler3_stable']}% / {ref['TS1_mean_cooler3_stable']} °C). "
                    "Ini siklus pertama eksperimen saat sistem belum tunak, jadi anomali transien, bukan salah label.")
        if os.path.exists("reports/figures/w16_label_audit.png"):
            st.image("reports/figures/w16_label_audit.png", width="stretch")

# --- TAB 3: GA OPTIMIZATION ---
with tabs[2]:
    st.subheader("Genetic Algorithm (GA) — Seleksi Channel Sensor")
    if ga_res:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Best Fitness (Multi-Seed)", ga_res["stochastic_stats"]["best_fitness"])
        s2.metric("Mean ± Std Fitness", f"{ga_res['stochastic_stats']['mean_fitness']} ± {ga_res['stochastic_stats']['std_fitness']}")
        s3.metric("Sensor Terpilih", f"{len(ga_res['selected_sensors'])} / 17")
        s4.metric("Best Seed", ga_res["best_seed"])
        fig_conv = go.Figure()
        for run in ga_res["seed_runs"]:
            df_h = pd.DataFrame(run["history"])
            fig_conv.add_trace(go.Scatter(x=df_h["generation"], y=df_h["best_fitness"], mode="lines+markers",
                                          name=f"Best Fitness (Seed {run['seed']})"))
        fig_conv.update_layout(title="Kurva Konvergensi GA per Seed (Evaluasi Validation Set)",
                               xaxis_title="Generasi", yaxis_title="Nilai Fitness")
        st.plotly_chart(fig_conv, width="stretch")
        col_a, col_b = st.columns(2)
        col_a.success(f"**Sensor Terpilih ({len(ga_res['selected_sensors'])}):** {', '.join(ga_res['selected_sensors'])}")
        col_b.error(f"**Sensor Dieliminasi ({len(ga_res['eliminated_sensors'])}):** {', '.join(ga_res['eliminated_sensors'])}")
        if "selection_frequency" in ga_res:
            fq = pd.DataFrame(list(ga_res["selection_frequency"].items()), columns=["Sensor", "Terpilih di # seed"])
            st.plotly_chart(px.bar(fq, x="Sensor", y="Terpilih di # seed", title="Stabilitas pemilihan sensor lintas seed"),
                            width="stretch")
    else:
        st.info("Jalankan `python run_w13_ga.py` untuk menampilkan hasil optimasi GA.")

# --- TAB 4: PSO OPTIMIZATION ---
with tabs[3]:
    st.subheader("Particle Swarm Optimization (PSO) — Tuning Hyperparameter 1D-CNN")
    if pso_res:
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.markdown("**Search space (partikel 7 dimensi)**")
            ss = pd.DataFrame(pso_res["search_space"])
            ss.loc[ss["name"] == "log10_lr", "name"] = "learning_rate (log10)"
            ss.loc[ss["name"] == "batch_idx", "name"] = f"batch_size {pso_res['batch_choices']}"
            st.dataframe(ss, width="stretch", hide_index=True)
        with c2:
            st.markdown("**Parameter swarm**")
            p = pso_res["pso_params"]
            st.dataframe(pd.DataFrame([
                {"Parameter": "Jumlah partikel", "Nilai": p["n_particles"]},
                {"Parameter": "Iterasi maksimum", "Nilai": p["max_iter"]},
                {"Parameter": "Inertia w (linear decay)", "Nilai": f"{p['w_max']} → {p['w_min']}"},
                {"Parameter": "c1 (kognitif) / c2 (sosial)", "Nilai": f"{p['c1']} / {p['c2']}"},
                {"Parameter": "Velocity clamp", "Nilai": f"{p['v_max_frac']} × rentang dimensi"},
                {"Parameter": "Stopping rule", "Nilai": f"max_iter atau gbest stagnan {p['patience']} iterasi"},
                {"Parameter": "Fitness", "Nilai": "Macro-F1 validation"},
                {"Parameter": "Epoch evaluasi / partikel", "Nilai": f"{p['eval_epochs']} (EarlyStopping {p['eval_patience']})"},
                {"Parameter": "Seed independen", "Nilai": str(pso_res["seeds"])},
            ]).astype(str), width="stretch", hide_index=True)
        exp_name = st.radio("Eksperimen", list(pso_res["experiments"].keys()), horizontal=True)
        exp = pso_res["experiments"][exp_name]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("gbest terbaik (val F1)", f"{exp['stats']['best']:.4f}")
        m2.metric("Mean ± Std (3 seed)", f"{exp['stats']['mean']:.4f} ± {exp['stats']['std']:.4f}")
        m3.metric("Total model dilatih", exp["total_model_trainings"])
        m4.metric("Waktu optimasi", f"{exp['total_time_sec']/60:.1f} menit")
        fig = go.Figure()
        for r in exp["runs"]:
            h = pd.DataFrame(r["history"])
            fig.add_trace(go.Scatter(x=h["iteration"], y=h["gbest_fitness"], mode="lines+markers", name=f"gbest seed {r['seed']}"))
            fig.add_trace(go.Scatter(x=h["iteration"], y=h["iter_mean_fitness"], mode="lines", line=dict(dash="dot"),
                                     name=f"mean swarm seed {r['seed']}", opacity=0.5))
        fig.update_layout(title=f"Kurva konvergensi gbest — {exp_name}", xaxis_title="Iterasi", yaxis_title="Macro-F1 validation")
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Hyperparameter terbaik (gbest)**")
        st.dataframe(pd.DataFrame([exp["best_hparams"]]), width="stretch", hide_index=True)
        with st.expander("Log seluruh partikel (posisi ter-decode & fitness)"):
            st.dataframe(pd.DataFrame([dict(seed=r["seed"], **pl) for r in exp["runs"] for pl in r["particles"]]),
                         width="stretch", height=300)
    else:
        st.info("Jalankan `python run_w14_pso.py` untuk menampilkan hasil PSO.")

# --- TAB 5: NEURAL NETWORK ---
with tabs[4]:
    st.subheader("1D-CNN — Arsitektur, Kurva Training & Metrik")
    if cmp_res:
        name = st.selectbox("Model", list(cmp_res["models"].keys()), index=3)
        m = cmp_res["models"][name]
        hp = m["hparams"]
        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.markdown(f"""
**Arsitektur ({m['n_sensors']} channel input, 60 time-step):**
1. Conv1D({hp['filters_1']}, kernel={hp['kernel_size']}, ReLU) → BatchNorm → MaxPool(2)
2. Conv1D({hp['filters_2']}, kernel={hp['kernel_size']}, ReLU) → BatchNorm → GlobalAvgPool
3. Dense({hp['dense_units']}, ReLU) → Dropout({hp['dropout_rate']})
4. Dense(4, Softmax)

Optimizer Adam (lr = {hp['learning_rate']:.2e}), batch size {hp['batch_size']}
**Jumlah parameter:** {m['n_params']:,}

**Alasan 1D-CNN:** tiap siklus adalah deret waktu multivariat 60×C; konvolusi 1D menangkap pola lokal
(transien tekanan/aliran) dan berbagi bobot antar waktu sehingga ringan dibanding RNN.
""")
        with c2:
            h = pd.DataFrame(m["checkpoint_history"])
            h["epoch"] = np.arange(1, len(h) + 1)
            st.plotly_chart(px.line(h, x="epoch", y=["loss", "val_loss"], title=f"Loss (checkpoint seed {m['checkpoint_seed']})"),
                            width="stretch")
            st.plotly_chart(px.line(h, x="epoch", y=["accuracy", "val_accuracy"], title="Accuracy"), width="stretch")
        t = m["checkpoint_metrics"]["test"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test Accuracy", f"{t['accuracy']:.4f}")
        k2.metric("Test Precision (macro)", f"{t['precision_macro']:.4f}")
        k3.metric("Test Recall (macro)", f"{t['recall_macro']:.4f}")
        k4.metric("Test F1 (macro)", f"{t['f1_macro']:.4f}")
        cm = np.array(t["confusion_matrix"])
        st.plotly_chart(px.imshow(cm, x=CLASS_NAMES, y=CLASS_NAMES, text_auto=True, color_continuous_scale="Blues",
                                  labels=dict(x="Prediksi", y="Aktual"), title="Confusion matrix (test)"),
                        width="stretch")
    else:
        st.info("Jalankan `python run_w14_experiments.py` untuk menampilkan hasil Neural Network.")

# --- TAB 6: FUZZY ---
with tabs[5]:
    from src.fuzzy_system import VARIABLES, OUTPUT, RULES, ACTIONS, HydraulicFuzzySystem, _mf, check_rule_base
    st.subheader("Fuzzy Inference System — Keputusan Pemeliharaan (Mamdani)")
    st.markdown("""
FIS mengubah keluaran 1D-CNN (GA+PSO+NN) menjadi **keputusan pemeliharaan yang dapat dijelaskan**:
**Healthy → Minor Degradation → Maintenance Required → Critical**.

| Input | Sumber | Rumus |
|---|---|---|
| *Severity* (0–1) | probabilitas NN | S = Σ pₖ·k / 3, k = 0 (Healthy) … 3 (Critical) |
| *Confidence* (0,25–1) | probabilitas NN | C = max pₖ |
| *Efficiency* SE (%) | sensor fisik SE (rata-rata siklus) | nilai mentah, bukti fisik independen dari NN |

Operator: AND = min, implikasi = min (clipping), agregasi = max, defuzzifikasi = **centroid** → skor kondisi 0–100.
Fuzzy adalah lapisan keputusan, bukan pengganti NN; performanya tidak disetarakan dengan akurasi NN.
""")
    cols = st.columns(2)
    for i, (var, spec) in enumerate(list(VARIABLES.items()) + [("output", OUTPUT)]):
        lo, hi = spec["universe"]
        g = np.linspace(lo, hi, 300)
        f = go.Figure()
        for t, sp in spec["terms"].items():
            f.add_trace(go.Scatter(x=g, y=_mf(g, sp), mode="lines", name=t))
        f.update_layout(title=f"Membership — {spec['label']}", height=280, margin=dict(t=40, b=30),
                        yaxis_title="μ", legend=dict(orientation="h", y=-0.25))
        cols[i % 2].plotly_chart(f, width="stretch")

    st.markdown("**Rule base (36 aturan, lengkap 4 × 3 × 3)**")
    rb = pd.DataFrame(RULES)
    rb.index = np.arange(1, len(rb) + 1)
    rb.columns = ["Severity", "Confidence", "Efficiency (SE)", "THEN Kondisi"]
    c1, c2 = st.columns([1.4, 1])
    c1.dataframe(rb, width="stretch", height=330)
    with c2:
        st.markdown("""
**Logika aturan**
1. Dasar: severity Low/Medium/High/VeryHigh → Healthy/Minor/Maintenance/Critical.
2. Kehati-hatian: confidence **Low** → minimal *Minor Degradation* (perlu inspeksi manual).
3. Bukti fisik: SE **Low** dan NN tidak yakin penuh → naik satu tingkat; SE Medium + confidence Low → naik satu tingkat.
""")
        chk = check_rule_base()
        st.markdown("**Uji konsistensi rule base**")
        st.dataframe(pd.DataFrame([
            {"Uji": "Jumlah rule", "Hasil": chk["n_rules"]},
            {"Uji": "Lengkap (semua kombinasi tercakup)", "Hasil": "✅" if chk["complete"] else "❌"},
            {"Uji": "Rule konflik (antecedent sama, consequent beda)", "Hasil": chk["conflicting_rules"]},
            {"Uji": "Monoton terhadap severity", "Hasil": "✅" if chk["monotone_in_severity"] else "❌"},
            {"Uji": "Monoton terhadap efficiency", "Hasil": "✅" if chk["monotone_in_efficiency"] else "❌"},
            {"Uji": "Cakupan minimum μ (tiap variabel)", "Hasil": ", ".join(f"{k}: {v:.2f}" for k, v in chk["min_coverage_per_variable"].items())},
        ]).astype(str), width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("**Simulator FIS interaktif** — geser input untuk melihat rule yang aktif dan hasil defuzzifikasi.")
    s1, s2, s3 = st.columns(3)
    sv = s1.slider("Severity NN", 0.0, 1.0, 0.35, 0.01)
    cv = s2.slider("Confidence NN", 0.25, 1.0, 0.55, 0.01)
    ev = s3.slider("Efficiency SE (%)", 20.0, 70.0, 45.0, 0.5)
    r = HydraulicFuzzySystem().infer(sv, cv, ev)
    z = np.linspace(0, 100, len(r["aggregated"]))
    ff = go.Figure()
    for t, sp in OUTPUT["terms"].items():
        ff.add_trace(go.Scatter(x=z, y=_mf(z, sp), mode="lines", line=dict(dash="dot"), name=t))
    ff.add_trace(go.Scatter(x=z, y=r["aggregated"], fill="tozeroy", name="Agregasi", line=dict(color="black")))
    ff.add_vline(x=r["score"], line_color="red", annotation_text=f"centroid = {r['score']:.1f}")
    ff.update_layout(title="Output teragregasi & centroid", height=320, xaxis_title="Skor kondisi", yaxis_title="μ")
    a1, a2 = st.columns([1.3, 1])
    a1.plotly_chart(ff, width="stretch")
    with a2:
        st.metric("Keputusan fuzzy", r["decision"], f"skor {r['score']:.1f} / 100", delta_color="off")
        st.info(r["action"])
        st.dataframe(pd.DataFrame(r["fired_rules"][:8]), width="stretch", hide_index=True)

    if fz_res:
        st.markdown("---")
        st.markdown("**Validasi keputusan & skenario ekstrem** (hasil `run_w15_fuzzy.py`)")
        st.dataframe(pd.DataFrame(fz_res["extreme_scenarios"]), width="stretch", hide_index=True)
        st.caption("Skor fuzzy pada test set per kelas aktual: " + "; ".join(
            f"{k}: {v['mean']} [{v['min']}–{v['max']}]" for k, v in fz_res["test_score_by_true_class"].items()))


# --- TAB 7: PREDICTION ---
with tabs[6]:
    from src.fuzzy_system import HydraulicFuzzySystem, CLASS_NAMES as FZ_CLASSES
    st.subheader("Prediction / Simulation — Input sensor → 1D-CNN → keputusan fuzzy")
    if pipe and os.path.exists("artifacts/demo_test_samples.npz"):
        model_name = st.selectbox("Model untuk inference", list(pipe["models"].keys()), index=3, key="pred_model")
        mode = st.radio("Sumber input", ["Sampel test set", "Simulasi manual (ubah level sensor)",
                                         "Upload CSV (60 baris × 17 kolom sensor, 1 Hz)"], horizontal=True)
        sensor_names = [s["name"] for s in pipe["sensor_specs"]]
        demo = np.load("artifacts/demo_test_samples.npz")
        opts = [f"Siklus #{cid} (label: {CLASS_NAMES[y]})" for cid, y in zip(demo["cycle_id"], demo["y"])]
        X_in, y_true = None, None
        if mode == "Sampel test set":
            i = st.selectbox("Pilih siklus", range(len(opts)), format_func=lambda k: opts[k])
            X_in, y_true = demo["X"][i], int(demo["y"][i])
            buf = io.StringIO(); pd.DataFrame(X_in, columns=sensor_names).to_csv(buf, index=False)
            st.download_button("Unduh siklus ini sebagai CSV contoh", buf.getvalue(), file_name="contoh_siklus.csv")
        elif mode.startswith("Simulasi"):
            i = st.selectbox("Siklus dasar", range(len(opts)), format_func=lambda k: opts[k], key="sim_base")
            st.caption("Ubah level rata-rata sensor (persen terhadap nilai asli). Sensor terpilih GA ditampilkan lebih dulu.")
            sel_idx = pipe["models"][model_name]["sensor_idx"]
            order = list(dict.fromkeys(list(sel_idx) + list(range(17))))
            shown = st.multiselect("Sensor yang diubah", [sensor_names[k] for k in order],
                                   default=[sensor_names[k] for k in order[:4]])
            X_in = demo["X"][i].copy()
            sc = st.columns(4)
            for n_i, nm in enumerate(shown):
                pct = sc[n_i % 4].slider(f"{nm} (%)", -30, 30, 0, 1, key=f"sl_{nm}")
                X_in[:, sensor_names.index(nm)] *= (1 + pct / 100)
            y_true = None
            st.caption(f"Label asli siklus dasar: {CLASS_NAMES[int(demo['y'][i])]} (berlaku hanya bila tidak ada perubahan).")
        else:
            up = st.file_uploader("CSV dengan header: " + ", ".join(sensor_names), type="csv")
            if up is not None:
                df = pd.read_csv(up)
                missing = [c for c in sensor_names if c not in df.columns]
                if missing or len(df) < 60:
                    st.error(f"Format tidak valid. Kolom hilang: {missing}; jumlah baris: {len(df)} (butuh 60).")
                elif df[sensor_names].iloc[:60].isna().any().any():
                    st.error("CSV berisi nilai kosong (NaN) pada 60 baris pertama.")
                else:
                    X_in = df[sensor_names].values[:60].astype(np.float32)
        if X_in is not None:
            pred = get_predictor(model_name)
            labels, proba = pred.predict(X_in)
            se_mean = float(X_in[:, sensor_names.index("SE")].mean())
            fz = HydraulicFuzzySystem().decide(proba[0], se_mean)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("1) Prediksi NN (argmax)", labels[0])
            k2.metric("2) Keputusan fuzzy", fz["decision"])
            k3.metric("Skor kondisi fuzzy", f"{fz['score']:.1f} / 100")
            k4.metric("Confidence NN", f"{fz['inputs']['confidence']:.3f}")
            if y_true is not None:
                st.write(f"Label sebenarnya: **{CLASS_NAMES[y_true]}** — NN {'✅' if labels[0] == CLASS_NAMES[y_true] else '❌'}, "
                         f"fuzzy {'✅' if fz['decision'] == CLASS_NAMES[y_true] else '❌'}")
            color = {"Healthy": "success", "Minor Degradation": "info", "Maintenance Required": "warning", "Critical": "error"}
            getattr(st, color[fz["decision"]])(f"**Rekomendasi:** {fz['action']}")
            c1, c2 = st.columns([1, 1.3])
            with c1:
                st.plotly_chart(px.bar(x=CLASS_NAMES, y=proba[0], labels={"x": "Kelas", "y": "Probabilitas"},
                                       title="Probabilitas kelas 1D-CNN"), width="stretch")
                st.markdown(f"**Input FIS:** severity = {fz['inputs']['severity']:.3f}, confidence = "
                            f"{fz['inputs']['confidence']:.3f}, SE = {se_mean:.2f}%")
                st.markdown("**Rule yang paling kuat aktif:**")
                st.dataframe(pd.DataFrame(fz["fired_rules"][:5]), width="stretch", hide_index=True)
                st.caption(f"Sensor yang dipakai model: {', '.join(np.array(sensor_names)[pred.sensor_idx])}")
            with c2:
                sel = st.multiselect("Sensor ditampilkan", sensor_names, default=["PS1", "FS1", "TS1", "SE"])
                dfp = pd.DataFrame(X_in, columns=sensor_names)
                dfp["detik"] = np.arange(1, 61)
                if sel:
                    st.plotly_chart(px.line(dfp, x="detik", y=sel, title="Sinyal sensor (1 Hz)"), width="stretch")
                zz = np.linspace(0, 100, len(fz["aggregated"]))
                fg = go.Figure(go.Scatter(x=zz, y=fz["aggregated"], fill="tozeroy", name="Agregasi"))
                fg.add_vline(x=fz["score"], line_color="red", annotation_text=f"centroid {fz['score']:.1f}")
                fg.update_layout(title="Defuzzifikasi (centroid)", height=260, xaxis_title="Skor kondisi")
                st.plotly_chart(fg, width="stretch")
    else:
        st.info("Jalankan `python run_w14_experiments.py` untuk membuat model & sampel demo.")

# --- TAB 8: MODEL COMPARISON ---
with tabs[7]:
    st.subheader("Model Comparison — Baseline NN vs GA+NN vs PSO+NN vs GA+PSO+NN (+ Fuzzy = E)")
    if cmp_res:
        st.caption(f"Protokol identik: {cmp_res['protocol']['split']}; maks {cmp_res['protocol']['epochs_max']} epoch, "
                   f"EarlyStopping {cmp_res['protocol']['early_stopping']}; 3 seed training {cmp_res['protocol']['train_seeds']}. "
                   "Nilai = mean ± std. Test set hanya dipakai untuk evaluasi akhir.")
        rows = []
        for n, m in cmp_res["models"].items():
            v, t, hp = m["summary"]["val"], m["summary"]["test"], m["hparams"]
            f = lambda d: f"{d['mean']:.4f} ± {d['std']:.4f}"
            rows.append({"Kode": m["code"], "Model": n, "Sensor": m["n_sensors"],
                         "Hyperparameter": f"f={hp['filters_1']}/{hp['filters_2']}, k={hp['kernel_size']}, d={hp['dense_units']}, "
                                           f"drop={hp['dropout_rate']}, lr={hp['learning_rate']:.1e}, bs={hp['batch_size']}",
                         "Val F1-macro": f(v["f1_macro"]), "Test Accuracy": f(t["accuracy"]),
                         "Test F1-macro": f(t["f1_macro"]), "Test F1-weighted": f(t["f1_weighted"]),
                         "Train (s)": round(m["train_time_sec"]["mean"], 1),
                         "Optimasi (menit)": round(m["optimization_time_sec"] / 60, 1)})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        long = []
        for n, m in cmp_res["models"].items():
            for k, lab in [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("f1_weighted", "Weighted-F1")]:
                long.append({"Model": n, "Metrik": lab, "Mean": m["summary"]["test"][k]["mean"], "Std": m["summary"]["test"][k]["std"]})
        st.plotly_chart(px.bar(pd.DataFrame(long), x="Metrik", y="Mean", error_y="Std", color="Model", barmode="group",
                               title="Test set — mean ± std"), width="stretch")
        if fz_res:
            st.markdown("**Ablation Minggu 15 — lapisan keputusan (checkpoint terbaik, test set; E = sistem final)**")
            ab = []
            for r in fz_res["ablation"]:
                t = r["test"]
                ab.append({"Kode": r["code"], "Sistem": r["system"], "Decision layer": r["decision_layer"],
                           "Accuracy": t["accuracy"], "F1-macro": t["f1_macro"], "Recall Critical": t["recall_critical"],
                           "Under-alarm": t["under_alarm_rate"], "Over-alarm": t["over_alarm_rate"],
                           "Val F1-macro": r["val"]["f1_macro"]})
            st.dataframe(pd.DataFrame(ab), width="stretch", hide_index=True)
            abd = pd.DataFrame(ab)
            abd["Label"] = abd["Kode"] + " · " + abd["Sistem"]
            abl = abd.melt(id_vars=["Kode", "Label"], value_vars=["Accuracy", "F1-macro", "Recall Critical"],
                           var_name="Metrik", value_name="Nilai")
            g1, g2 = st.columns([1.4, 1])
            with g1:
                fig_ab = px.bar(abl, x="Kode", y="Nilai", color="Metrik", barmode="group", hover_name="Label",
                                color_discrete_sequence=["#257de0", "#f47230", "#00b894"],
                                title="Grafik ablation: Accuracy, F1-macro, Recall Critical (test set)")
                fig_ab.update_yaxes(range=[0.6, 1.02])
                st.plotly_chart(fig_ab, width="stretch")
            with g2:
                alm = abd.melt(id_vars=["Kode", "Label"], value_vars=["Under-alarm", "Over-alarm"],
                               var_name="Jenis", value_name="Laju")
                alm["Laju (%)"] = alm["Laju"] * 100
                st.plotly_chart(px.bar(alm, x="Kode", y="Laju (%)", color="Jenis", barmode="group", hover_name="Label",
                                       color_discrete_map={"Under-alarm": "#f47230", "Over-alarm": "#1b64be"},
                                       title="Laju salah alarm (%)"), width="stretch")
            st.caption("Under-alarm = keputusan lebih ringan dari kondisi aktual (berbahaya); over-alarm = lebih berat (konservatif). "
                       "Nilai checkpoint tunggal, berbeda dari mean ± 3 seed di atas.")
            nst = pd.DataFrame([{"Noise (× std train)": r["noise_std_factor"], "Sistem": n, **v}
                                for r in fz_res["noise_stress_test"] for n, v in
                                [("D argmax", r["D_argmax"]), ("E fuzzy", r["E_fuzzy"])]])
            st.plotly_chart(px.line(nst, x="Noise (× std train)", y="accuracy", color="Sistem", markers=True,
                                    title="Stress test: noise Gaussian pada sinyal sensor (test set)"), width="stretch")
        st.warning("Kelas Healthy hanya 3 sampel di validation dan 4 di test, sehingga Macro-F1 sangat sensitif: "
                   "satu sampel Healthy yang benar/salah menggeser Macro-F1 hingga ~0,1. Baca Macro-F1 bersama Weighted-F1 dan confusion matrix.")
    else:
        st.info("Jalankan `python run_w14_experiments.py` untuk menampilkan perbandingan.")
