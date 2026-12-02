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
                                   title="Distribusi Kelas Target (4 Status Kesehatan)"), use_container_width=True)
        with c2:
            st.markdown("**Statistik Deskriptif 17 Channel Sensor (Setelah Resampling 1 Hz)**")
            st.dataframe(pd.DataFrame(eda["sensor_stats"]), use_container_width=True, height=360)
    else:
        st.warning("Jalankan `python run_w12_baseline.py` terlebih dahulu untuk memuat hasil EDA.")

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
        st.plotly_chart(fig_conv, use_container_width=True)
        col_a, col_b = st.columns(2)
        col_a.success(f"**Sensor Terpilih ({len(ga_res['selected_sensors'])}):** {', '.join(ga_res['selected_sensors'])}")
        col_b.error(f"**Sensor Dieliminasi ({len(ga_res['eliminated_sensors'])}):** {', '.join(ga_res['eliminated_sensors'])}")
        if "selection_frequency" in ga_res:
            fq = pd.DataFrame(list(ga_res["selection_frequency"].items()), columns=["Sensor", "Terpilih di # seed"])
            st.plotly_chart(px.bar(fq, x="Sensor", y="Terpilih di # seed", title="Stabilitas pemilihan sensor lintas seed"),
                            use_container_width=True)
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
            st.dataframe(ss, use_container_width=True, hide_index=True)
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
            ]).astype(str), use_container_width=True, hide_index=True)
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
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("**Hyperparameter terbaik (gbest)**")
        st.dataframe(pd.DataFrame([exp["best_hparams"]]), use_container_width=True, hide_index=True)
        with st.expander("Log seluruh partikel (posisi ter-decode & fitness)"):
            st.dataframe(pd.DataFrame([dict(seed=r["seed"], **pl) for r in exp["runs"] for pl in r["particles"]]),
                         use_container_width=True, height=300)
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
                            use_container_width=True)
            st.plotly_chart(px.line(h, x="epoch", y=["accuracy", "val_accuracy"], title="Accuracy"), use_container_width=True)
        t = m["checkpoint_metrics"]["test"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test Accuracy", f"{t['accuracy']:.4f}")
        k2.metric("Test Precision (macro)", f"{t['precision_macro']:.4f}")
        k3.metric("Test Recall (macro)", f"{t['recall_macro']:.4f}")
        k4.metric("Test F1 (macro)", f"{t['f1_macro']:.4f}")
        cm = np.array(t["confusion_matrix"])
        st.plotly_chart(px.imshow(cm, x=CLASS_NAMES, y=CLASS_NAMES, text_auto=True, color_continuous_scale="Blues",
                                  labels=dict(x="Prediksi", y="Aktual"), title="Confusion matrix (test)"),
                        use_container_width=True)
    else:
        st.info("Jalankan `python run_w14_experiments.py` untuk menampilkan hasil Neural Network.")

# --- TAB 6: FUZZY ---
with tabs[5]:
    st.info("Milestone Minggu 15: Fuzzy Inference System (Healthy - Minor Degradation - Maintenance Required - Critical).")

# --- TAB 7: PREDICTION (BETA) ---
with tabs[6]:
    st.subheader("Prediction / Simulation (beta) — Input sensor → prediksi 1D-CNN")
    st.caption("Versi beta Minggu 14: keluaran berupa probabilitas kelas NN. Keputusan fuzzy ditambahkan pada Minggu 15.")
    if pipe and os.path.exists("artifacts/demo_test_samples.npz"):
        model_name = st.selectbox("Model untuk inference", list(pipe["models"].keys()), index=3, key="pred_model")
        mode = st.radio("Sumber input", ["Sampel test set", "Upload CSV (60 baris × 17 kolom sensor, 1 Hz)"], horizontal=True)
        sensor_names = [s["name"] for s in pipe["sensor_specs"]]
        X_in, y_true = None, None
        if mode == "Sampel test set":
            demo = np.load("artifacts/demo_test_samples.npz")
            opts = [f"Siklus #{cid} (label: {CLASS_NAMES[y]})" for cid, y in zip(demo["cycle_id"], demo["y"])]
            i = st.selectbox("Pilih siklus", range(len(opts)), format_func=lambda k: opts[k])
            X_in, y_true = demo["X"][i], int(demo["y"][i])
            buf = io.StringIO(); pd.DataFrame(X_in, columns=sensor_names).to_csv(buf, index=False)
            st.download_button("Unduh siklus ini sebagai CSV contoh", buf.getvalue(), file_name="contoh_siklus.csv")
        else:
            up = st.file_uploader("CSV dengan header: " + ", ".join(sensor_names), type="csv")
            if up is not None:
                df = pd.read_csv(up)
                missing = [c for c in sensor_names if c not in df.columns]
                if missing or len(df) < 60:
                    st.error(f"Format tidak valid. Kolom hilang: {missing}; jumlah baris: {len(df)} (butuh 60).")
                else:
                    X_in = df[sensor_names].values[:60].astype(np.float32)
        if X_in is not None:
            pred = get_predictor(model_name)
            labels, proba = pred.predict(X_in)
            c1, c2 = st.columns([1, 1.3])
            with c1:
                st.metric("Prediksi kondisi sistem", labels[0])
                if y_true is not None:
                    st.write(f"Label sebenarnya: **{CLASS_NAMES[y_true]}** {'✅' if labels[0] == CLASS_NAMES[y_true] else '❌'}")
                st.write(f"Sensor yang dipakai model: {', '.join(np.array(sensor_names)[pred.sensor_idx])}")
                st.plotly_chart(px.bar(x=CLASS_NAMES, y=proba[0], labels={"x": "Kelas", "y": "Probabilitas"},
                                       title="Probabilitas kelas"), use_container_width=True)
            with c2:
                sel = st.multiselect("Sensor ditampilkan", sensor_names, default=["PS1", "FS1", "TS1", "SE"])
                dfp = pd.DataFrame(X_in, columns=sensor_names)
                dfp["detik"] = np.arange(1, 61)
                if sel:
                    st.plotly_chart(px.line(dfp, x="detik", y=sel, title="Sinyal sensor (1 Hz)"), use_container_width=True)
    else:
        st.info("Jalankan `python run_w14_experiments.py` untuk membuat model & sampel demo.")

# --- TAB 8: MODEL COMPARISON ---
with tabs[7]:
    st.subheader("Model Comparison — Baseline NN vs GA+NN vs PSO+NN vs GA+PSO+NN")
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
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        long = []
        for n, m in cmp_res["models"].items():
            for k, lab in [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("f1_weighted", "Weighted-F1")]:
                long.append({"Model": n, "Metrik": lab, "Mean": m["summary"]["test"][k]["mean"], "Std": m["summary"]["test"][k]["std"]})
        st.plotly_chart(px.bar(pd.DataFrame(long), x="Metrik", y="Mean", error_y="Std", color="Model", barmode="group",
                               title="Test set — mean ± std"), use_container_width=True)
        st.warning("Kelas Healthy hanya 3 sampel di validation dan 4 di test, sehingga Macro-F1 sangat sensitif: "
                   "satu sampel Healthy yang benar/salah menggeser Macro-F1 hingga ~0,1. Baca Macro-F1 bersama Weighted-F1 dan confusion matrix.")
    else:
        st.info("Jalankan `python run_w14_experiments.py` untuk menampilkan perbandingan.")
