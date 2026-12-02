"""Membangun reports/W14_PSO_NN_Progress.pdf (HTML -> PDF via Chromium/Playwright)."""
import json, base64, os, subprocess
ga = json.load(open("artifacts/w13_ga_results.json"))
pso = json.load(open("artifacts/w14_pso_results.json"))
cmp_ = json.load(open("artifacts/w14_comparison_results.json"))
P = pso["pso_params"]

def img(p, w="100%"):
    b = base64.b64encode(open(p, "rb").read()).decode()
    return f'<img src="data:image/png;base64,{b}" style="width:{w}">'

def ms(d, k): return f"{d[k]['mean']:.4f} ± {d[k]['std']:.4f}"

ss_rows = "".join(
    f"<tr><td>{s['name'].replace('log10_lr','learning rate (log<sub>10</sub>)').replace('batch_idx','batch size (indeks)')}</td>"
    f"<td>{s['low']}</td><td>{s['high']}</td><td>{s['type']}</td></tr>" for s in pso["search_space"])

pso_rows = ""
for lab, e in pso["experiments"].items():
    for r in e["runs"]:
        hp = r["best_hparams"]
        pso_rows += (f"<tr><td>{lab}</td><td>{r['seed']}</td><td>{r['best_fitness']:.4f}</td><td>{r['iterations_run']}</td>"
                     f"<td>{r['n_model_trainings']}</td><td>{r['elapsed_sec']/60:.1f}</td>"
                     f"<td>{hp['filters_1']}/{hp['filters_2']}, k={hp['kernel_size']}, d={hp['dense_units']}, "
                     f"drop={hp['dropout_rate']}, lr={hp['learning_rate']:.2e}, bs={hp['batch_size']}</td></tr>")
    pso_rows += (f"<tr class='sum'><td colspan='2'>{lab} — best / mean ± std</td>"
                 f"<td colspan='5'>{e['stats']['best']:.4f} / {e['stats']['mean']:.4f} ± {e['stats']['std']:.4f} "
                 f"(gbest terpilih: seed {e['best_seed']})</td></tr>")

m4 = ""
for n, m in cmp_["models"].items():
    hp, v, t = m["hparams"], m["summary"]["val"], m["summary"]["test"]
    m4 += (f"<tr><td><b>{m['code']}</b> {n}</td><td>{m['n_sensors']}</td>"
           f"<td>{hp['filters_1']}/{hp['filters_2']}, k={hp['kernel_size']}, d={hp['dense_units']}, drop={hp['dropout_rate']}, "
           f"lr={hp['learning_rate']:.1e}, bs={hp['batch_size']}</td><td>{m['n_params']:,}</td>"
           f"<td>{ms(v,'f1_macro')}</td><td>{ms(t,'accuracy')}</td><td>{ms(t,'precision_macro')}</td><td>{ms(t,'recall_macro')}</td>"
           f"<td><b>{ms(t,'f1_macro')}</b></td><td>{ms(t,'f1_weighted')}</td>"
           f"<td>{m['train_time_sec']['mean']:.1f}</td><td>{m['optimization_time_sec']/60:.1f}</td></tr>")

seed_rows = "".join(
    f"<tr><td>{n}</td>" + "".join(f"<td>{r['val']['f1_macro']:.4f} / {r['test']['f1_macro']:.4f} / {r['test']['accuracy']:.4f}</td>" for r in m["runs"]) + f"<td>{m['checkpoint_seed']}</td></tr>"
    for n, m in cmp_["models"].items())

ga_rows = "".join(f"<tr><td>{r['seed']}</td><td>{r['best_fitness']:.4f}</td><td>{r['best_val_f1']:.4f}</td><td>{r['n_selected']}</td>"
                  f"<td>{', '.join(r['selected_sensors'])}</td><td>{len(r['history'])}</td><td>{r['elapsed_sec']/60:.1f}</td></tr>" for r in ga["seed_runs"])

A, B, C, D = [cmp_["models"][k] for k in ["Baseline NN", "GA+NN", "PSO+NN", "GA+PSO+NN"]]
tf1 = lambda m: m["summary"]["test"]["f1_macro"]["mean"]
cmD = D["checkpoint_metrics"]["test"]["confusion_matrix"]

html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 16mm 14mm; }}
body {{ font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 9.6pt; line-height: 1.45; color:#111; }}
h1 {{ font-size: 15pt; margin: 0 0 4px; }} h2 {{ font-size: 11.5pt; margin: 16px 0 6px; border-bottom: 1px solid #bbb; padding-bottom:2px }}
h3 {{ font-size: 10pt; margin: 10px 0 4px; }}
table {{ border-collapse: collapse; width: 100%; margin: 6px 0 8px; font-size: 8.2pt; page-break-inside: avoid; }}
th, td {{ border: 1px solid #999; padding: 3px 5px; text-align: left; vertical-align: top; }}
th {{ background: #eef1f5; }} tr.sum td {{ background:#f6f6f6; font-style: italic; }}
.cap {{ font-size: 8.2pt; color:#444; margin: 2px 0 10px; }} .box {{ background:#f4f7fb; border-left: 3px solid #2563eb; padding:6px 9px; margin:8px 0; }}
code {{ font-size: 8.4pt; background:#f2f2f2; padding: 0 3px; }} .fig {{ page-break-inside: avoid; }}
</style></head><body>
<h1>Laporan Progres Minggu 14 — PSO, Neural Network dan Eksperimen Pembanding</h1>
<div>Kelompok 11 · Intelligent Hydraulic Predictive Maintenance · UCI ID 447 · Kecerdasan Buatan TE2514031 · Gasal 2026/2027</div>
<div>Frisca Aulia Wibisono (04231035) · Rendy Muslim Arifin (04231077) · Alfandi Dino Adhanul (04241008) · Muhammad Afdil Nurrahman (04231050)</div>

<div class="box"><b>Hasil utama.</b> PSO dijalankan sebagai optimasi riil (3 seed × maks. 8 partikel × 10 iterasi) untuk 7 hyperparameter 1D-CNN.
Dengan protokol evaluasi yang identik (split sama, 3 seed training), konfigurasi <b>GA+PSO+NN</b> ({D['n_sensors']} sensor hasil GA Minggu 13) memberi
Macro-F1 test <b>{ms(D['summary']['test'],'f1_macro')}</b> dan akurasi <b>{ms(D['summary']['test'],'accuracy')}</b>, dibanding
Baseline NN {ms(A['summary']['test'],'f1_macro')} / {ms(A['summary']['test'],'accuracy')}. PSO saja (17 sensor) menaikkan Macro-F1 menjadi
{ms(C['summary']['test'],'f1_macro')}; GA saja (hyperparameter default) {ms(B['summary']['test'],'f1_macro')}.
Revisi 2 Des 2026: model B dan D dilatih ulang memakai subset sensor GA <b>asli Minggu 13</b> agar konsisten dengan laporan Minggu 13; model A dan C tidak berubah.</div>

<h2>1. Data dan protokol eksperimen</h2>
<p>Dataset Condition Monitoring of Hydraulic Systems (2.205 siklus × 60 detik × 17 sensor) di-resample ke 1 Hz → tensor (2205, 60, 17).
Label = kondisi komponen terburuk (cooler, valve, pompa, akumulator) → 4 kelas: Healthy (21), Minor Degradation (187), Maintenance Required (224), Critical (1.773).
Split stratified 70/15/15 (<code>random_state=42</code>, train {cmp_['protocol']['n_train']} / val {cmp_['protocol']['n_val']} / test {cmp_['protocol']['n_test']}) sama dengan Minggu 12–13.
<code>StandardScaler</code> per channel di-fit hanya pada train; subset sensor GA diambil setelah scaling.</p>
<p><b>Pencegahan bias &amp; leakage:</b> fitness GA dan PSO hanya memakai <i>validation set</i>; test set hanya dipakai sekali pada evaluasi akhir.
Keempat model final dilatih dengan protokol yang sama: maks. {cmp_['protocol']['epochs_max']} epoch, EarlyStopping ({cmp_['protocol']['early_stopping']}),
3 seed training {cmp_['protocol']['train_seeds']}, dilaporkan mean ± std. Checkpoint yang disimpan = seed dengan Macro-F1 <i>validation</i> tertinggi.</p>

<h2>2. Rekap GA (input untuk eksperimen B dan D)</h2>
<p>Subset sensor untuk eksperimen B dan D diambil langsung dari hasil GA Minggu 13 (24 Nov 2026, <code>artifacts/w13_ga_results.json</code>), tanpa menjalankan GA ulang.
Parameter GA: (biner 17-bit, populasi 14, maks. 15 generasi, tournament k=3, uniform crossover 0,8, bit-flip 0,1, elitism 2,
fitness = F1<sub>macro,val</sub> − 0,05·n<sub>sensor</sub>/17, stop jika 5 generasi stagnan).</p>
<table><tr><th>Seed</th><th>Best fitness</th><th>Val F1</th><th>#Sensor</th><th>Sensor terpilih</th><th>Generasi</th><th>Waktu (menit)</th></tr>{ga_rows}
<tr class="sum"><td colspan="7">Best / mean ± std fitness: {ga['stochastic_stats']['best_fitness']} / {ga['stochastic_stats']['mean_fitness']} ± {ga['stochastic_stats']['std_fitness']}.
Subset terbaik (seed {ga['best_seed']}): <b>{', '.join(ga['selected_sensors'])}</b>. {', '.join(k for k, v in ga['selection_frequency'].items() if v == 3)} terpilih di ketiga seed.</td></tr></table>

<h2>3. Desain PSO</h2>
<p><b>Particle.</b> Setiap partikel adalah vektor kontinu 7 dimensi <i>x</i> = [filters<sub>1</sub>, filters<sub>2</sub>, kernel, dense, dropout, log<sub>10</sub> lr, indeks batch].
Posisi di-decode menjadi hyperparameter: dimensi integer dibulatkan, learning rate = 10<sup>x<sub>6</sub></sup>, batch size = {pso['batch_choices']}[round(x<sub>7</sub>)].</p>
<table><tr><th>Dimensi</th><th>Batas bawah</th><th>Batas atas</th><th>Tipe</th></tr>{ss_rows}</table>
<p><b>pbest / gbest.</b> pbest<sub>i</sub> = posisi terbaik yang pernah dicapai partikel i; gbest = pbest terbaik seluruh swarm.
Fitness = Macro-F1 validation dari 1D-CNN yang dilatih pada train (maks. {P['eval_epochs']} epoch, EarlyStopping patience {P['eval_patience']}).
Konfigurasi yang sama tidak dilatih ulang (cache).</p>
<p><b>Update kecepatan–posisi.</b> v<sub>i</sub> ← w·v<sub>i</sub> + c<sub>1</sub>r<sub>1</sub>(pbest<sub>i</sub> − x<sub>i</sub>) + c<sub>2</sub>r<sub>2</sub>(gbest − x<sub>i</sub>);
x<sub>i</sub> ← x<sub>i</sub> + v<sub>i</sub>. Inertia w turun linear {P['w_max']} → {P['w_min']}, c<sub>1</sub> = c<sub>2</sub> = {P['c1']},
velocity clamp ±{P['v_max_frac']} × rentang dimensi, posisi di luar batas di-clip dan kecepatannya dipantulkan (×−0,5).</p>
<p><b>Stopping rule.</b> Berhenti saat {P['max_iter']} iterasi tercapai atau gbest tidak membaik (&gt;10<sup>−4</sup>) selama {P['patience']} iterasi berturut-turut.
<b>Anggaran evaluasi</b> maks. {P['n_particles']}×{P['max_iter']} = {P['n_particles']*P['max_iter']} evaluasi per run; 3 seed independen (42, 77, 123) per eksperimen.</p>

<h2>4. Hasil PSO</h2>
<table><tr><th>Eksperimen</th><th>Seed</th><th>gbest (val F1)</th><th>Iterasi</th><th>Model dilatih</th><th>Waktu (menit)</th><th>Hyperparameter gbest</th></tr>{pso_rows}</table>
<div class="fig">{img('reports/figures/pso_gbest_curves.png')}
<div class="cap">Gambar 1. Kurva gbest per seed (garis tegas) dan rata-rata fitness swarm per iterasi (titik-titik). gbest naik monoton dan swarm bergerak menuju area
fitness lebih tinggi, yang menunjukkan PSO benar-benar melakukan pencarian. Variasi antar seed cukup besar (std gbest {', '.join(f'{k} {v["stats"]["std"]:.3f}' for k, v in pso['experiments'].items())}), sehingga hasil tidak disimpulkan dari satu run.</div></div>
<p>Pola gbest: PSO+NN cenderung memilih model lebih lebar ({C['hparams']['filters_1']}/{C['hparams']['filters_2']} filter, kernel {C['hparams']['kernel_size']}, dense {C['hparams']['dense_units']}; {C['n_params']:,} parameter), sedangkan pada {D['n_sensors']} sensor GA,
gbest terbaik justru model kecil ({D['hparams']['filters_1']}/{D['hparams']['filters_2']} filter, kernel {D['hparams']['kernel_size']}, dense {D['hparams']['dense_units']}, batch {D['hparams']['batch_size']}, lr {D['hparams']['learning_rate']:.1e}; {D['n_params']:,} parameter).</p>

<h2>5. Training final dan perbandingan 4 eksperimen</h2>
<table><tr><th>Model</th><th>Sensor</th><th>Hyperparameter</th><th>Param</th><th>Val F1-macro</th><th>Test Acc</th><th>Test Prec-macro</th><th>Test Rec-macro</th><th>Test F1-macro</th><th>Test F1-weighted</th><th>Train (s)</th><th>Optimasi (menit)</th></tr>{m4}</table>
<div class="cap">Tabel 4 model: mean ± std dari 3 seed training. "Optimasi" = waktu pencarian GA/PSO (GA+PSO+NN = GA + PSO). Waktu pada CPU 4 core.</div>
<table><tr><th>Model</th><th>Seed 42 (val F1 / test F1 / test acc)</th><th>Seed 77</th><th>Seed 123</th><th>Checkpoint</th></tr>{seed_rows}</table>
<div class="fig">{img('reports/figures/comparison_4models.png', '78%')}<div class="cap">Gambar 2. Metrik test (mean ± std).</div></div>
<div class="fig">{img('reports/figures/training_curves_4models.png')}<div class="cap">Gambar 3. Training/validation curves (loss dan accuracy) checkpoint setiap model.</div></div>
<div class="fig">{img('reports/figures/confusion_matrices_test.png')}<div class="cap">Gambar 4. Confusion matrix test set untuk checkpoint tiap model.</div></div>

<h2>6. Analisis</h2>
<ul>
<li><b>PSO memberi kenaikan yang terbukti oleh data.</b> Dibanding baseline, PSO+NN menaikkan Macro-F1 test +{tf1(C)-tf1(A):.3f} dan GA+PSO+NN +{tf1(D)-tf1(A):.3f},
sekaligus menurunkan std akurasi (0,025 → 0,007), artinya model hasil tuning lebih stabil terhadap seed.</li>
<li><b>GA membantu, terutama bila digabung PSO.</b> GA+NN memangkas sensor 17 → {B['n_sensors']} dan menaikkan Macro-F1 test +{tf1(B)-tf1(A):.3f} dibanding baseline, tetapi std-nya masih besar ({B['summary']['test']['f1_macro']['std']:.3f}).
GA+PSO+NN mengungguli PSO+NN dengan input {100*(1-D['n_sensors']/17):.0f}% lebih sedikit dan model {C['n_params']/D['n_params']:.1f}× lebih kecil.</li>
<li><b>Integrasi GA+PSO adalah konfigurasi terbaik</b> pada semua metrik test (accuracy, precision, recall, F1 macro dan weighted). Biayanya waktu optimasi offline ±{D['optimization_time_sec']/60:.0f} menit; inference tetap ringan.</li>
<li><b>Kelas minoritas.</b> Healthy hanya 3 sampel di validation dan 4 di test. Satu sampel Healthy dapat menggeser Macro-F1 ≈ 0,1, sehingga std Macro-F1 tinggi.
Pada checkpoint GA+PSO+NN baris Healthy = {cmD[0]} ({cmD[0][0]}/4 benar) dan Critical {cmD[3][3]}/266 benar.
Accuracy tinggi didorong kelas Critical (80%), jadi kesimpulan diambil dari Macro-F1, Weighted-F1 dan confusion matrix secara bersamaan.</li>
<li><b>Catatan pemilihan checkpoint.</b> Checkpoint tiap model dipilih dari seed dengan Macro-F1 <i>validation</i> tertinggi (GA+PSO+NN: seed {D['checkpoint_seed']}),
tanpa melihat test agar tidak bias.</li>
</ul>

<h2>7. Keterbatasan dan rencana Minggu 15</h2>
<ul>
<li>Fitness GA/PSO memakai validation set yang kecil untuk kelas Healthy; alternatif: stratified k-fold pada train+val atau class weighting / oversampling (perlu diuji ulang pada keempat model agar tetap adil).</li>
<li>Minggu 15: Fuzzy Inference System (input: probabilitas kelas NN + indikator sensor, output: tingkat urgensi pemeliharaan Healthy – Minor Degradation – Maintenance Required – Critical),
integrasi pada tab Prediction, dan deployment Streamlit publik.</li>
</ul>

<h2>8. Artefak dan reproduksibilitas</h2>
<ul>
<li>Kode: <code>src/pso_optimizer.py</code> (PSO), <code>src/model_cnn.py</code> (1D-CNN), <code>src/inference.py</code> (pipeline inference), <code>run_w13_ga.py</code>,
<code>run_w14_pso.py</code>, <code>run_w14_experiments.py</code>, <code>run_w14_rerun_bd.py</code> (revisi B &amp; D dengan GA asli), <code>make_w14_figures.py</code>, <code>run_all_w14.sh</code>.</li>
<li>Checkpoint: <code>artifacts/models/A_baseline_1dcnn.keras</code>, <code>B_ga_1dcnn.keras</code>, <code>C_pso_1dcnn.keras</code>, <code>D_ga_pso_1dcnn.keras</code>;
preprocessing pipeline: <code>artifacts/scaler_17ch.pkl</code> + <code>artifacts/inference_pipeline.json</code> (urutan sensor, frekuensi, subset, hyperparameter). Semua model berhasil dimuat ulang dan dipakai di dashboard.</li>
<li>Log: <code>logs/w13_ga.log</code>, <code>logs/w14_pso.log</code>, <code>logs/w14_experiments.log</code>, <code>logs/w14_rerun_bd.log</code>; hasil GA ulang 1 Des disimpan sebagai arsip di <code>artifacts/ga_rerun_dec1/</code>; hasil mentah: <code>artifacts/w14_pso_results.json</code> (termasuk log tiap partikel), <code>artifacts/w14_comparison_results.json</code>.</li>
<li>Dashboard beta: tab PSO Optimization, Neural Network, Prediction/Simulation (beta, sampel test atau upload CSV 60×17) dan Model Comparison (<code>streamlit run app.py</code>).</li>
<li>Versi: TensorFlow 2.22.0, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, Streamlit 1.67.0 (<code>requirements.txt</code>). Seed: split 42; GA/PSO/training 42, 77, 123.</li>
</ul>
</body></html>"""
open("reports/W14_PSO_NN_Progress.html", "w").write(html)
js = """const { chromium } = require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage();
await p.goto('file://' + process.argv[2]);await p.pdf({path: process.argv[3], format:'A4', printBackground:true,
margin:{top:'14mm',bottom:'14mm',left:'12mm',right:'12mm'}});await b.close();})();"""
open("/tmp/claude-0/pdf.js", "w").write(js)
npm_root = subprocess.check_output(["npm", "root", "-g"]).decode().strip()
subprocess.check_call(["node", "/tmp/claude-0/pdf.js", os.path.abspath("reports/W14_PSO_NN_Progress.html"),
                       os.path.abspath("reports/W14_PSO_NN_Progress.pdf")], env={**os.environ, "NODE_PATH": npm_root})
print("ok")
