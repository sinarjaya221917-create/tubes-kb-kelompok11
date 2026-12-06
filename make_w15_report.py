"""Membangun reports/W15_Full_System_Draft.pdf dan reports/Draft_Laporan_Akhir_Kelompok11.pdf (HTML -> PDF via Playwright).

Jalankan setelah run_w15_fuzzy.py. URL dashboard diambil dari env STREAMLIT_URL (atau placeholder).
"""
import base64
import json
import os
import subprocess
import tempfile

os.chdir(os.path.dirname(os.path.abspath(__file__)))
URL = os.environ.get("STREAMLIT_URL", "https://kecerdasan-buatan-k11.streamlit.app/")
REPO = "https://github.com/sinarjaya221917-create/tubes-kb-kelompok11"
fz = json.load(open("artifacts/w15_fuzzy_results.json"))
cmp_ = json.load(open("artifacts/w14_comparison_results.json"))
ga = json.load(open("artifacts/w13_ga_results.json"))
pso = json.load(open("artifacts/w14_pso_results.json"))
eda = json.load(open("artifacts/w12_eda_summary.json"))


def img(p, w="100%"):
    if not os.path.exists(p):
        return f"<p><i>(gambar {p} belum ada)</i></p>"
    b = base64.b64encode(open(p, "rb").read()).decode()
    return f'<img src="data:image/png;base64,{b}" style="width:{w}">'


def ms(d, k):
    return f"{d[k]['mean']:.4f} ± {d[k]['std']:.4f}"


def mf_rows(spec):
    return "".join(f"<tr><td>{t}</td><td>{'Segitiga' if s['type'] == 'tri' else 'Trapesium'}</td>"
                   f"<td>({', '.join(str(v) for v in s['params'])})</td></tr>" for t, s in spec["terms"].items())


var_tables = ""
for k, v in list(fz["variables"].items()) + [("output", fz["output"])]:
    var_tables += (f"<h3>{'Output' if k == 'output' else 'Input'}: {v['label']} — universe [{v['universe'][0]}, {v['universe'][1]}]</h3>"
                   f"<table><tr><th>Term linguistik</th><th>Tipe</th><th>Parameter</th></tr>{mf_rows(v)}</table>")

short = {"Healthy": "H", "Minor Degradation": "MD", "Maintenance Required": "MR", "Critical": "C"}
rule_rows = ""
for sev in ["Low", "Medium", "High", "VeryHigh"]:
    for conf in ["Low", "Medium", "High"]:
        cells = [r["then"] for r in fz["rules"] if r["severity"] == sev and r["confidence"] == conf]
        rule_rows += f"<tr><td>{sev}</td><td>{conf}</td>" + "".join(f"<td class='c{short[c]}'>{c}</td>" for c in cells) + "</tr>"

rc = fz["rule_check"]
abl_rows = ""
for r in fz["ablation"]:
    t, v = r["test"], r["val"]
    bold = " style='font-weight:bold'" if r["code"] == "E" else ""
    abl_rows += (f"<tr{bold}><td>{r['code']}</td><td>{r['system']}</td><td>{r['n_sensors']}</td><td>{r['decision_layer']}</td>"
                 f"<td>{v['f1_macro']:.4f}</td><td>{t['accuracy']:.4f}</td><td>{t['f1_macro']:.4f}</td><td>{t['f1_weighted']:.4f}</td>"
                 f"<td>{t['recall_critical']:.4f}</td><td>{t['under_alarm_rate']:.4f}</td><td>{t['over_alarm_rate']:.4f}</td></tr>")

stress_rows = "".join(
    f"<tr><td>{s['noise_std_factor']}</td><td>{s['mean_confidence']:.3f}</td>"
    f"<td>{s['D_argmax']['accuracy']:.4f}</td><td>{s['E_fuzzy']['accuracy']:.4f}</td>"
    f"<td>{s['D_argmax']['f1_macro']:.4f}</td><td>{s['E_fuzzy']['f1_macro']:.4f}</td>"
    f"<td>{s['D_argmax']['under_alarm_rate']:.4f}</td><td>{s['E_fuzzy']['under_alarm_rate']:.4f}</td></tr>"
    for s in fz["noise_stress_test"])

scen_rows = "".join(f"<tr><td>{s['scenario']}</td><td>{s['severity']}</td><td>{s['confidence']}</td><td>{s['efficiency_SE']}</td>"
                    f"<td>{s['score']}</td><td>{s['decision']}</td><td>R{s['top_rule']}</td></tr>" for s in fz["extreme_scenarios"])

ex_html = ""
for e in fz["examples_test"]:
    mu = e["membership"]
    fired = "; ".join(f"R{r['rule']} ({r['severity']}, {r['confidence']}, {r['efficiency']} → {r['then']}) α={r['strength']}"
                      for r in e["fired_rules"][:3])
    ex_html += (f"<tr><td>#{e['cycle_id']}<br>{e['true']}</td><td>[{', '.join(f'{p:.3f}' for p in e['nn_proba'])}]</td>"
                f"<td>S={e['inputs']['severity']:.3f}<br>C={e['inputs']['confidence']:.3f}<br>SE={e['inputs']['efficiency']:.2f}</td>"
                f"<td>S: {', '.join(f'{k}={v}' for k, v in mu['severity'].items() if v > 0)}<br>"
                f"C: {', '.join(f'{k}={v}' for k, v in mu['confidence'].items() if v > 0)}<br>"
                f"SE: {', '.join(f'{k}={v}' for k, v in mu['efficiency'].items() if v > 0)}</td>"
                f"<td>{fired}</td><td>{e['score']}</td><td><b>{e['decision']}</b></td></tr>")

dv = fz["nn_vs_fuzzy_disagreements_val"]
dv_txt = "; ".join(f"siklus #{d['cycle_id']} (aktual {d['true']}, NN {d['nn']} dengan p={d['nn_proba']}, fuzzy {d['fuzzy']}, skor {d['score']})"
                   for d in dv) or "tidak ada"
dt_n = len(fz["nn_vs_fuzzy_disagreements_test"])
sc_cls = "; ".join(f"{k}: rata-rata {v['mean']} (rentang {v['min']}–{v['max']})" for k, v in fz["test_score_by_true_class"].items())

E = [r for r in fz["ablation"] if r["code"] == "E"][0]
D = [r for r in fz["ablation"] if r["code"] == "D"][0]

CSS = """<style>
@page { size: A4; margin: 15mm 13mm; }
body { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 9.4pt; line-height: 1.45; color:#111; }
h1 { font-size: 15pt; margin: 0 0 4px; } h2 { font-size: 11.5pt; margin: 15px 0 6px; border-bottom: 1px solid #bbb; padding-bottom:2px }
h3 { font-size: 9.8pt; margin: 9px 0 3px; }
table { border-collapse: collapse; width: 100%; margin: 5px 0 8px; font-size: 8pt; page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 2px 5px; text-align: left; vertical-align: top; } th { background: #eef1f5; }
.cap { font-size: 8pt; color:#444; margin: 2px 0 10px; } .box { background:#f4f7fb; border-left: 3px solid #2563eb; padding:6px 9px; margin:8px 0; }
.warn { background:#fff7ed; border-left: 3px solid #d97706; padding:6px 9px; margin:8px 0; }
code { font-size: 8.2pt; background:#f2f2f2; padding: 0 3px; } .fig { page-break-inside: avoid; } .pb { page-break-before: always; }
td.cH { background:#d1fae5 } td.cMD { background:#dbeafe } td.cMR { background:#fef3c7 } td.cC { background:#fee2e2 }
</style>"""

HEADER = """<div>Kelompok 11 · Intelligent Hydraulic Predictive Maintenance · UCI ID 447 · Kecerdasan Buatan TE2514031 · Gasal 2026/2027</div>
<div>Frisca Aulia Wibisono (04231035) · Rendy Muslim Arifin (04231077) · Alfandi Dino Adhanul (04241008) · Muhammad Afdil Nurrahman (04231050)</div>"""

LINKS = f"""<table><tr><th>Dashboard Streamlit (publik)</th><td>{URL}</td></tr>
<tr><th>Repository</th><td>{REPO} (publik; tag <code>W15</code>)</td></tr>
<tr><th>Menjalankan lokal</th><td><code>pip install -r requirements.txt</code> → <code>streamlit run app.py</code></td></tr></table>"""

FIS_DESIGN = f"""
<h2>Desain Fuzzy Inference System</h2>
<p>FIS bertipe <b>Mamdani</b> diletakkan setelah 1D-CNN terbaik (D: GA+PSO+NN, 8 sensor). Tujuannya bukan menaikkan akurasi, tetapi
mengubah probabilitas NN menjadi <b>keputusan pemeliharaan yang dapat dijelaskan</b> sesuai spesifikasi Kelompok 11:
<i>Healthy – Minor Degradation – Maintenance Required – Critical</i>, beserta skor 0–100 dan rekomendasi tindakan.</p>
<table><tr><th>Variabel</th><th>Sumber</th><th>Definisi</th><th>Alasan</th></tr>
<tr><td>Severity S ∈ [0,1]</td><td>1D-CNN</td><td>S = Σ<sub>k</sub> p<sub>k</sub>·k / 3, k = 0 (Healthy) … 3 (Critical)</td><td>Ringkasan ordinal tingkat kerusakan; memakai seluruh distribusi probabilitas, bukan hanya argmax.</td></tr>
<tr><td>Confidence C ∈ [0.25,1]</td><td>1D-CNN</td><td>C = max<sub>k</sub> p<sub>k</sub></td><td>Prediksi ragu diarahkan ke inspeksi manual (prinsip kehati-hatian).</td></tr>
<tr><td>Efficiency SE (%) ∈ [20,70]</td><td>Sensor fisik SE</td><td>Rata-rata Efficiency Factor selama siklus (nilai mentah)</td><td>Bukti fisik independen dari NN. Pada train, SE &lt; 40% hanya muncul pada kelas Critical (kegagalan cooler).</td></tr>
<tr><td>Output: skor kondisi ∈ [0,100]</td><td>FIS</td><td>Centroid himpunan teragregasi</td><td>Label = term output dengan μ terbesar pada skor centroid.</td></tr></table>
<p>Operator: AND = min, implikasi = min (clipping), agregasi = max, defuzzifikasi = centroid (resolusi 501 titik).
Implementasi murni NumPy di <code>src/fuzzy_system.py</code> (tanpa scikit-fuzzy) agar mudah diaudit dan ringan di Streamlit Cloud.
Rule base dan membership dirancang berdasarkan pengetahuan domain + distribusi train, dan dikunci <b>sebelum</b> evaluasi test.</p>

<h2>Membership functions</h2>
<div class="fig">{img('reports/figures/w15_membership_functions.png')}</div>
<p class="cap">Gambar 1. Membership function tiga input dan output. Fungsi yang bertetangga berpotongan pada μ = 0,5 sehingga setiap nilai di universe tercakup (cakupan minimum = {min(rc['min_coverage_per_variable'].values()):.2f}).</p>
{var_tables}

<h2>Rule base (36 aturan)</h2>
<p>Aturan dibentuk dari tiga prinsip yang dapat dijelaskan: (1) <b>dasar</b> — severity Low/Medium/High/VeryHigh → Healthy/Minor/Maintenance/Critical;
(2) <b>kehati-hatian</b> — confidence Low → minimal Minor Degradation (perlu inspeksi manual);
(3) <b>bukti fisik</b> — SE Low dan NN tidak yakin penuh → naik satu tingkat; SE Medium + confidence Low → naik satu tingkat.
Bila NN sangat yakin (confidence High), keputusan mengikuti severity.</p>
<table><tr><th>Severity</th><th>Confidence</th><th>SE = Low</th><th>SE = Medium</th><th>SE = High</th></tr>{rule_rows}</table>
<p class="cap">Tabel rule (IF severity AND confidence AND efficiency THEN kondisi). Nomor rule pada dashboard mengikuti urutan baris × kolom tabel ini (R1 = Low, Low, Low).</p>

<h3>Uji konsistensi rule</h3>
<table><tr><th>Uji</th><th>Hasil</th></tr>
<tr><td>Kelengkapan (4 × 3 × 3 kombinasi antecedent)</td><td>{rc['n_rules']} rule, lengkap = {rc['complete']}</td></tr>
<tr><td>Rule konflik (antecedent sama, consequent beda)</td><td>{rc['conflicting_rules']}</td></tr>
<tr><td>Monoton terhadap severity (tabel rule)</td><td>{rc['monotone_in_severity']}</td></tr>
<tr><td>Monoton terhadap efficiency (SE naik tidak menaikkan keparahan)</td><td>{rc['monotone_in_efficiency']}</td></tr>
<tr><td>Monoton numerik skor vs severity (grid 41 × 4 confidence × 4 SE)</td><td>Penurunan maks {rc['numeric_monotonicity']['max_score_drop_when_severity_increases']} poin
(toleransi {rc['numeric_monotonicity']['tolerance']}) → lulus = {rc['numeric_monotonicity']['pass']}. Penurunan kecil ini adalah efek centroid Mamdani di sekitar himpunan yang tersaturasi, bukan rule yang bertentangan.</td></tr>
<tr><td>Cakupan minimum μ tiap variabel</td><td>{', '.join(f'{k} = {v:.2f}' for k, v in rc['min_coverage_per_variable'].items())}</td></tr></table>
<div class="fig">{img('reports/figures/w15_control_surface.png')}</div>
<p class="cap">Gambar 2. Permukaan kontrol FIS (skor kondisi) untuk tiga nilai SE. Skor naik seiring severity; SE rendah dan confidence rendah menggeser keputusan ke arah lebih berat.</p>
"""

EXAMPLES = f"""
<h2>Contoh inferensi end-to-end (test set)</h2>
<p>Pipeline: CSV/raw 60 × 17 (1 Hz) → <code>scaler_17ch.pkl</code> → subset 8 sensor GA → 1D-CNN D → (S, C, SE) → fuzzifikasi → 36 rule → agregasi → centroid → keputusan.</p>
<table><tr><th>Siklus / aktual</th><th>Probabilitas NN [H, MD, MR, C]</th><th>Input FIS</th><th>Fuzzifikasi (μ &gt; 0)</th><th>3 rule terkuat (α)</th><th>Skor</th><th>Keputusan</th></tr>{ex_html}</table>
<p class="cap">Contoh baris 2: S = 0,396 adalah Medium (0,81) dan High (0,19) → R18 (→ Minor) dengan α = 0,81 dan R27 (→ Maintenance) dengan α = 0,19; centroid 43,1 → Minor Degradation.</p>

<h2>Skenario ekstrem dan interpretasi</h2>
<table><tr><th>Skenario</th><th>S</th><th>C</th><th>SE (%)</th><th>Skor</th><th>Keputusan</th><th>Rule dominan</th></tr>{scen_rows}</table>
<p>Semua skenario menghasilkan keputusan yang masuk akal: NN yakin Healthy/Critical diikuti apa adanya; NN ragu diarahkan minimal ke inspeksi;
NN ragu dengan SE rendah dinaikkan ke batas Minor/Maintenance (skor ±50); batas bawah semua input (NN menyebut Healthy tetapi tidak yakin dan SE sangat rendah)
menjadi Maintenance Required — perilaku konservatif yang diinginkan untuk pemeliharaan.</p>
"""

VALIDATION = f"""
<h2>Validasi keputusan dan tabel ablation</h2>
<p>Keputusan fuzzy dibandingkan dengan kondisi aktual (label kelas). Metrik tambahan untuk keselamatan:
<b>under-alarm</b> = keputusan lebih ringan dari kondisi aktual (berbahaya), <b>over-alarm</b> = lebih berat (konservatif, biaya inspeksi).
Nilai A–D = checkpoint terbaik masing-masing model (bukan mean 3 seed di laporan W14). Varian E1–E3 mematikan sebagian input FIS.</p>
<table><tr><th>Kode</th><th>Sistem</th><th>Sensor</th><th>Decision layer</th><th>Val F1-macro</th><th>Test Acc</th><th>Test F1-macro</th><th>Test F1-w</th><th>Recall Critical</th><th>Under-alarm</th><th>Over-alarm</th></tr>{abl_rows}</table>
<div class="fig">{img('reports/figures/w15_confusion_D_vs_E.png', '80%')}</div>
<p class="cap">Gambar 3. Confusion matrix test: D (argmax) vs E (fuzzy).</p>
<ul>
<li><b>Test:</b> E identik dengan D (akurasi {E['test']['accuracy']:.4f}, F1-macro {E['test']['f1_macro']:.4f}); jumlah siklus test di mana keputusan fuzzy ≠ argmax NN = {dt_n}.
Ini wajar karena model D sangat yakin (rata-rata confidence test {fz['noise_stress_test'][0]['mean_confidence']:.3f}).</li>
<li><b>Validation:</b> satu perbedaan — {dv_txt}. NN memberi probabilitas Healthy 0,502 vs Minor 0,498 (koin dilempar); FIS memilih Minor Degradation
(inspeksi). Ini over-alarm yang disengaja, tetapi karena Healthy hanya 3 sampel di validation, F1-macro val turun {D['val']['f1_macro']:.4f} → {E['val']['f1_macro']:.4f}.</li>
<li>Skor fuzzy test per kelas aktual: {sc_cls}. Skor memisahkan kelas secara berurutan sehingga dapat dipakai sebagai indikator prioritas.</li>
<li>FIS di atas Baseline (A+F) tidak memperbaiki A: fuzzy tidak dapat mengoreksi prediksi NN yang salah tetapi yakin. Kualitas keputusan tetap bergantung pada GA+PSO+NN.</li>
</ul>
<div class="fig">{img('reports/figures/w15_score_distribution.png', '70%')}</div>
<p class="cap">Gambar 4. Distribusi skor kondisi fuzzy pada test set per kelas aktual (skala log).</p>

<h3>Stress test: noise Gaussian pada sinyal sensor (test set)</h3>
<p>Noise N(0, (λ·σ<sub>train</sub>)²) ditambahkan ke setiap channel dan langkah waktu, lalu seluruh pipeline dijalankan ulang.</p>
<table><tr><th>λ</th><th>Confidence rata-rata</th><th>Acc D</th><th>Acc E</th><th>F1-macro D</th><th>F1-macro E</th><th>Under-alarm D</th><th>Under-alarm E</th></tr>{stress_rows}</table>
<div class="warn"><b>Temuan penting (keterbatasan):</b> 1D-CNN sangat sensitif terhadap noise (akurasi turun tajam mulai λ = 0,1–0,25) namun tetap
<b>overconfident</b> (confidence rata-rata tetap &gt; 0,93). Karena input confidence tetap tinggi, FIS tidak dapat mendeteksi kondisi ini; pada noise tinggi E sedikit
lebih banyak under-alarm daripada D karena severity berbasis nilai harapan "merata-ratakan" probabilitas bimodal (mis. Healthy vs Critical).
Rencana W16: kalibrasi probabilitas (temperature scaling pada validation), augmentasi noise saat training, dan input FIS tambahan berbasis P(Critical) atau indikator drift sensor.</div>
"""

w15 = f"""<!doctype html><html><head><meta charset="utf-8">{CSS}</head><body>
<h1>W15 Full System Draft — Fuzzy Inference, Integrasi dan Public Deployment</h1>
{HEADER}
<div class="box"><b>Ringkasan.</b> Sistem final <b>E = GA + PSO + 1D-CNN + Fuzzy</b> sudah terintegrasi end-to-end: input baru (sampel, simulasi manual, atau CSV 60 × 17)
→ preprocessing → 1D-CNN (8 sensor GA, hyperparameter PSO) → FIS Mamdani 36 rule → keputusan pemeliharaan + skor 0–100 + rekomendasi tindakan.
Rule base lengkap, tanpa konflik, dan monoton. Pada test set keputusan E sama dengan D (akurasi {E['test']['accuracy']:.4f}, F1-macro {E['test']['f1_macro']:.4f},
recall Critical {E['test']['recall_critical']:.4f}); nilai tambah fuzzy adalah interpretabilitas dan kehati-hatian saat NN ragu, bukan akurasi.
Dashboard 8 halaman sudah lengkap dan di-deploy publik.</div>
{LINKS}
{FIS_DESIGN}
{EXAMPLES}
{VALIDATION}
<h2>Integrasi dan deployment</h2>
<ul>
<li><b>Kode pipeline inference:</b> <code>src/inference.py</code> (preprocessing + NN), <code>src/fuzzy_system.py</code> (FIS), <code>run_w15_fuzzy.py</code> (validasi + ablation + gambar), <code>make_w15_report.py</code>.</li>
<li><b>Artefak:</b> <code>artifacts/models/*.keras</code>, <code>scaler_17ch.pkl</code>, <code>inference_pipeline.json</code>, <code>w15_fuzzy_results.json</code>, <code>demo_test_samples.npz</code>; log <code>logs/w15_fuzzy.log</code>.</li>
<li><b>Dashboard:</b> tab Fuzzy Inference (membership interaktif, rule base, uji konsistensi, simulator rule aktif + centroid) dan Prediction/Simulation
(sampel test, simulasi manual ±30% level sensor, upload CSV → prediksi NN → keputusan fuzzy → rekomendasi). Model Comparison menampilkan tabel ablation E.</li>
<li><b>QA:</b> semua tab dijalankan otomatis (Streamlit AppTest + Playwright) tanpa exception, termasuk upload CSV dan slider simulasi; screenshot pada Lampiran.</li>
<li><b>Keamanan repo:</b> tidak ada token/secret; <code>.streamlit/secrets.toml</code> dan dataset mentah diabaikan via <code>.gitignore</code>.</li>
</ul>
<h2>Skenario demo UAS (5 menit live)</h2>
<ol>
<li><b>Overview</b> (30 dtk): problem, dataset UCI 447, diagram pipeline GA → PSO → 1D-CNN → Fuzzy.</li>
<li><b>Dataset Explorer → GA → PSO</b> (1 mnt): distribusi kelas tidak seimbang; 8 sensor terpilih GA; kurva gbest PSO.</li>
<li><b>Model Comparison</b> (1 mnt): tabel A–D (mean ± std) dan ablation E; tekankan GA+PSO+NN terbaik dan fuzzy tidak diklaim menaikkan akurasi.</li>
<li><b>Prediction</b> (1,5 mnt): (a) sampel Critical → NN Critical, fuzzy Critical, rekomendasi hentikan sistem; (b) sampel Healthy;
(c) upload CSV contoh; (d) simulasi manual: turunkan SE/CE ±20% dan tunjukkan perubahan probabilitas, skor dan rule aktif.</li>
<li><b>Fuzzy Inference</b> (1 mnt): geser slider confidence ke 0,5 dan SE ke 35% → keputusan naik ke Maintenance; jelaskan rule dan centroid.</li>
<li>Cadangan offline: <code>streamlit run app.py</code> di laptop (tanpa dataset; hanya <code>artifacts/</code>).</li>
</ol>
<h2 class="pb">Lampiran — screenshot uji fungsi</h2>
<p class="cap">Diambil otomatis dari dashboard yang berjalan (Playwright, 1400 px).</p>
{img('reports/figures/w15_screens/tab6.png', '92%')}<p class="cap">Tab 6 Fuzzy Inference.</p>
{img('reports/figures/w15_screens/tab7.png', '92%')}<p class="cap">Tab 7 Prediction — sampel test Critical → NN Critical → fuzzy Critical.</p>
{img('reports/figures/w15_screens/tab7_csv_upload.png', '92%')}<p class="cap">Tab 7 Prediction — upload CSV.</p>
{img('reports/figures/w15_screens/tab8.png', '92%')}<p class="cap">Tab 8 Model Comparison.</p>
{img('reports/figures/w15_screens/tab1.png', '92%')}<p class="cap">Tab 1 Overview dengan diagram sistem.</p>
</body></html>"""

# ---------------- Draft laporan akhir ----------------
A, B, C, Dm = [cmp_["models"][k] for k in ["Baseline NN", "GA+NN", "PSO+NN", "GA+PSO+NN"]]
m4 = ""
for n, m in cmp_["models"].items():
    hp, t = m["hparams"], m["summary"]["test"]
    m4 += (f"<tr><td><b>{m['code']}</b> {n}</td><td>{m['n_sensors']}</td>"
           f"<td>{hp['filters_1']}/{hp['filters_2']}, k={hp['kernel_size']}, d={hp['dense_units']}, drop={hp['dropout_rate']}, "
           f"lr={hp['learning_rate']:.1e}, bs={hp['batch_size']}</td><td>{m['n_params']:,}</td>"
           f"<td>{ms(m['summary']['val'], 'f1_macro')}</td><td>{ms(t, 'accuracy')}</td><td><b>{ms(t, 'f1_macro')}</b></td>"
           f"<td>{m['train_time_sec']['mean']:.1f}</td><td>{m['optimization_time_sec'] / 60:.1f}</td></tr>")
cd = eda["class_distribution"]
P = pso["pso_params"]
G = ga["ga_params"]

draft = f"""<!doctype html><html><head><meta charset="utf-8">{CSS}</head><body>
<h1>DRAFT Laporan Akhir — Intelligent Hydraulic Predictive Maintenance dengan GA, PSO, 1D-CNN dan Fuzzy Logic</h1>
{HEADER}
<p><i>Draft Minggu 15 — akan difinalkan menjadi FINAL_Laporan_Tubes_KB_Kelas_Kelompok11.pdf pada Minggu 16.</i></p>
{LINKS}
<h2>Abstrak</h2>
<p>Degradasi komponen sistem hidrolik (cooler, valve, pompa internal, akumulator) perlu dideteksi sebelum menyebabkan kegagalan. Kami membangun sistem AI hibrida
pada dataset UCI Condition Monitoring of Hydraulic Systems (ID 447): Genetic Algorithm memilih 8 dari 17 channel sensor, Particle Swarm Optimization menala
7 hyperparameter 1D-CNN, 1D-CNN mengklasifikasi kondisi sistem ke 4 kelas, dan Fuzzy Inference System Mamdani mengubah probabilitas NN serta sensor efisiensi
menjadi keputusan pemeliharaan yang dapat dijelaskan. Model GA+PSO+NN mencapai F1-macro test {ms(Dm['summary']['test'], 'f1_macro')} (3 seed) dibanding Baseline
{ms(A['summary']['test'], 'f1_macro')}. Sistem final di-deploy sebagai dashboard Streamlit publik.</p>

<h2>1. Pendahuluan</h2>
<p><b>Masalah:</b> sistem hidrolik industri memiliki banyak sensor berfrekuensi tinggi; degradasi komponen sering tidak terlihat hingga gagal total.
<b>Tujuan:</b> (1) memprediksi kondisi sistem dari satu siklus kerja 60 detik; (2) mengurangi jumlah sensor tanpa menurunkan performa (GA);
(3) menala arsitektur NN secara otomatis (PSO); (4) memberi keputusan pemeliharaan yang interpretable (Fuzzy); (5) menyajikan sistem dalam dashboard online.</p>

<h2>2. Data dan preprocessing</h2>
<p>Dataset UCI 447: {eda['n_samples']} siklus, 17 sensor (PS1–6 dan EPS1 100 Hz, FS1–2 10 Hz, TS1–4, VS1, CE, CP, SE 1 Hz), tanpa missing value.
Semua sensor di-resample ke 1 Hz (rata-rata per detik) → tensor (2205, 60, 17). Target = kondisi komponen terburuk dari profile.txt →
4 kelas: {', '.join(f'{k} ({v})' for k, v in cd.items())}. Data sangat tidak seimbang (Healthy &lt; 1%), sehingga metrik utama = F1-macro.
Split stratified 70/15/15 seed 42 (1543/331/331); StandardScaler per channel di-fit hanya pada train.</p>

<h2>3. Metode</h2>
<h3>3.1 Genetic Algorithm — seleksi sensor</h3>
<p>Kromosom biner 17-bit; populasi {G['pop_size']}, {G['max_generations']} generasi, seleksi {G['selection']}, crossover {G['crossover']}, mutasi {G['mutation']},
elitism {G['elitism']}; fitness = {G['fitness']} (validation). 3 seed {G['seeds']}. Terpilih: <b>{', '.join(ga['selected_sensors'])}</b>.</p>
<h3>3.2 PSO — optimasi hyperparameter</h3>
<p>Partikel 7 dimensi (filters_1, filters_2, kernel, dense units, dropout, log<sub>10</sub> lr, batch size); {P['n_particles']} partikel, maks {P['max_iter']} iterasi,
inertia {P['w_max']} → {P['w_min']}, c1 = {P['c1']}, c2 = {P['c2']}, velocity clamp {P['v_max_frac']}, berhenti bila gbest stagnan {P['patience']} iterasi; fitness = F1-macro validation; 3 seed.</p>
<h3>3.3 1D-CNN</h3>
<p>Conv1D → BatchNorm → MaxPool → Conv1D → BatchNorm → GlobalAvgPool → Dense → Dropout → Softmax(4); Adam; EarlyStopping val_loss patience 10; maks 60 epoch.</p>
<h3>3.4 Fuzzy Inference System</h3>
<p>Mamdani, 3 input (severity, confidence NN, efficiency SE), 1 output skor kondisi 0–100, 36 rule, centroid. Detail pada Bab 5.</p>

<h2>4. Hasil eksperimen pembanding (A–D)</h2>
<table><tr><th>Model</th><th>Sensor</th><th>Hyperparameter</th><th>Param</th><th>Val F1-macro</th><th>Test Acc</th><th>Test F1-macro</th><th>Train (s)</th><th>Optimasi (mnt)</th></tr>{m4}</table>
<p class="cap">Mean ± std dari 3 seed training (42, 77, 123), protokol identik.</p>
<div class="fig">{img('reports/figures/comparison_4models.png', '85%')}</div>
<div class="fig">{img('reports/figures/confusion_matrices_test.png', '95%')}</div>
<p>GA mengurangi sensor 17 → 8 sekaligus menaikkan F1-macro; PSO menaikkan F1-macro pada 17 sensor; kombinasi GA+PSO memberi hasil terbaik dan variansi antar seed terkecil.</p>

<h2>5. Fuzzy decision layer (Model E)</h2>
{FIS_DESIGN.replace('<h2>', '<h3>').replace('</h2>', '</h3>')}
{EXAMPLES.replace('<h2>', '<h3>').replace('</h2>', '</h3>')}
{VALIDATION.replace('<h2>Validasi keputusan dan tabel ablation</h2>', '<h3>Validasi keputusan dan tabel ablation</h3>')}

<h2>6. Dashboard dan deployment</h2>
<p>Dashboard Streamlit 8 halaman (Overview, Dataset Explorer, GA, PSO, Neural Network, Fuzzy Inference, Prediction/Simulation, Model Comparison) hanya melakukan
inference dari artefak; optimasi dijalankan offline. Deploy: Streamlit Community Cloud dari repo publik, Python 3.13, <code>requirements.txt</code> dengan versi terkunci.</p>

<h2>7. Keterbatasan dan rencana</h2>
<ul>
<li>Kelas Healthy sangat sedikit (3 val, 4 test) sehingga F1-macro sensitif terhadap satu sampel.</li>
<li>1D-CNN overconfident pada data ber-noise; perlu kalibrasi, augmentasi, dan indikator drift sebagai input fuzzy.</li>
<li>Rule base dirancang pakar (tanpa tuning otomatis); penyetelan MF dengan GA/PSO pada validation dapat dicoba tanpa menyentuh test.</li>
</ul>

<h2>8. Kesimpulan</h2>
<p>Hubungan Problem → Data → Optimization → Learning → Decision → Deployment terbukti: GA memilih sensor yang relevan, PSO menala 1D-CNN, model GA+PSO+NN
memberi performa terbaik dan paling stabil, dan FIS menghasilkan keputusan pemeliharaan yang konsisten, dapat dijelaskan, dan tersedia online.</p>

<h2>9. Pembagian peran</h2>
<table><tr><th>Anggota</th><th>Peran utama</th></tr>
<tr><td>Frisca Aulia Wibisono (04231035)</td><td>Data pipeline, EDA &amp; dokumentasi</td></tr>
<tr><td>Rendy Muslim Arifin (04231077)</td><td>Arsitektur 1D-CNN &amp; evaluasi</td></tr>
<tr><td>Alfandi Dino Adhanul (04241008)</td><td>Optimasi GA &amp; PSO</td></tr>
<tr><td>Muhammad Afdil Nurrahman (04231050)</td><td>Fuzzy Inference &amp; Streamlit</td></tr></table>
<p class="cap">Bukti kontribusi (commit, form kontribusi) dilampirkan pada laporan final Minggu 16.</p>

<h2>10. Reproduksibilitas</h2>
<p><code>bash run_all_w14.sh</code> (PSO + training 4 model; GA memakai hasil W13), <code>python run_w15_fuzzy.py</code>, <code>python make_w15_report.py</code>,
<code>streamlit run app.py</code>. Seed: split 42; GA/PSO/training 42, 77, 123. Versi library dikunci di <code>requirements.txt</code>.</p>
</body></html>"""

os.makedirs("reports", exist_ok=True)
js = """const { chromium } = require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage();
await p.goto('file://' + process.argv[2]);await p.pdf({path: process.argv[3], format:'A4', printBackground:true,
margin:{top:'13mm',bottom:'13mm',left:'11mm',right:'11mm'}});await b.close();})();"""
tmp = tempfile.mkdtemp()
open(os.path.join(tmp, "pdf.js"), "w").write(js)
npm_root = subprocess.check_output(["npm", "root", "-g"]).decode().strip()
for name, html in [("W15_Full_System_Draft", w15), ("Draft_Laporan_Akhir_Kelompok11", draft)]:
    hp = os.path.join(tmp, name + ".html")
    open(hp, "w").write(html)
    subprocess.check_call(["node", os.path.join(tmp, "pdf.js"), hp, os.path.abspath(f"reports/{name}.pdf")],
                          env={**os.environ, "NODE_PATH": npm_root})
    print("ok", name)
