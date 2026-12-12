# TUBES KB 2026 — Kelompok 11 — Minggu 15 (Fuzzy Inference, Integrasi & Deployment)

Intelligent Hydraulic Predictive Maintenance — UCI ID 447 (Condition Monitoring of Hydraulic Systems).
Pipeline: resampling 1 Hz (60×17) → StandardScaler (fit train) → GA seleksi sensor → PSO tuning 1D-CNN → 1D-CNN → Fuzzy Inference System (keputusan pemeliharaan).

**Dashboard online:** https://kecerdasan-buatan-k11.streamlit.app/

## Struktur
```
app.py                     Dashboard Streamlit (8 tab lengkap: Overview ... Fuzzy Inference, Prediction NN+Fuzzy, Model Comparison + ablation)
run_w12_baseline.py        Minggu 12 asli: EDA + split + baseline 1D-CNN 17 sensor -> artifacts/w12_baseline_results.json
run_w12_eda_summary.py     Membuat artifacts/w12_eda_summary.json (EDA, tanpa training)
run_w13_ga.py              GA 3 seed -> artifacts/w13_ga_results.json
run_w14_pso.py             PSO 3 seed untuk PSO+NN (17 sensor) & GA+PSO+NN (subset GA) -> artifacts/w14_pso_results.json
run_w14_experiments.py     Training final 4 model × 3 seed, simpan checkpoint & pipeline inference
make_w14_figures.py        Gambar laporan + reports/w14_tabel_4_model.csv
run_w14_rerun_bd.py        Revisi 2 Des: PSO GA+PSO+NN + training ulang B & D dengan subset GA asli W13 (A & C tetap)
run_all_w14.sh             Menjalankan semuanya berurutan (tanpa GA ulang)
run_w15_fuzzy.py           W15: validasi FIS, uji konsistensi rule, skenario ekstrem, stress test, ablation -> artifacts/w15_fuzzy_results.json
make_w15_report.py         W15: reports/W15_Full_System_Draft.pdf + Draft_Laporan_Akhir_Kelompok11.pdf
src/
  data_loader.py           Load 17 sensor + profile.txt, resampling 1 Hz, label 4 kelas
  preprocessing.py         Split stratified 70/15/15 (seed 42) + scaler fit train
  model_cnn.py             1D-CNN + training/evaluasi (hyperparameter dapat diatur)
  ga_selector.py           GA biner 17-bit
  pso_optimizer.py         PSO (particle, bounds, pbest, gbest, velocity-position update, stopping rule)
  inference.py             HydraulicPredictor: raw 60×17 -> scaler -> subset -> model -> probabilitas
  fuzzy_system.py          FIS Mamdani (severity, confidence NN, efficiency SE -> skor kondisi 0-100), 36 rule, centroid
  pipeline_utils.py        Load + cache npz + split
artifacts/
  models/A_baseline_1dcnn.keras, B_ga_1dcnn.keras, C_pso_1dcnn.keras, D_ga_pso_1dcnn.keras
  scaler_17ch.pkl, inference_pipeline.json, demo_test_samples.npz
  baseline_1dcnn.keras, scaler_w12.pkl, w12_baseline_results.json   (hasil asli Minggu 12)
  ga_1dcnn_w13.keras                                              (model GA+1D-CNN asli Minggu 13, 8 sensor)
  w13_ga_results.json, w14_pso_results.json, w14_comparison_results.json, w12_eda_summary.json
reports/  figures/ (termasuk w12_report_figures.png, w13_report_figures.png), w14_tabel_4_model.csv (PDF laporan ada di Google Drive)
logs/     Log lengkap GA, PSO, eksperimen
```

## Minggu 15 — Fuzzy Inference System (Model E = GA + PSO + NN + Fuzzy)
- Input FIS: *severity* = Σ pₖ·k/3 dari probabilitas 1D-CNN, *confidence* = max pₖ, *efficiency* = rata-rata sensor SE (%).
- Output: skor kondisi 0–100 → Healthy / Minor Degradation / Maintenance Required / Critical + rekomendasi tindakan.
- 36 rule (lengkap 4×3×3, tanpa konflik, monoton), AND=min, agregasi=max, defuzzifikasi centroid; implementasi NumPy murni.
- Pipeline end-to-end: CSV 60×17 → scaler → subset GA → 1D-CNN D → FIS → keputusan (tab *Prediction / Simulation*).
- Hasil (`artifacts/w15_fuzzy_results.json`, `logs/w15_fuzzy.log`): pada test keputusan E = D (akurasi 0,994, F1-macro 0,9635);
  fuzzy menambah interpretabilitas & kehati-hatian, bukan akurasi. Stress test noise menunjukkan NN overconfident (keterbatasan, rencana W16).

## Revisi 2 Des 2026
Model B (GA+NN) dan D (GA+PSO+NN) dilatih ulang memakai subset sensor GA **asli Minggu 13** (8 sensor: PS1, PS3, PS5, FS1, FS2, VS1, CE, SE),
menggantikan hasil GA ulang 1 Des (7 sensor: PS1, PS5, FS2, TS1, TS4, CE, SE) yang kini diarsipkan di `artifacts/ga_rerun_dec1/`.
Model A dan C tidak bergantung pada GA sehingga tidak berubah.

## Revisi laporan akhir (Des 2026)

- `data/raw/README.md` + `description.txt` + `documentation.txt`: penjelasan dataset, atribut per sensor, kolom `profile.txt`,
  definisi 4 status kesehatan dan distribusinya.
- `run_w16_label_audit.py` → `artifacts/w16_label_audit.json`, `reports/figures/w16_label_audit.png`: cek anomali
  *Critical = Healthy* (hasil: label konsisten; 1 anomali transien, siklus #0).
- `make_w16_figures.py` → `reports/figures/w16_ablation_chart.png`, `reports/figures/w16_class_distribution.png`.
- Dashboard: tab Dataset Explorer menampilkan atribut sensor, definisi kelas, dan audit label; tab Model Comparison
  menampilkan grafik ablation. Tangkapan layar ada di `reports/figures/streamlit/`.

## Deploy ke Streamlit Community Cloud (demo UAS)
1. Buka https://share.streamlit.io lalu masuk dengan akun GitHub yang punya akses ke repo ini.
2. Klik **Create app** → **Deploy a public app from GitHub**.
3. Isi: Repository = repo ini, Branch = `main`, Main file path = `app.py`.
4. Buka **Advanced settings**, pilih Python **3.13** (versi yang sudah diuji), lalu **Deploy**.
5. Build pertama ±5–10 menit (instal TensorFlow). Setelah jalan, salin URL `*.streamlit.app` untuk laporan dan demo.

Catatan:
- Repo privat tetap bisa di-deploy; Streamlit akan meminta izin akses repo privat saat login.
- Dashboard hanya butuh isi `artifacts/` (model .keras, scaler, JSON hasil, `demo_test_samples.npz`), tidak butuh dataset.
- Setiap `git push` ke `main` otomatis memperbarui app.
- App yang tidak dibuka beberapa hari akan "tidur"; buka URL dan klik tombol bangunkan sebelum demo.

## Pembagian penyimpanan
- **GitHub (repo ini):** kode, model, artefak hasil, gambar, log.
- **Google Drive kelompok:** dataset mentah UCI dan laporan PDF/DOCX (diabaikan lewat `.gitignore`).

## Cara menjalankan (lokal)
1. Unduh dataset: https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems
   lalu ekstrak semua `*.txt` ke `data/raw/` (PS1..PS6, EPS1, FS1, FS2, TS1..TS4, VS1, CE, CP, SE, profile.txt).
   Dataset tidak disertakan di repo (±75 MB).
2. `pip install -r requirements.txt`
3. Optimasi & training (offline, CPU 4 core ±2 jam total): `bash run_all_w14.sh`
   Fuzzy & laporan W15 (±1 menit): `python run_w15_fuzzy.py && python make_w15_report.py`
4. Dashboard: `streamlit run app.py` (hanya inference; model dimuat dari `artifacts/`).

Dashboard tidak memerlukan `data/raw` karena memakai artefak + `demo_test_samples.npz`.

## Integritas eksperimen
- Split tetap (seed 42) untuk semua eksperimen; scaler hanya di-fit pada train.
- Fitness GA dan PSO dihitung pada **validation set**; test set hanya dipakai di `run_w14_experiments.py` untuk evaluasi akhir.
- GA dan PSO dijalankan 3 seed (42, 77, 123); training final 3 seed → mean ± std.
- Checkpoint dipilih berdasarkan Macro-F1 validation, bukan test.
