# Dataset: Condition Monitoring of Hydraulic Systems (UCI ID 447)

Folder ini adalah tempat berkas mentah dataset. Berkas sensor (±75 MB) **tidak** disimpan di repo;
unduh dari UCI lalu ekstrak ke folder ini:

```
https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip
```

Dua berkas penjelasan resmi dari UCI ikut disimpan di sini apa adanya:

| Berkas | Isi |
|---|---|
| [`description.txt`](description.txt) | Ringkasan dataset: sumber, jumlah instans/atribut, daftar sensor, arti kolom `profile.txt` |
| [`documentation.txt`](documentation.txt) | Dokumentasi lengkap: riwayat pemakaian (paper), jumlah atribut per sensor, distribusi nilai tiap kondisi komponen |

Penjelasan di bawah merangkum kedua berkas tersebut dalam Bahasa Indonesia dan menambahkan cara kelompok kami
membentuk label kelas.

## 1. Ringkasan dataset

| Item | Nilai |
|---|---|
| Sumber | ZeMA gGmbH, Saarbrücken (Helwig, Pignanelli & Schütze, 2015); didonasikan ke UCI April 2018 |
| Objek | *Hydraulic test rig*: sirkuit kerja utama + sirkuit pendingin-filtrasi sekunder, terhubung lewat tangki oli |
| Instans | 2.205 siklus kerja; setiap siklus = beban konstan selama **60 detik** |
| Atribut | 43.680 per siklus = 7 × 6.000 (100 Hz) + 2 × 600 (10 Hz) + 8 × 60 (1 Hz) |
| Tipe | Multivariat, *time series*; target bisa klasifikasi atau regresi |
| Missing value | Tidak ada (dicek ulang pada W12: 0 di seluruh 17 berkas) |
| Format | Matriks teks dipisah tab: **baris = siklus**, **kolom = titik waktu dalam siklus** |

## 2. Atribut per sensor (17 kanal)

| No | Berkas | Besaran fisik | Satuan | Sampling | Kolom/siklus | Jenis |
|---|---|---|---|---|---|---|
| 1 | `PS1.txt` | Tekanan | bar | 100 Hz | 6.000 | fisik |
| 2 | `PS2.txt` | Tekanan | bar | 100 Hz | 6.000 | fisik |
| 3 | `PS3.txt` | Tekanan | bar | 100 Hz | 6.000 | fisik |
| 4 | `PS4.txt` | Tekanan | bar | 100 Hz | 6.000 | fisik |
| 5 | `PS5.txt` | Tekanan | bar | 100 Hz | 6.000 | fisik |
| 6 | `PS6.txt` | Tekanan | bar | 100 Hz | 6.000 | fisik |
| 7 | `EPS1.txt` | Daya motor | W | 100 Hz | 6.000 | fisik |
| 8 | `FS1.txt` | Laju aliran volume | L/min | 10 Hz | 600 | fisik |
| 9 | `FS2.txt` | Laju aliran volume | L/min | 10 Hz | 600 | fisik |
| 10 | `TS1.txt` | Temperatur | °C | 1 Hz | 60 | fisik |
| 11 | `TS2.txt` | Temperatur | °C | 1 Hz | 60 | fisik |
| 12 | `TS3.txt` | Temperatur | °C | 1 Hz | 60 | fisik |
| 13 | `TS4.txt` | Temperatur | °C | 1 Hz | 60 | fisik |
| 14 | `VS1.txt` | Getaran | mm/s | 1 Hz | 60 | fisik |
| 15 | `CE.txt` | Efisiensi pendinginan | % | 1 Hz | 60 | **virtual** |
| 16 | `CP.txt` | Daya pendinginan | kW | 1 Hz | 60 | **virtual** |
| 17 | `SE.txt` | Faktor efisiensi | % | 1 Hz | 60 | fisik |

Catatan: "virtual" (CE dan CP) berarti nilai dihitung dari sensor lain, bukan diukur langsung oleh sensor fisik.
Statistik tiap kanal setelah resampling 1 Hz (mean, std, min, max) ada di `artifacts/w12_eda_summary.json`.

Karena laju sampling berbeda, pada pipeline kami (`src/data_loader.py`) semua kanal dirata-ratakan per detik
sehingga tiap siklus menjadi matriks **60 × 17** (tensor seluruh data: 2205 × 60 × 17).

## 3. Kondisi komponen (`profile.txt`)

`profile.txt` punya 5 kolom, satu baris per siklus (urutan baris = nomor siklus, sama dengan berkas sensor).

| Kolom | Komponen | Nilai dan arti (dari `description.txt`) | Jumlah siklus (dari `documentation.txt`) |
|---|---|---|---|
| 1 | Cooler condition (%) | 100 = efisiensi penuh · 20 = efisiensi berkurang · 3 = mendekati gagal total | 741 · 732 · 732 |
| 2 | Valve condition (%) | 100 = switching optimal · 90 = sedikit lag · 80 = lag berat · 73 = mendekati gagal total | 1125 · 360 · 360 · 360 |
| 3 | Internal pump leakage | 0 = tidak bocor · 1 = bocor ringan · 2 = bocor berat | 1221 · 492 · 492 |
| 4 | Hydraulic accumulator (bar) | 130 = tekanan optimal · 115 = sedikit turun · 100 = turun signifikan · 90 = mendekati gagal total | 599 · 399 · 399 · 808 |
| 5 | Stable flag | 0 = kondisi stabil · 1 = kondisi statis mungkin belum tercapai | 1449 · 756 |

`documentation.txt` menegaskan bahwa kolom 1–4 menggambarkan proses degradasi yang berkelanjutan, **bukan kelas
bawaan**. UCI tidak menyediakan label "Healthy/Critical"; label itu kami bentuk sendiri (bagian 4).

## 4. Definisi 4 status kesehatan (label target kelompok 11)

Langkah 1 — setiap komponen diberi tingkat keparahan 0–3:

| Tingkat | Cooler | Valve | Pump leakage | Accumulator |
|---|---|---|---|---|
| 0 Normal | 100% | 100% | 0 | 130 bar |
| 1 Ringan | 20% | 90% | 1 | 115 bar |
| 2 Sedang | — | 80% | — | 100 bar |
| 3 Kritis | 3% | 73% | 2 | 90 bar |

Langkah 2 — status sistem = **tingkat keparahan komponen terburuk** pada siklus tersebut
(`y = max(cooler, valve, pump, accumulator)`):

| Kelas | Nama | Syarat | Arti operasional | Jumlah | % |
|---|---|---|---|---|---|
| 0 | **Healthy** | Keempat komponen pada kondisi normal (Cooler 100%, Valve 100%, Pump 0, Accumulator 130 bar) | Sistem layak operasi, tidak perlu tindakan | 21 | 0,95% |
| 1 | **Minor Degradation** | Komponen terburuk di tingkat 1 (Cooler 20% / Valve 90% / Pump 1 / Accumulator 115 bar), tidak ada yang lebih parah | Penurunan ringan; pantau dan jadwalkan inspeksi | 187 | 8,48% |
| 2 | **Maintenance Required** | Komponen terburuk di tingkat 2 (Valve 80% / Accumulator 100 bar) | Degradasi nyata; jadwalkan perawatan | 224 | 10,16% |
| 3 | **Critical** | Minimal satu komponen mendekati gagal total (Cooler 3% / Valve 73% / Pump 2 / Accumulator 90 bar) | Risiko gagal fungsi; hentikan dan perbaiki segera | 1.773 | 80,41% |

Pemetaan "Pump 2 → Kritis" dan "Cooler 3% → Kritis" mengikuti teks UCI: kebocoran berat dan cooler 3% sama-sama
dikategorikan mendekati kegagalan. Kelas Healthy sangat sedikit karena syaratnya ketat (keempat komponen harus
normal sekaligus), sedangkan Critical dominan karena cukup satu dari empat komponen berada di kondisi kritis.

Penyebab label Critical (hasil `run_w16_label_audit.py`): akumulator saja 553, cooler saja 416, pompa saja 186,
valve saja 120, sisanya kombinasi beberapa komponen.

## 5. Audit anomali "Critical = Healthy"

Skrip `run_w16_label_audit.py` (hasil: `artifacts/w16_label_audit.json`, gambar
`reports/figures/w16_label_audit.png`) memeriksa:

1. **Label vs `profile.txt`**: 0 siklus Healthy yang komponennya tidak normal, 0 siklus normal yang tidak berlabel
   Healthy, 0 siklus Critical tanpa komponen kritis. Pelabelan konsisten.
2. **Prediksi model D di seluruh 2.205 siklus**: hanya **1** siklus Critical yang diprediksi Healthy dan 0 kebalikannya,
   yaitu **siklus #0** (masuk test set). Siklus ini adalah siklus pertama eksperimen: cooler baru diset 3% dan
   `stable flag = 1`. Sinyalnya masih seperti kondisi sehat (CE 39,6% dan TS1 35,6 °C; rata-rata Healthy 47,5% dan
   35,9 °C; cooler 3% tunak 19,5% dan 56,2 °C). CE turun ke tingkat tunak dalam ±5 siklus.
   Ini anomali transien, bukan salah label.
3. **Tumpang tindih fisik**: 230 siklus Critical yang hanya disebabkan akumulator 90 bar (komponen lain normal)
   hampir identik dengan Healthy pada 16 dari 17 sensor; pembeda terbesar adalah PS4 (−1,69 std). Model D tetap
   mengklasifikasikan semuanya dengan benar pada val/test (45/45 dan 36/36).
4. **Stable flag**: 11 dari 21 siklus Healthy berflag 1 (belum tunak), namun semuanya tetap diprediksi Healthy oleh model D.

Tindak lanjut: label tidak diubah karena sesuai ground truth UCI. Metrik resmi tetap dilaporkan dengan siklus #0;
sebagai pembanding, test set tanpa siklus #0 memberi accuracy 0,9970 dan F1-macro 0,9917 (dengan siklus #0:
0,9940 dan 0,9635).

## Referensi

Helwig, N., Pignanelli, E., & Schütze, A. (2015). Condition monitoring of a complex hydraulic system using
multivariate statistics. *Proc. IEEE I2MTC 2015*, doi:10.1109/I2MTC.2015.7151267. Dataset: doi:10.24432/C5CW21.
