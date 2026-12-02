#!/usr/bin/env bash
# Urutan lengkap Minggu 14 (CPU 4 core). Subset sensor GA = hasil GA ASLI Minggu 13 (artifacts/w13_ga_results.json).
# GA TIDAK dijalankan ulang agar konsisten dengan laporan Minggu 13; hapus tanda # di bawah hanya bila ingin GA baru.
set -e
# python run_w13_ga.py
python run_w14_pso.py
python run_w14_experiments.py
python make_w14_figures.py
python make_w14_report.py
