#!/usr/bin/env bash
# Reproduce every table and figure.  Usage: bash run_all.sh   (about 2 minutes)
set -euo pipefail
cd "$(dirname "$0")"
[ -f data/kaunas_hourly_2015_2024.csv ] || python fetch_data.py
cd src
for s in step1_exploration step2_interpolation step3_fourier step4_pca step5_prediction step6_poisson make_gantt; do
  echo "== $s"; python $s.py > ../results/log_$s.txt
done
echo "Done. Figures: results/figures, tables: results/tables"
