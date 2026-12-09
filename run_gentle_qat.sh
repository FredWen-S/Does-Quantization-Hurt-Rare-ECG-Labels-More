#!/usr/bin/env bash
# Gentler QAT sweep: std and bal at max lr 1e-4 on the three FP32 seeds, one run at a time.
set -u
cd "$(dirname "$0")"
for s in 0 1 2; do
  for loss in std bal; do
    out="runs/fp32_s${s}_cpu/qat/${loss}_w4a8_lr1e-4/metrics.json"
    if [ -f "$out" ]; then echo "skip s$s $loss (done)"; continue; fi
    .venv/Scripts/python.exe -u qat.py --run runs/fp32_s${s}_cpu --data ../data/processed \
      --loss $loss --lr 1e-4 --tag _lr1e-4 > qat_s${s}_${loss}_lr1e-4.log 2>&1 \
      || echo "FAILED s$s $loss"
    echo "$(date '+%F %T') finished s$s $loss"
  done
done
echo ALL DONE
