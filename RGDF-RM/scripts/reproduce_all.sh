#!/usr/bin/env bash
# 10K-step RGDF--RM-only experimental 24-run sweep. Each training task uses one GPU.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -m rgdf_rm.cli prepare
python -m pytest -q tests
mkdir -p runs_10k
DEVICE="${DEVICE:-cuda:0}"
for CASE in CaseI B1 B2 B3; do
  for DIM in 20 100; do
    for SEED in 2101 2102 2103; do
      OUT="runs_10k/${CASE}_d${DIM}_seed${SEED}"
      if [[ -e "$OUT/COMPLETE_10K" ]]; then echo "SKIP $OUT"; continue; fi
      echo "RUN $CASE $DIM $SEED device=$DEVICE"
      python -m rgdf_rm.cli train --case "$CASE" --dim "$DIM" --seed "$SEED" --device "$DEVICE" --out "$OUT"
    done
  done
done
python scripts/summarize.py --runs runs_10k --out runs_10k/rgdf_rm_10k_summary.csv
