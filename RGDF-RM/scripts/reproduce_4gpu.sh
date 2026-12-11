#!/usr/bin/env bash
# Optional four-GPU 10K-step RGDF--RM experiment; one process per specified GPU.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -m rgdf_rm.cli prepare
python -m pytest -q tests
IFS=, read -r -a GPU_LIST <<< "${GPUS:-0,1,2,3}"
[[ ${#GPU_LIST[@]} -ge 1 ]] || { echo 'No GPU configured' >&2; exit 2; }
mkdir -p runs_10k logs_10k
index=0; PIDS=();FAIL=0
for CASE in CaseI B1 B2 B3; do
 for DIM in 20 100; do
  for SEED in 2101 2102 2103; do
   OUT="runs_10k/${CASE}_d${DIM}_seed${SEED}"
   if [[ -e "$OUT/COMPLETE_10K" ]]; then echo "SKIP $OUT"; continue; fi
   GPU="${GPU_LIST[$((index % ${#GPU_LIST[@]}))]}"
   index=$((index+1))
   echo "START $CASE $DIM $SEED on GPU=$GPU"
   CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m rgdf_rm.cli train --case "$CASE" --dim "$DIM" --seed "$SEED" --device cuda:0 --out "$OUT" \
     >"logs_10k/${CASE}_d${DIM}_seed${SEED}.log" 2>&1 &
   PIDS+=("$!")
   if [[ ${#PIDS[@]} -ge ${#GPU_LIST[@]} ]]; then
    for PID in "${PIDS[@]}"; do wait "$PID" || FAIL=1; done
    PIDS=()
    [[ "$FAIL" -eq 0 ]] || { echo 'At least one worker failed; check logs' >&2; exit 1; }
   fi
  done
 done
done
for PID in "${PIDS[@]}"; do wait "$PID" || FAIL=1; done
[[ "$FAIL" -eq 0 ]] || exit 1
python scripts/summarize.py --runs runs_10k --out runs_10k/rgdf_rm_10k_summary.csv
