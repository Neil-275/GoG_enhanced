#!/usr/bin/env bash
# Predict ablation agent runs on family and fb15k_237 (run 2026-11-29), one after another: the local GPU has
# 4 GB and holds one job at a time. Main-config flags otherwise; the `always` baseline is the main run 20261126.
#
#   bash scripts/predict_ablation/run_local.sh      # from the repo root (Git Bash on Windows)
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-C:/Users/MTBH/anaconda3/envs/hybkgqa/python.exe}
LOGDIR=results/predict_ablation_logs
mkdir -p "$LOGDIR"

run() {  # name dataset extra-flags...
  local name=$1 ds=$2; shift 2
  echo "[$(date '+%F %T')] START $name" | tee -a "$LOGDIR/summary.txt"
  "$PY" -m GoG.GoG --dataset "$ds" --representative_only --local_ppr "$@" > "$LOGDIR/$name.log" 2>&1
  echo "[$(date '+%F %T')] END $name exit=$?" | tee -a "$LOGDIR/summary.txt"
}

run family_trigger brink_dataset/family/test.tsv              --collect_predict --predict_mode trigger
run family_off     brink_dataset/family/test.tsv              --predict_mode off
run fb15k_trigger  brink_dataset/fb15k_237/private_id/test.tsv --collect_predict --predict_mode trigger
run fb15k_off      brink_dataset/fb15k_237/private_id/test.tsv --predict_mode off
echo "ALL DONE" | tee -a "$LOGDIR/summary.txt"
