#!/bin/bash
# Run on the login node, one at a time (tune and final both write reports/scores.csv):
#   bash submit.sh choice [model ...]      compare base models (candidates not measured yet, or those named)
#   bash submit.sh tune                    three settings, validation scores only
#   bash submit.sh bench                   generation speed, fp16 vs 4-bit (can run next to tune)
#   bash submit.sh final <lr> <epochs> <repetition_penalty>
#                                          e.g. bash submit.sh final 2e-4 2 1.0
set -eo pipefail
cd "$(dirname "$0")"
source ./config.sh
mkdir -p "$LOG_DIR" "$BASE/reports" "$BASE/preds"

OPTS=(--partition="$PARTITION" --gres="$GRES" --output="$LOG_DIR/%x_%j.out")

case "$1" in
    choice) shift; sbatch "${OPTS[@]}" --export=ALL,MODELS="$*" 01_choice.slurm ;;
    tune)   sbatch "${OPTS[@]}" 02_tune.slurm ;;
    bench)  sbatch "${OPTS[@]}" 04_bench.slurm ;;
    final)
        [ $# -eq 4 ] || { echo "usage: bash submit.sh final <lr> <epochs> <repetition_penalty>"; exit 1; }
        sbatch "${OPTS[@]}" --export=ALL,LR="$2",EPOCHS="$3",REP="$4" 03_final.slurm ;;
    *) echo "usage: bash submit.sh choice|tune|bench|final"; exit 1 ;;
esac
