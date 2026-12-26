#!/bin/bash
#SBATCH --job-name=qna_choice
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00

set -eo pipefail
source "$SLURM_SUBMIT_DIR/config.sh"
conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi || echo "nvidia-smi could not run; continuing"

cd "$BASE/code"
# MODELS (set by submit.sh) reruns only those models; empty = every candidate not measured yet
python modelc_choice.py --base "$BASE" ${MODELS:+--models $MODELS}
