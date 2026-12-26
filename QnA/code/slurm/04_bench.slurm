#!/bin/bash
#SBATCH --job-name=qna_bench
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00

# Generation speed: fp16 (LoRA merged) at batch 16 vs 4-bit at batch 32, base model, 64 validation questions.
set -eo pipefail
source "$SLURM_SUBMIT_DIR/config.sh"
conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi || echo "nvidia-smi could not run; continuing"

cd "$BASE/code"
python modelc_bench.py --base "$BASE"
