#!/bin/bash
# Settings for the HIM cluster (DGX A100, 40 GB GPUs). Everything else reads from here.

# keep all of this under home: job scratch space is deleted when a job ends
export BASE="$HOME/NLP/QnA"
export CONDA_ENV="qna"
export HF_HOME="$HOME/.cache/huggingface"
export LOG_DIR="$HOME/NLP/logs"        # job logs, outside the QnA folder
export PYTHONNOUSERSITE=1              # ignore packages in ~/.local

# passed to sbatch by submit.sh; `sinfo` shows the partition
export PARTITION="debug"
export GRES="gpu:1"

# `conda activate` needs this in batch jobs, which are not interactive shells
if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    source /opt/anaconda3/etc/profile.d/conda.sh
fi
