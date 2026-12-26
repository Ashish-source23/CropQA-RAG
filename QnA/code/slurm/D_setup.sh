#!/bin/bash
# Model D one-time setup. Run on the LOGIN node (it has internet; compute nodes do not):
#   cd <QnA folder>/code/slurm && bash D_setup.sh
# Creates a separate conda env "qna" with the versions Model C used (member3_handover.md, section 3),
# so your own "pro" env is not touched. Skips the env step if "qna" already exists.
set -eo pipefail
BASE=${BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}   # the QnA folder this script sits in
echo "QnA folder: $BASE"
export PYTHONNOUSERSITE=1   # ignore packages in ~/.local
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx qna; then
  conda create -y -n qna python=3.12
fi
conda activate qna
echo "python: $(which python)"
python -m pip install -q torch==2.5.1 transformers==4.46.3 peft==0.13.2 bitsandbytes==0.44.1 accelerate==1.1.1 \
  scikit-learn==1.6.1 rouge_score==0.1.2 sacrebleu==2.4.3 bert_score==0.3.13 huggingface_hub==0.26.5 \
  sentence-transformers==3.3.1 pandas numpy
python -c "import sklearn; v=sklearn.__version__; assert v.startswith(('1.5','1.6')), v"

# models the jobs load offline: base LLM, retriever encoder, BERTScore model
python - <<'PY'
from huggingface_hub import snapshot_download
for m in ['HuggingFaceTB/SmolLM2-1.7B-Instruct', 'BAAI/bge-small-en-v1.5', 'roberta-large']:
    print('downloaded', m, '->', snapshot_download(m))
PY

# Windows line endings break bash and python on the cluster
sed -i 's/\r$//' "$BASE"/code/*.py "$BASE"/code/slurm/*.sh "$BASE"/code/slurm/*.slurm
# SLURM opens the log file before the job starts, so the log folder must exist before sbatch
mkdir -p "$BASE/code/slurm/slurm_logs" "$BASE/preds" "$BASE/reports" "$BASE/checkpoints/D"

for f in training_set_15000.csv unseen_set_1000.csv splits/train_ids.csv splits/test_ids.csv \
         splits/split_info.json code/retriever.py code/retriever_choice.json code/evaluate.py \
         code/modelc_utils.py code/modeld_utils.py code/modeld_train.py code/modeld_generate.py; do
  [ -f "$BASE/$f" ] && echo "ok       $f" || echo "MISSING  $f"
done
echo "time limit of each partition:"; sinfo -o "%P %l" || true
