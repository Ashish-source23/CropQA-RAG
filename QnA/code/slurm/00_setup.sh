#!/bin/bash
# Run once on the login node, which needs internet: bash 00_setup.sh
# Creates the Conda environment and downloads the models, so jobs can run offline.
# This uses no GPU. `bash 00_setup.sh download` keeps the existing environment and only downloads.
# All models are ungated, so no Hugging Face login is needed. Llama-3.2-3B comes from unsloth's copy of
# Meta's weights, because Meta's own repo needs an approved licence request (ours returned 403).
# Keep this list in step with CANDIDATES in modelc_choice.py.
set -eo pipefail
cd "$(dirname "$0")"
source ./config.sh

if [ "$1" != "download" ]; then
    conda create -y -n "$CONDA_ENV" python=3.12
fi
conda activate "$CONDA_ENV"
[ "$1" = "download" ] || pip install -q -r requirements.txt

python - <<'EOF'
from huggingface_hub import snapshot_download
for m in ['Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-3B-Instruct', 'unsloth/Llama-3.2-3B-Instruct',
          'ibm-granite/granite-3.1-2b-instruct', 'HuggingFaceTB/SmolLM2-1.7B-Instruct',
          'microsoft/Phi-3.5-mini-instruct',
          'roberta-large']:                # roberta-large is BERTScore in evaluate.py
    try:
        snapshot_download(m, ignore_patterns=['*.h5', '*.msgpack', '*.ot', '*.gguf', 'original/*'])
        print('ok     ', m)
    except Exception as e:
        print('SKIPPED', m, str(e)[:120])
EOF

python -c "import sklearn, torch; print('sklearn', sklearn.__version__, '| torch', torch.__version__)"
md5sum "$BASE/training_set_15000.csv"      # must be 057a4df57e526479d41c071d9ea4ac78
