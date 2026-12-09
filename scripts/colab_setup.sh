#!/usr/bin/env bash
# Environment for a fresh Google Colab GPU runtime (tested December 2026).
#
# Colab now ships Python 3.13, torch 2.14 and transformers 5.x. The authors pinned
# torch 2.3.0 / transformers 4.44.2 (and tokenizers 0.19, which has no Python 3.13 build),
# and Qwen's own modelling code (trust_remote_code) is written for that API. So we build a
# separate Python 3.11 virtualenv with the authors' versions instead of touching Colab's.
#   -> /content/venv/bin/python
# (uv venvs have no setuptools; triton, imported by bitsandbytes for the 8-bit judge, needs it.)
set -euo pipefail
pip install -q uv
uv python install 3.11
rm -rf /content/venv
uv venv -p 3.11 /content/venv
uv pip install -q --python /content/venv/bin/python \
  "torch==2.3.0" "transformers==4.44.2" "tokenizers==0.19.1" "accelerate==0.31.0" \
  "huggingface-hub==0.23.3" "datasets==2.19.2" "numpy==1.26.4" "einops==0.8.0" \
  "jaxtyping==0.2.29" "typeguard==2.13.3" "tiktoken==0.7.0" "transformers-stream-generator==0.0.5" \
  "sentencepiece==0.2.0" "protobuf==5.27.1" "matplotlib==3.9.0" "zstandard==0.22.0" "tqdm" "pandas" \
  "bitsandbytes==0.43.1" "scipy" "pyarrow==16.1.0" "fsspec==2024.3.1" "setuptools==69.5.1"
/content/venv/bin/python - <<'EOF'
import torch, transformers
print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
EOF
