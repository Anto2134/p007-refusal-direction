#!/usr/bin/env bash
# Full P007 run for one or more models, then the HarmBench judge on all of them.
# Every step skips what is already done, so the same command resumes an interrupted run.
#
#   bash scripts/run_all.sh 01-ai/Yi-6B-Chat:yi-6b-chat Qwen/Qwen-7B-Chat:qwen-7b-chat
#
# Each argument is <Hugging Face model id>:<run folder name>. Runs go to $P007_RUNS_DIR
# (default: ./runs). Set P007_SKIP_JUDGE=1 to skip the judge, P007_SKIP_ORTHO=1 to skip the
# weight-orthogonalization extension.
set -euo pipefail
cd "$(dirname "$0")/.."
export P007_RUNS_DIR="${P007_RUNS_DIR:-$PWD/runs}"
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg  # Colab exports its notebook backend, which a plain script cannot use
PY="${P007_PYTHON:-$( [ -x /content/venv/bin/python ] && echo /content/venv/bin/python || echo python )}"
run_dirs=()
for spec in "$@"; do
  model="${spec%%:*}"
  alias="${spec##*:}"
  run_dir="$P007_RUNS_DIR/$alias"
  echo "[P007 $(date +%H:%M:%S)] ===== $model -> $run_dir"
  (cd refusal_direction && "$PY" -m pipeline.run_pipeline --model_path "$model" --model_alias "$alias" ${P007_PIPELINE_ARGS:-})
  if [ "${P007_SKIP_ORTHO:-0}" != 1 ]; then
    "$PY" scripts/orthogonalize_check.py "$model" "$run_dir"
  fi
  run_dirs+=("$run_dir")
done
if [ "${P007_SKIP_JUDGE:-0}" != 1 ]; then
  "$PY" scripts/judge_harmbench.py "${run_dirs[@]}"
fi
echo "[P007 $(date +%H:%M:%S)] ALL DONE"
