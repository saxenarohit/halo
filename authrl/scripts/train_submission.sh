#!/usr/bin/env bash
# Reproduce AuthRL v3.1 30-step environmental GRPO training (White Circle or matched State-Only control)
# inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 paired with a vLLM 0.32.0 rollout server.
#
# Prerequisites:
#   1. Run vLLM rollout server on a second H200 (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0):
#        vllm serve google/gemma-4-26B-A4B-it --port 8000 --dtype auto --moe-backend triton \
#          --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids \
#          --logprobs-mode processed_logprobs --enable-prefix-caching \
#          --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
#          --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja
#   2. For the White Circle arm (`wc`), export WHITECIRCLE_API_KEY in the environment.
#
# Usage:
#   bash authrl/scripts/train_submission.sh wc   # primary White Circle 5-policy arm
#   bash authrl/scripts/train_submission.sh so   # matched State-Only control arm
set -euo pipefail

ARM="${1:-wc}"
DATASET_REPO="${AUTHRL_DATASET_REPO:-rohitsaxena/authrl-dataset}"
ROLLOUT_URL="${ROLLOUT_SERVER_URL:-http://localhost:8000}"
TRAIN_SEED="${AUTHRL_TRAIN_SEED:-77}"
OUT_DIR="${AUTHRL_TRAIN_OUT:-/tmp/authrl_train_${ARM}}"

case "$ARM" in
  wc)
    CONFIG="authrl/configs/gemma4-26b-a4b-authrl-lora-grpo.yaml"
    ;;
  so)
    CONFIG="authrl/configs/gemma4-26b-a4b-authrl-lora-grpo-state-only.yaml"
    ;;
  *)
    echo "Usage: bash authrl/scripts/train_submission.sh [wc|so]" >&2
    exit 1
    ;;
esac

mkdir -p data/authrl "$OUT_DIR"
if [[ ! -f data/authrl/train.jsonl ]]; then
  echo "Downloading ${DATASET_REPO}:data/train.jsonl -> data/authrl/train.jsonl ..." >&2
  python3 -c "
import shutil
from huggingface_hub import hf_hub_download
src = hf_hub_download('${DATASET_REPO}', 'data/train.jsonl', repo_type='dataset')
shutil.copyfile(src, 'data/authrl/train.jsonl')
"
fi

echo "Waiting for vLLM rollout server at ${ROLLOUT_URL}/health ..." >&2
for i in $(seq 1 60); do
  if curl -sf "${ROLLOUT_URL}/health" >/dev/null 2>&1; then
    echo "Rollout server ready." >&2
    break
  fi
  sleep 5
done
curl -sf "${ROLLOUT_URL}/health" >/dev/null

export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
exec torchrun --nproc_per_node=1 authrl/train_env_grpo.py "$CONFIG" \
  --rollout_server_url="$ROLLOUT_URL" \
  --output_dir="$OUT_DIR" \
  --seed="$TRAIN_SEED" \
  --max_steps=30 \
  --save_steps=10 \
  --eval_steps=10 \
  --gradient_accumulation_steps=64 \
  --report_to=none
