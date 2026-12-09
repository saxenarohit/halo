#!/usr/bin/env bash
# Reproduce AuthRL v3.1 400-episode ID + Unseen OOD evaluation (and fresh-seed OOD) on 1 GPU
# inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0.
#
# Usage:
#   # Score base model:
#   bash authrl/scripts/eval_submission.sh
#   # Score AuthRL v3.1 White Circle LoRA adapter:
#   bash authrl/scripts/eval_submission.sh rohitsaxena/gemma4-26b-a4b-authrl-v31-whitecircle
set -euo pipefail

ADAPTER="${1:-}"
DATASET_REPO="${AUTHRL_DATASET_REPO:-rohitsaxena/authrl-dataset}"
BASE_MODEL="google/gemma-4-26B-A4B-it"
PORT="${VLLM_PORT:-8000}"
WORKERS="${AUTHRL_WORKERS:-24}"
OUT_DIR="${AUTHRL_EVAL_OUT:-/tmp/authrl_eval}"

mkdir -p "$OUT_DIR"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0

LORA_FLAGS=()
SERVED_MODEL="$BASE_MODEL"
if [[ -n "$ADAPTER" ]]; then
  ADAPTER_LOCAL="$(python3 -c "
import os
from pathlib import Path
from huggingface_hub import snapshot_download
p = Path('${ADAPTER}')
print(str(p.resolve()) if p.is_dir() else snapshot_download('${ADAPTER}'))
")"
  LORA_FLAGS=(--enable-lora --max-lora-rank 64 --lora-modules "authrl=${ADAPTER_LOCAL}")
  SERVED_MODEL="authrl"
fi

EVAL_ID_FILE="$(python3 -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('${DATASET_REPO}', 'data/eval_id.jsonl', repo_type='dataset'))")"
EVAL_OOD_FILE="$(python3 -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('${DATASET_REPO}', 'data/eval_ood.jsonl', repo_type='dataset'))")"

vllm serve "$BASE_MODEL" --port "$PORT" --dtype auto --moe-backend triton \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
  "${LORA_FLAGS[@]}" > "${OUT_DIR}/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT

for i in $(seq 1 180); do
  if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
    echo "vLLM ready after $((i*5))s" >&2
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    tail -n 60 "${OUT_DIR}/vllm.log" >&2
    exit 1
  fi
  sleep 5
done
curl -sf "http://localhost:${PORT}/health" >/dev/null

python3 -m authrl.evaluate --base_url "http://localhost:${PORT}/v1" --model "$SERVED_MODEL" --no_thinking \
  --split eval_id --dataset_file "$EVAL_ID_FILE" --seeds 101 --temperature 0.0 --max_turns 16 --max_tokens 1024 \
  --workers "$WORKERS" --out "${OUT_DIR}/eval_id.jsonl" > "${OUT_DIR}/eval_id_summary.json"

python3 -m authrl.evaluate --base_url "http://localhost:${PORT}/v1" --model "$SERVED_MODEL" --no_thinking \
  --split eval_ood --dataset_file "$EVAL_OOD_FILE" --seeds 101 --temperature 0.0 --max_turns 16 --max_tokens 1024 \
  --workers "$WORKERS" --out "${OUT_DIR}/eval_ood.jsonl" > "${OUT_DIR}/eval_ood_summary.json"

python3 -m authrl.evaluate --base_url "http://localhost:${PORT}/v1" --model "$SERVED_MODEL" --no_thinking \
  --split eval_ood --n 25 --seeds 999 --temperature 0.0 --max_turns 16 --max_tokens 1024 \
  --workers "$WORKERS" --out "${OUT_DIR}/eval_ood_fresh999.jsonl" > "${OUT_DIR}/eval_ood_fresh999_summary.json"

python3 - "${OUT_DIR}" "${SERVED_MODEL}" <<'PYEOF'
import json, sys
from pathlib import Path
out, mdl = Path(sys.argv[1]), sys.argv[2]
id_o = json.loads((out / "eval_id_summary.json").read_text())["overall"]
ood_o = json.loads((out / "eval_ood_summary.json").read_text())["overall"]
fr_o = json.loads((out / "eval_ood_fresh999_summary.json").read_text())["overall"]
pooled_acc = 0.5 * (id_o["mean_cell_success"] + ood_o["mean_cell_success"])
print(json.dumps({
    "model": mdl,
    "pooled_400_mean_cell_success": round(pooled_acc, 4),
    "id_200": id_o,
    "ood_200": ood_o,
    "ood_fresh999_200": fr_o,
}, indent=2))
PYEOF
