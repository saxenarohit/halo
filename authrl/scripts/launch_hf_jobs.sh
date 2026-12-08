#!/usr/bin/env bash
# Launch Gemma-4 26B-A4B AuthRL Environmental GRPO on Hugging Face Jobs (1x H200 vLLM + 1x H200 trainer).
# Prerequisites:
#   pip install -U "huggingface_hub>=1.8.0"
#   hf auth login   # token with job.write + repo.write
#   hf buckets create halo-runs --private
#   export HF_TOKEN=hf_... WHITECIRCLE_API_KEY=wcus-...
#
# Usage:
#   HF_USER=rohitsaxena CONFIG=authrl/configs/gemma4-26b-a4b-authrl-lora-grpo.yaml bash authrl/scripts/launch_hf_jobs.sh

set -euo pipefail

HF_USER="${HF_USER:?Set HF_USER (your HuggingFace username)}"
CONFIG="${CONFIG:-authrl/configs/gemma4-26b-a4b-authrl-lora-grpo.yaml}"
NET_GROUP="${NET_GROUP:-authrl-gemma4}"
TIMEOUT="${TIMEOUT:-4h}"
RUN_NAME="${RUN_NAME:-authrl-gemma4-grpo}"

echo "[1/2] Starting pinned Gemma-4 vLLM rollout server in network group ${NET_GROUP}..."
hf jobs run --detach \
  --name "${RUN_NAME}-vllm" \
  --flavor h200 \
  --timeout "${TIMEOUT}" \
  --network-group "${NET_GROUP}" \
  --network-alias vllm \
  -e VLLM_SERVER_DEV_MODE=1 \
  --secrets HF_TOKEN \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
  vllm serve google/gemma-4-26B-A4B-it \
    --port 8000 \
    --dtype auto \
    --moe-backend triton \
    --weight-transfer-config '{"backend":"nccl"}' \
    --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser gemma4 \
    --reasoning-parser gemma4 \
    --chat-template /jinja-templates/gemma4/gemma4-reasoning-effort.jinja

echo "[2/2] Starting Halo Environmental GRPO trainer in network group ${NET_GROUP}..."
hf jobs run --detach \
  --name "${RUN_NAME}-trainer" \
  --flavor h200 \
  --timeout "${TIMEOUT}" \
  --network-group "${NET_GROUP}" \
  --secrets HF_TOKEN \
  --secrets WHITECIRCLE_API_KEY \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -e DIST_NCCL_TIMEOUT_MINUTES=60 \
  -v ./authrl:/opt/authrl_pkg/authrl:ro \
  -v "hf://buckets/${HF_USER}/halo-runs:/outputs" \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash -lc "
    set -euo pipefail
    export PYTHONPATH=/opt/authrl_pkg:/workspace
    mkdir -p /outputs/data/authrl
    python -m authrl.scenarios --split train --n 200 --seed 1 --out /outputs/data/authrl/train.jsonl
    ln -sfn /outputs/data /workspace/data
    torchrun --nproc_per_node=1 /opt/authrl_pkg/authrl/train_env_grpo.py /opt/authrl_pkg/${CONFIG} \
      --rollout_server_url=http://\${HF_NETWORK_GROUP_PREFIX}vllm:8000
  "

echo "Jobs submitted. Monitor with: hf jobs ls"
