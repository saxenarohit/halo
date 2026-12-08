#!/usr/bin/env python3
"""Upload the local ``authrl`` package to a private HF Bucket and launch paired vLLM + Halo GRPO HF Jobs.

Usage:
    python3 authrl/scripts/run_hf_jobs.py \\
        --config authrl/configs/gemma4-26b-a4b-authrl-lora-grpo-state-only.yaml \\
        --run-name authrl-state-only-v1 \\
        --hub-model-id rohitsaxena/gemma4-26b-a4b-authrl-state-only \\
        --max-steps 40 --save-steps 10 --eval-steps 10 --timeout 2h
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, Volume, run_job

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL_ID = "google/gemma-4-26B-A4B-it"


def _resolve_secret(name: str) -> str | None:
    for env_file in (Path(".env"), Path("../.env")):
        if not env_file.is_file():
            continue
        for raw in env_file.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == name:
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return os.environ.get(name)


def _upload_bundle(api: HfApi, bucket_id: str, repo_root: Path) -> int:
    files: list[tuple[Path, str]] = []
    for p in sorted((repo_root / "authrl").rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        rel = p.relative_to(repo_root).as_posix()
        files.append((p, f"code/{rel}"))
    tmpl = repo_root / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
    if not tmpl.is_file():
        raise SystemExit(f"Missing required Gemma 4 template: {tmpl}")
    files.append((tmpl, "code/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"))
    api.batch_bucket_files(bucket_id, add=files)
    return len(files)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default="rohitsaxena/halo-runs")
    ap.add_argument("--config", required=True, help="Relative path under authrl/configs/...")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--network-group", default=None)
    ap.add_argument("--hub-model-id", default=None)
    ap.add_argument("--vllm-flavor", default="h200")
    ap.add_argument("--trainer-flavor", default="h200")
    ap.add_argument("--timeout", default="180m")
    ap.add_argument("--n-train-groups", type=int, default=200)
    ap.add_argument("--train-seed", type=int, default=1)
    ap.add_argument(
        "--dataset-file",
        default=None,
        help="Optional pre-generated JSONL dataset (e.g. LLM-diversified) to upload to the HF bucket instead of generating on the fly.",
    )
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--eval-steps", type=int, default=10)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=None)
    ap.add_argument("--with-whitecircle", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    hf_token = _resolve_secret("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN not found in .env or environment")

    wc_key = _resolve_secret("WHITECIRCLE_API_KEY") if a.with_whitecircle else None
    if a.with_whitecircle and not wc_key:
        raise SystemExit("--with-whitecircle requires WHITECIRCLE_API_KEY in .env or environment")

    api = HfApi(token=hf_token)
    bucket_name = a.bucket.split("/", 1)[1] if "/" in a.bucket else a.bucket
    namespace = a.bucket.split("/", 1)[0] if "/" in a.bucket else api.whoami()["name"]
    bucket_id = f"{namespace}/{bucket_name}"

    api.create_bucket(bucket_id, private=True, exist_ok=True)
    if a.hub_model_id:
        api.create_repo(a.hub_model_id, repo_type="model", private=True, exist_ok=True)

    repo_root = Path(".").resolve()
    if not (repo_root / "authrl").is_dir():
        raise SystemExit(f"Run from halo-private root; authrl/ not found in {repo_root}")

    n_files = _upload_bundle(api, bucket_id, repo_root)
    print(f"Uploaded {n_files} files (authrl/ + gemma4 template) -> hf://buckets/{bucket_id}/code/")

    if a.dataset_file:
        ds_local = Path(a.dataset_file).expanduser().resolve()
        if not ds_local.is_file():
            raise SystemExit(f"Dataset file not found: {ds_local}")
        ds_bucket_rel = f"datasets/{a.run_name}_train.jsonl"
        api.batch_bucket_files(bucket_id, add=[(ds_local, ds_bucket_rel)])
        print(f"Uploaded dataset {ds_local.name} -> hf://buckets/{bucket_id}/{ds_bucket_rel}")
        data_prep = f"cp /outputs/{ds_bucket_rel} /tmp/data/authrl/train.jsonl; "
    else:
        data_prep = (
            f"python -m authrl.scenarios --split train --n {a.n_train_groups} --seed {a.train_seed} "
            "--out /tmp/data/authrl/train.jsonl; "
        )

    net_group = a.network_group or a.run_name
    out_dir = f"/outputs/checkpoints/{a.run_name}"
    overrides = [
        f"--output_dir={out_dir}",
        f"--max_steps={a.max_steps}",
        f"--save_steps={a.save_steps}",
        f"--eval_steps={a.eval_steps}",
        "--report_to=none",
    ]
    if a.gradient_accumulation_steps is not None:
        overrides.append(f"--gradient_accumulation_steps={a.gradient_accumulation_steps}")
    if a.hub_model_id:
        overrides.extend(["--push_to_hub=true", f"--hub_model_id={a.hub_model_id}"])

    vllm_cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--moe-backend",
        "triton",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        "/outputs/code/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
    ]

    trainer_shell = (
        "set -euo pipefail; "
        "cd /workspace; "
        "export PYTHONPATH=/outputs/code:/workspace; "
        "mkdir -p /tmp/hf /tmp/data/authrl "
        f"{out_dir}; "
        f"{data_prep}"
        "ln -sfn /tmp/data /workspace/data; "
        'VLLM_URL="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"; '
        'echo "Waiting for vLLM rollout server at ${VLLM_URL}/health ..."; '
        'for i in $(seq 1 180); do '
        '  if curl -sf "${VLLM_URL}/health" >/dev/null 2>&1; then echo "vLLM ready after $((i*5))s"; break; fi; '
        "  sleep 5; "
        "done; "
        'curl -sf "${VLLM_URL}/health" >/dev/null; '
        f"torchrun --nproc_per_node=1 /outputs/code/authrl/train_env_grpo.py /outputs/code/{a.config} "
        '--rollout_server_url="${VLLM_URL}" '
        + " ".join(overrides)
    )

    if a.dry_run:
        print("DRY RUN — would launch:")
        print("  vLLM:", vllm_cmd)
        print("  Trainer:", trainer_shell)
        return

    vllm_job = run_job(
        image=VLLM_IMAGE,
        command=vllm_cmd,
        flavor=a.vllm_flavor,
        timeout=a.timeout,
        name=f"{a.run_name}-vllm",
        network_group=net_group,
        network_aliases=["vllm"],
        env={
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "NCCL_IB_DISABLE": "1",
            "NCCL_NET": "Socket",
            "NCCL_DEBUG": "WARN",
            "HF_HOME": "/tmp/hf",
        },
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=bucket_id, mount_path="/outputs", read_only=True)],
        token=hf_token,
    )
    print(f"Submitted vLLM job:    {vllm_job.id} ({vllm_job.url})")

    trainer_secrets = {"HF_TOKEN": hf_token}
    if wc_key:
        trainer_secrets["WHITECIRCLE_API_KEY"] = wc_key

    trainer_job = run_job(
        image=TRAINER_IMAGE,
        command=["bash", "-lc", trainer_shell],
        flavor=a.trainer_flavor,
        timeout=a.timeout,
        name=f"{a.run_name}-trainer",
        network_group=net_group,
        env={
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "NCCL_IB_DISABLE": "1",
            "NCCL_NET": "Socket",
            "NCCL_DEBUG": "WARN",
            "HF_HOME": "/tmp/hf",
            "TMPDIR": "/tmp",
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
        },
        secrets=trainer_secrets,
        volumes=[Volume(type="bucket", source=bucket_id, mount_path="/outputs")],
        token=hf_token,
    )
    print(f"Submitted Trainer job: {trainer_job.id} ({trainer_job.url})")


if __name__ == "__main__":
    main()
