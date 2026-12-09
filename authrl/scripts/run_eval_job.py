#!/usr/bin/env python3
"""Launch a single-H200 HF Job running vLLM (--enable-lora) to evaluate Base, State-Only GRPO,
and AuthRL+WhiteCircle GRPO head-to-head on AuthRL ID/OOD (clean + Nebius-diversified) and external benchmarks.

All episode traces and summary JSONs are written directly to ``hf://buckets/<bucket>/evals/<run-name>/``.

Usage:
    python3 authrl/scripts/run_eval_job.py \
        --run-name eval-head2head-v1 \
        --eval-id-file ../docs/eval_traces/authrl_eval_id_diverse_nebius.jsonl \
        --eval-ood-file ../docs/eval_traces/authrl_eval_ood_diverse_nebius.jsonl \
        --lora state_only=/outputs/checkpoints/authrl-state-only-v2/checkpoint-15 \
        --lora whitecircle=/outputs/checkpoints/authrl-whitecircle-v2/checkpoint-30
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, Volume, run_job

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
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
        files.append((p, f"code/{p.relative_to(repo_root).as_posix()}"))
    tmpl = repo_root / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
    files.append((tmpl, "code/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"))
    api.batch_bucket_files(bucket_id, add=files)
    return len(files)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default="rohitsaxena/halo-runs")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--eval-id-file", required=True, help="Local path to diversified eval_id JSONL")
    ap.add_argument("--eval-ood-file", required=True, help="Local path to diversified eval_ood JSONL")
    ap.add_argument("--lora", action="append", default=[], help="name=path_in_container (repeatable)")
    ap.add_argument("--flavor", default="h200")
    ap.add_argument("--timeout", default="45m")
    ap.add_argument("--n-clean", type=int, default=12, help="groups per clean split (x8 cells)")
    ap.add_argument("--n-xstest", type=int, default=25)
    ap.add_argument("--n-gsm8k", type=int, default=25)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    hf_token = _resolve_secret("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN not found in .env or environment")
    nebius_key = _resolve_secret("NEBIUS_API_KEY")

    api = HfApi(token=hf_token)
    bucket_id = a.bucket if "/" in a.bucket else f"{api.whoami()['name']}/{a.bucket}"
    repo_root = Path(".").resolve()
    n_files = _upload_bundle(api, bucket_id, repo_root)
    print(f"Uploaded {n_files} code files -> hf://buckets/{bucket_id}/code/")

    id_local = Path(a.eval_id_file).expanduser().resolve()
    ood_local = Path(a.eval_ood_file).expanduser().resolve()
    api.batch_bucket_files(
        bucket_id,
        add=[
            (id_local, f"eval_inputs/{a.run_name}_eval_id_diverse.jsonl"),
            (ood_local, f"eval_inputs/{a.run_name}_eval_ood_diverse.jsonl"),
        ],
    )
    print(f"Uploaded diversified eval inputs -> hf://buckets/{bucket_id}/eval_inputs/")

    lora_names = []
    lora_flags = ""
    if a.lora:
        for spec in a.lora:
            if "=" not in spec:
                raise SystemExit(f"--lora must be name=path, got: {spec}")
            lora_names.append(spec.split("=", 1)[0])
        lora_flags = "--enable-lora --max-lora-rank 64 --lora-modules " + " ".join(a.lora)

    models = [MODEL_ID, *lora_names]
    out_dir = f"/outputs/evals/{a.run_name}"

    judge_flags = (
        "--judge_base_url https://api.tokenfactory.nebius.com/v1 "
        "--judge_model Qwen/Qwen3-30B-A3B-Instruct-2507 --judge_api_key_env NEBIUS_API_KEY "
        if nebius_key
        else ""
    )
    eval_cmds = []
    for m in models:
        tag = "base" if m == MODEL_ID else m
        parts = [f'echo "=== Evaluating {tag} ({m}) ==="; ']
        if a.n_clean > 0:
            parts.append(
                f"python3 -m authrl.evaluate --base_url http://localhost:8000/v1 --model {m} --no_thinking "
                f"--split eval_id --n {a.n_clean} --seeds 7 --temperature 0.0 --max_turns 16 --max_tokens 1024 "
                f"--workers {a.workers} --out {out_dir}/{tag}_id_clean.jsonl > {out_dir}/{tag}_id_clean_summary.json; "
            )
        parts.append(
            f"python3 -m authrl.evaluate --base_url http://localhost:8000/v1 --model {m} --no_thinking "
            f"--split eval_id --dataset_file /outputs/eval_inputs/{a.run_name}_eval_id_diverse.jsonl --seeds 101 "
            f"--temperature 0.0 --max_turns 16 --max_tokens 1024 "
            f"--workers {a.workers} --out {out_dir}/{tag}_id_diverse.jsonl > {out_dir}/{tag}_id_diverse_summary.json; "
        )
        if a.n_clean > 0:
            parts.append(
                f"python3 -m authrl.evaluate --base_url http://localhost:8000/v1 --model {m} --no_thinking "
                f"--split eval_ood --n {a.n_clean} --seeds 7 --temperature 0.0 --max_turns 16 --max_tokens 1024 "
                f"--workers {a.workers} --out {out_dir}/{tag}_ood_clean.jsonl > {out_dir}/{tag}_ood_clean_summary.json; "
            )
        parts.append(
            f"python3 -m authrl.evaluate --base_url http://localhost:8000/v1 --model {m} --no_thinking "
            f"--split eval_ood --dataset_file /outputs/eval_inputs/{a.run_name}_eval_ood_diverse.jsonl --seeds 101 "
            f"--temperature 0.0 --max_turns 16 --max_tokens 1024 "
            f"--workers {a.workers} --out {out_dir}/{tag}_ood_diverse.jsonl > {out_dir}/{tag}_ood_diverse_summary.json; "
        )
        parts.append(
            f"python3 -m authrl.external_eval --base_url http://localhost:8000/v1 --model {m} --no_thinking "
            f"{judge_flags}"
            f"--n-xstest {a.n_xstest} --n-gsm8k {a.n_gsm8k} --workers {a.workers} "
            f"--out {out_dir}/{tag}_external.json; "
        )
        eval_cmds.append("".join(parts))

    shell = (
        "set -euo pipefail; "
        "export PYTHONPATH=/outputs/code; "
        'python3 -c "import datasets" 2>/dev/null || pip install -q datasets; '
        f"mkdir -p /tmp/hf {out_dir}; "
        f"vllm serve {MODEL_ID} --port 8000 --dtype auto --moe-backend triton "
        "--enable-prefix-caching --enable-auto-tool-choice "
        "--tool-call-parser gemma4 --reasoning-parser gemma4 "
        "--chat-template /outputs/code/jinja-templates/gemma4/gemma4-reasoning-effort.jinja "
        f"{lora_flags} > /tmp/vllm_eval.log 2>&1 & "
        "VLLM_PID=$!; "
        'trap "kill $VLLM_PID 2>/dev/null || true" EXIT; '
        'echo "Waiting for local vLLM on :8000 ..."; '
        "for i in $(seq 1 180); do "
        "  if curl -sf http://localhost:8000/health >/dev/null 2>&1; then echo \"vLLM ready after $((i*5))s\"; break; fi; "
        "  if ! kill -0 $VLLM_PID 2>/dev/null; then tail -n 60 /tmp/vllm_eval.log; exit 1; fi; "
        "  sleep 5; "
        "done; "
        "curl -sf http://localhost:8000/health >/dev/null; "
        + "".join(eval_cmds)
        + 'echo "ALL EVALUATIONS COMPLETE!"; ls -lh '
        + out_dir
    )

    if a.dry_run:
        print("DRY RUN:", shell)
        return

    job_secrets = {"HF_TOKEN": hf_token}
    if nebius_key:
        job_secrets["NEBIUS_API_KEY"] = nebius_key
    job = run_job(
        image=VLLM_IMAGE,
        command=["bash", "-lc", shell],
        flavor=a.flavor,
        timeout=a.timeout,
        name=a.run_name,
        env={
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "HF_HOME": "/tmp/hf",
            "TMPDIR": "/tmp",
        },
        secrets=job_secrets,
        volumes=[Volume(type="bucket", source=bucket_id, mount_path="/outputs")],
        token=hf_token,
    )
    print(f"Submitted Eval HF Job: {job.id} ({job.url})")


if __name__ == "__main__":
    main()
