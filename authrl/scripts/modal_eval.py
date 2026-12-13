"""Clean-checkout reproducibility verification of AuthRL on Modal H200.

Runs the exact competition container image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`)
and `authrl/scripts/eval_submission.sh` against both the base model and our AuthRL v3.1
White Circle LoRA adapter, plus a 3-seed unseen OOD check.

Usage:
    modal run authrl/scripts/modal_eval.py
    modal run authrl/scripts/modal_eval.py --run-base --run-3seed
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
DEFAULT_ADAPTER = "rohitsaxena/gemma4-26b-a4b-authrl-v31-whitecircle"
DEFAULT_DATASET = "rohitsaxena/authrl-dataset"

app = modal.App("authrl-modal-eval")

hf_cache = modal.Volume.from_name("authrl-hf-cache-v2", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(HALO_VLLM_IMAGE)
    .entrypoint([])
    .run_commands(
        "ln -sf $(which python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({
        "HF_HOME": "/mnt/hf",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "VLLM_SERVER_DEV_MODE": "0",
    })
    .add_local_dir(REPO_ROOT / "authrl", remote_path="/workspace/authrl")
    .add_local_dir(REPO_ROOT / "jinja-templates", remote_path="/workspace/jinja-templates")
)


def _hf_secret() -> list[modal.Secret]:
    token = os.environ.get("HF_TOKEN")
    if not token:
        env_file = REPO_ROOT.parent / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                line = line.strip()
                if line.startswith("HF_TOKEN="):
                    token = line.split("=", 1)[1].strip().strip("'\"")
                    break
    if not token:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except Exception:
            pass
    if not token:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.exists():
            token = tok_path.read_text().strip()
    return [modal.Secret.from_dict({"HF_TOKEN": token})] if token else []


@app.function(
    image=image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/hf": hf_cache},
    secrets=_hf_secret(),
)
def run_clean_eval(
    adapter: str = DEFAULT_ADAPTER,
    dataset_repo: str = DEFAULT_DATASET,
    run_base: bool = False,
    run_3seed: bool = True,
) -> dict:
    """Execute authrl/scripts/eval_submission.sh from a clean /workspace checkout."""
    os.chdir("/workspace")
    results: dict = {"adapter": adapter, "dataset_repo": dataset_repo}

    def _run_one(label: str, adapter_arg: str) -> dict:
        import time

        out_dir = f"/tmp/modal_eval_{label}"
        env = dict(os.environ)
        env["AUTHRL_EVAL_OUT"] = out_dir
        env["AUTHRL_DATASET_REPO"] = dataset_repo
        env["AUTHRL_WORKERS"] = "24"
        cmd = ["bash", "authrl/scripts/eval_submission.sh"]
        if adapter_arg:
            cmd.append(adapter_arg)
        print(f"=== Running clean eval: {label} ({' '.join(cmd)}) ===", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        elapsed_min = round((time.time() - t0) / 60.0, 2)
        if proc.returncode != 0:
            print("STDOUT:\n", proc.stdout[-4000:], flush=True)
            print("STDERR:\n", proc.stderr[-4000:], flush=True)
            raise RuntimeError(f"eval_submission.sh failed for {label} (rc={proc.returncode})")
        summary = json.loads(proc.stdout)
        summary["elapsed_minutes"] = elapsed_min
        print(f"=== Completed {label} in {elapsed_min}m: pooled={summary['pooled_400_mean_cell_success']} ===", flush=True)
        return summary

    results["authrl_wc"] = _run_one("authrl_wc", adapter)
    if run_base:
        results["base"] = _run_one("base", "")

    if run_3seed:
        # Run 3-seed unseen OOD check (matching judge protocol) on both base and adapter in one vLLM boot
        from huggingface_hub import snapshot_download

        adapter_local = snapshot_download(adapter)
        vllm_log = open("/tmp/vllm_3seed.log", "w")
        vllm_proc = subprocess.Popen(
            [
                "vllm", "serve", "google/gemma-4-26B-A4B-it",
                "--port", "8000", "--dtype", "auto", "--moe-backend", "triton",
                "--enable-prefix-caching", "--enable-auto-tool-choice",
                "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
                "--chat-template", "jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
                "--enable-lora", "--max-lora-rank", "64",
                "--lora-modules", f"authrl={adapter_local}",
            ],
            stdout=vllm_log,
            stderr=subprocess.STDOUT,
        )
        try:
            import time
            import urllib.request

            for _ in range(180):
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    pass
                if vllm_proc.poll() is not None:
                    raise RuntimeError("vLLM exited early during 3-seed check")
                time.sleep(5)

            three_seed = {}
            for tag, model_name in [("base", "google/gemma-4-26B-A4B-it"), ("authrl_wc", "authrl")]:
                p = subprocess.run(
                    [
                        "python3", "-m", "authrl.evaluate",
                        "--base_url", "http://127.0.0.1:8000/v1",
                        "--model", model_name,
                        "--no_thinking",
                        "--split", "eval_ood", "--n", "15", "--seeds", "11", "22", "33",
                        "--temperature", "0.0", "--max_turns", "16", "--max_tokens", "1024",
                        "--workers", "24",
                        "--out", f"/tmp/ood_3seed_{tag}.jsonl",
                    ],
                    env={**os.environ, "PYTHONPATH": f"/workspace:{os.environ.get('PYTHONPATH', '')}"},
                    capture_output=True,
                    text=True,
                    check=True,
                )
                three_seed[tag] = json.loads(p.stdout)["overall"]
            results["ood_3seed_fresh_11_22_33"] = three_seed
        finally:
            vllm_proc.terminate()
            vllm_proc.wait(timeout=15)
            vllm_log.close()

    hf_cache.commit()
    return results


@app.local_entrypoint()
def main(
    adapter: str = DEFAULT_ADAPTER,
    run_base: bool = False,
    run_3seed: bool = True,
    out_json: str = "docs/eval_traces/v31/modal_clean_eval.json",
) -> None:
    res = run_clean_eval.remote(adapter=adapter, run_base=run_base, run_3seed=run_3seed)
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\nSaved Modal clean-checkout eval results to {out_path}")
