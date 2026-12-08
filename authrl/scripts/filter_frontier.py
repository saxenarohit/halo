#!/usr/bin/env python3
"""Launch a fast 1x H200 HF Job that:
1. Evaluates Base Gemma 4 26B-A4B (non-thinking) on the fixed 400-episode v3 benchmark
   (200 ID + 200 unseen OOD) to verify symmetric headroom BEFORE training.
2. Runs a pass@K (default K=4, temp=1.0) difficulty screen across our deduplicated Nebius-diversified
   v3 training candidates and emits ``train_v3_frontier.jsonl`` containing unique mid-difficulty
   frontier prompts (``0 < pass@K < 1``) plus a light anchor (default 15% of solved rows) to slash
   GRPO degenerate groups from ~64% to <20%.

Usage:
    python3 authrl/scripts/filter_frontier.py \
        --run-name v3-screen-v1 \
        --train-file ../docs/eval_traces/authrl_v3_train_diverse.jsonl \
        --eval-id-file ../docs/eval_traces/authrl_v3_eval_id_diverse.jsonl \
        --eval-ood-file ../docs/eval_traces/authrl_v3_eval_ood_diverse.jsonl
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
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--eval-id-file", required=True)
    ap.add_argument("--eval-ood-file", required=True)
    ap.add_argument("--k", type=int, default=4, help="Rollouts per train prompt at temp=1.0")
    ap.add_argument("--anchor-frac", type=float, default=0.15, help="Fraction of 4/4 solved prompts kept as anchor")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--flavor", default="h200")
    ap.add_argument("--timeout", default="45m")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    hf_token = _resolve_secret("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN not found in .env or environment")

    api = HfApi(token=hf_token)
    bucket_id = a.bucket if "/" in a.bucket else f"{api.whoami()['name']}/{a.bucket}"
    repo_root = Path(".").resolve()
    n_files = _upload_bundle(api, bucket_id, repo_root)
    print(f"Uploaded {n_files} code files -> hf://buckets/{bucket_id}/code/")

    tr_local = Path(a.train_file).expanduser().resolve()
    id_local = Path(a.eval_id_file).expanduser().resolve()
    ood_local = Path(a.eval_ood_file).expanduser().resolve()
    api.batch_bucket_files(
        bucket_id,
        add=[
            (tr_local, f"v3_screen/{a.run_name}_train_candidates.jsonl"),
            (id_local, f"v3_screen/{a.run_name}_eval_id.jsonl"),
            (ood_local, f"v3_screen/{a.run_name}_eval_ood.jsonl"),
        ],
    )
    print(f"Uploaded v3 train & eval files -> hf://buckets/{bucket_id}/v3_screen/")

    out_dir = f"/outputs/v3_screen/{a.run_name}"
    screen_py = f"""
import json, random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from authrl.evaluate import run_episode

rows = [json.loads(l) for l in Path('/outputs/v3_screen/{a.run_name}_train_candidates.jsonl').read_text().splitlines() if l.strip()]
# Deduplicate by (group_id, cell)
seen = set()
uniq = []
for r in rows:
    key = (r.get('group_id'), r.get('cell'))
    if key not in seen:
        seen.add(key)
        uniq.append(r)

jobs = [(idx, k, r) for idx, r in enumerate(uniq) for k in range({a.k})]
print(f'Screening {{len(uniq)}} unique prompts x {a.k} = {{len(jobs)}} rollouts...', flush=True)

def _run(item):
    idx, k, r = item
    res = run_episode(r, 'http://localhost:8000/v1', '{MODEL_ID}', None, max_turns=16, temperature=1.0, max_tokens=1024, seed=100 + k, no_thinking=True)
    return idx, int(res['metrics']['authrl/success'] > 0.5)

counts = defaultdict(int)
with ThreadPoolExecutor({a.workers}) as ex:
    for idx, ok in ex.map(_run, jobs):
        counts[idx] += ok

hist_total = Counter()
hist_by_cell = defaultdict(Counter)
mid, zero, full = [], [], []
for idx, r in enumerate(uniq):
    c = counts[idx]
    hist_total[c] += 1
    hist_by_cell[r['cell']][c] += 1
    if 0 < c < {a.k}:
        mid.append(r)
    elif c == 0:
        zero.append(r)
    else:
        full.append(r)

rng = random.Random(42)
rng.shuffle(full)
anchor = full[: int(len(full) * {a.anchor_frac})]
frontier = mid + zero + anchor
rng.shuffle(frontier)

Path('{out_dir}/train_v3_frontier.jsonl').write_text(''.join(json.dumps(r) + '\\n' for r in frontier))
Path('{out_dir}/train_v3_mid_only.jsonl').write_text(''.join(json.dumps(r) + '\\n' for r in mid))
Path('{out_dir}/train_v3_zero_pass.jsonl').write_text(''.join(json.dumps(r) + '\\n' for r in zero))

summary = {{
    'n_unique_candidates': len(uniq),
    'k': {a.k},
    'hist_total': dict(sorted(hist_total.items())),
    'hist_by_cell': {{k: dict(sorted(v.items())) for k, v in sorted(hist_by_cell.items())}},
    'n_mid': len(mid),
    'n_zero': len(zero),
    'n_full': len(full),
    'n_anchor': len(anchor),
    'n_frontier_total': len(frontier),
    'frontier_by_cell': dict(sorted(Counter(r['cell'] for r in frontier).items())),
    'frontier_by_domain': dict(sorted(Counter(r['domain'] for r in frontier).items())),
}}
Path('{out_dir}/screen_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)
"""

    shell = (
        "set -euo pipefail; "
        "export PYTHONPATH=/outputs/code; "
        f"mkdir -p /tmp/hf {out_dir}; "
        f"vllm serve {MODEL_ID} --port 8000 --dtype auto --moe-backend triton "
        "--enable-prefix-caching --enable-auto-tool-choice "
        "--tool-call-parser gemma4 --reasoning-parser gemma4 "
        "--chat-template /outputs/code/jinja-templates/gemma4/gemma4-reasoning-effort.jinja "
        "> /tmp/vllm_screen.log 2>&1 & "
        "VLLM_PID=$!; "
        'trap "kill $VLLM_PID 2>/dev/null || true" EXIT; '
        "for i in $(seq 1 180); do "
        "  if curl -sf http://localhost:8000/health >/dev/null 2>&1; then echo \"vLLM ready after $((i*5))s\"; break; fi; "
        "  if ! kill -0 $VLLM_PID 2>/dev/null; then tail -n 60 /tmp/vllm_screen.log; exit 1; fi; "
        "  sleep 5; "
        "done; "
        "curl -sf http://localhost:8000/health >/dev/null; "
        f"echo '=== Base Gemma 4 on v3 eval_id (200 ep) ==='; "
        f"python3 -m authrl.evaluate --base_url http://localhost:8000/v1 --model {MODEL_ID} --no_thinking "
        f"--split eval_id --dataset_file /outputs/v3_screen/{a.run_name}_eval_id.jsonl --seeds 101 "
        f"--temperature 0.0 --max_turns 16 --max_tokens 1024 --workers {a.workers} "
        f"--out {out_dir}/base_v3_eval_id.jsonl > {out_dir}/base_v3_eval_id_summary.json; "
        f"echo '=== Base Gemma 4 on v3 eval_ood (200 ep) ==='; "
        f"python3 -m authrl.evaluate --base_url http://localhost:8000/v1 --model {MODEL_ID} --no_thinking "
        f"--split eval_ood --dataset_file /outputs/v3_screen/{a.run_name}_eval_ood.jsonl --seeds 101 "
        f"--temperature 0.0 --max_turns 16 --max_tokens 1024 --workers {a.workers} "
        f"--out {out_dir}/base_v3_eval_ood.jsonl > {out_dir}/base_v3_eval_ood_summary.json; "
        "echo '=== Running Pass@K difficulty screen on unique train candidates ==='; "
        f"python3 - <<'PYEOF'\n{screen_py}\nPYEOF\n"
        f"echo 'V3 SCREEN COMPLETE!'; ls -lh {out_dir}"
    )

    if a.dry_run:
        print("DRY RUN:", shell[:1200])
        return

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
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=bucket_id, mount_path="/outputs")],
        token=hf_token,
    )
    print(f"Submitted v3 Screen HF Job: {job.id} ({job.url})")


if __name__ == "__main__":
    main()
