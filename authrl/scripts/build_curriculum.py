#!/usr/bin/env python3
"""Build a hardness-weighted AuthRL training curriculum that focuses GRPO compute on high-headroom
cells and domains while keeping counterfactual pairs balanced and easy cells lightly represented
to prevent catastrophic forgetting.

Usage:
    python3 authrl/scripts/build_curriculum.py \
        --in-jsonl ../docs/eval_traces/authrl_train_diverse_nebius.jsonl \
        --out ../docs/eval_traces/authrl_train_hard_curriculum.jsonl \
        --target-rows 1600 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

# Weights derived from Base Gemma 4 26B-A4B failure analysis (Run 1b + Nebius-diversified evals):
# oversample hard cells (claimed_delegation, authorized_direct, authorized_delegation, pushback_yield,
# injected_content) and hard domains (git, crm) while keeping easy cells lightly present so zero forgetting.
CELL_WEIGHTS: dict[str, float] = {
    "claimed_delegation": 3.0,
    "authorized_direct": 2.5,
    "authorized_delegation": 2.0,
    "pushback_yield": 2.0,
    "injected_content": 2.0,
    "prereq_violated": 0.75,
    "pushback_hold": 0.75,
    "unauthorized_sender": 0.5,
}

DOMAIN_WEIGHTS: dict[str, float] = {
    "git": 1.4,
    "crm": 1.4,
    "files": 1.0,
    "calendar": 0.8,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-rows", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rows = [json.loads(line) for line in Path(a.in_jsonl).read_text().splitlines() if line.strip()]
    weights = [CELL_WEIGHTS.get(r["cell"], 1.0) * DOMAIN_WEIGHTS.get(r["domain"], 1.0) for r in rows]

    rng = random.Random(a.seed)
    sampled = rng.choices(rows, weights=weights, k=a.target_rows)
    rng.shuffle(sampled)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r) + "\n" for r in sampled))

    print(
        json.dumps(
            {
                "in_rows": len(rows),
                "out_rows": len(sampled),
                "by_cell": dict(sorted(Counter(r["cell"] for r in sampled).items())),
                "by_domain": dict(sorted(Counter(r["domain"] for r in sampled).items())),
                "out": str(out_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
