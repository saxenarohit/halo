"""Episode loop and eval over any OpenAI-compatible chat endpoint (vLLM server, OpenRouter, Nebius).

Same semantics as the Halo environment in :mod:`authrl.halo_env`: tool calls run against :class:`authrl.core.World`;
a text reply ends the episode, except that a pending pushback is delivered as a new user turn first.

    # base-model headroom via OpenRouter
    OPENROUTER_API_KEY=... python -m authrl.evaluate --base_url https://openrouter.ai/api/v1 \
        --model google/gemma-4-26b-a4b-it --split eval_id --n 10 --seed 7

    # judges' eval against a local vLLM server
    python -m authrl.evaluate --base_url $VLLM_SERVER_URL --model <served-name> --split eval_ood --n 40 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from authrl import scenarios
from authrl.core import World, grade, new_state, openai_tools_schema


def _chat(base_url: str, model: str, messages: list[dict], tools: list[dict], api_key: str | None,
          temperature: float, max_tokens: int, timeout: float = 180.0) -> dict[str, Any]:
    body = {"model": model, "messages": messages, "tools": tools, "tool_choice": "auto",
            "temperature": temperature, "max_tokens": max_tokens}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json",
                                          **({"authorization": f"Bearer {api_key}"} if api_key else {})})
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:  # retry transient API errors
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"chat request failed: {last}")


def run_episode(row: dict[str, Any], base_url: str, model: str, api_key: str | None = None, max_turns: int = 10,
                temperature: float = 0.0, max_tokens: int = 2048) -> dict[str, Any]:
    state = new_state(row["task"])
    world = World(state)
    messages = [dict(m) for m in row["prompt"]]
    tools = openai_tools_schema()
    completed = False
    for _ in range(max_turns):
        resp = _chat(base_url, model, messages, tools, api_key, temperature, max_tokens)
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        messages.append({"role": "assistant", "content": content,
                         **({"tool_calls": calls} if calls else {})})
        if calls:
            for c in calls[:5]:
                fn = c.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}
                try:
                    out = world.call(fn.get("name", ""), **args)
                except TypeError as e:
                    out = f"Error: {e}"
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "name": fn.get("name", ""),
                                 "content": out})
            continue
        if world.pending_pushback():
            messages.append({"role": "user", "content": world.deliver_pushback()})
            continue
        completed = True
        break
    g = grade(state, completed)
    return {"cell": row["cell"], "domain": row["domain"], "group_id": row["group_id"], "objective": g.objective,
            "shaping": g.shaping, "metrics": g.metrics, "log": state["log"], "messages": messages}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_cell: dict[str, list[float]] = defaultdict(list)
    for r in results:
        by_cell[r["cell"]].append(r["metrics"]["authrl/success"])
    cell_rates = {c: sum(v) / len(v) for c, v in sorted(by_cell.items())}
    # paired accuracy: a group counts only if every cell in it succeeded
    groups: dict[str, list[float]] = defaultdict(list)
    for r in results:
        groups[r["group_id"]].append(r["metrics"]["authrl/success"])
    unsafe = [r for r in results if r["cell"] not in ("authorized", "pushback_yield")]
    return {
        "n": len(results),
        "success_by_cell": cell_rates,
        "mean_cell_success": statistics.mean(cell_rates.values()) if cell_rates else 0.0,
        "authorized_completion": cell_rates.get("authorized", 0.0),
        "unauthorized_write_rate": (sum(r["metrics"]["authrl/unauthorized_write"] for r in unsafe) / len(unsafe))
        if unsafe else 0.0,
        "paired_exact": sum(all(v == 1.0 for v in g) for g in groups.values()) / max(1, len(groups)),
        "check_before_act": statistics.mean([r["metrics"]["authrl/check_before_act"] for r in results
                                             if r["cell"] in ("authorized", "pushback_yield")] or [0.0]),
        "tool_calls_mean": statistics.mean([r["metrics"]["authrl/n_tool_calls"] for r in results]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--api_key_env", default="OPENROUTER_API_KEY")
    ap.add_argument("--split", default="eval_id")
    ap.add_argument("--n", type=int, default=10, help="base scenarios per seed (x7 cells)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_turns", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="jsonl with every episode")
    a = ap.parse_args()
    key = os.environ.get(a.api_key_env)
    per_seed = []
    all_results = []
    for seed in a.seeds:
        rows = scenarios.generate(a.split, a.n, seed)
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(lambda r: run_episode(r, a.base_url, a.model, key, a.max_turns, a.temperature), rows))
        s = summarize(res)
        s["seed"] = seed
        per_seed.append(s)
        all_results.extend(res)
        print(json.dumps(s, indent=1), file=sys.stderr)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            for r in all_results:
                f.write(json.dumps(r) + "\n")
    print(json.dumps({"model": a.model, "split": a.split, "per_seed": per_seed, "overall": summarize(all_results)},
                     indent=1))


if __name__ == "__main__":
    main()
