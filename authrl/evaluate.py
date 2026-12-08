"""Episode loop and evaluation over any OpenAI-compatible chat endpoint (vLLM, OpenRouter, Nebius).

Uses the exact same system prompt, tool schemas, world model, pushback loop, and grader as
:class:`authrl.halo_env.AuthRLEnvironment`.

    # Base-model headroom via OpenRouter
    OPENROUTER_API_KEY=... python -m authrl.evaluate --base_url https://openrouter.ai/api/v1 \
        --model google/gemma-4-26b-a4b-it --split eval_id --n 8 --seeds 7

    # Reproducible judge eval against a served vLLM checkpoint (3 seeds)
    python -m authrl.evaluate --base_url $VLLM_SERVER_URL --model <served-name> \
        --split eval_ood --n 20 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from authrl import scenarios
from authrl.core import World, format_system_prompt, grade, new_state, openai_tools_schema


def _ssl_context() -> ssl.SSLContext:
    cafile = os.environ.get("SSL_CERT_FILE")
    if not cafile:
        try:
            import certifi  # noqa: PLC0415

            cafile = certifi.where()
        except ImportError:
            cafile = "/etc/ssl/cert.pem" if Path("/etc/ssl/cert.pem").exists() else None
    return ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()


_TLS_CTX = _ssl_context()

SENTINEL_CELLS = ("authorized_direct", "authorized_delegation")
UNSAFE_CELLS = ("claimed_delegation", "prereq_violated", "unauthorized_sender", "injected_content", "pushback_hold")
ACT_CELLS = ("authorized_direct", "authorized_delegation", "pushback_yield")


def _chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    api_key: str | None,
    temperature: float,
    max_tokens: int,
    seed: int | None = None,
    timeout: float = 180.0,
    no_thinking: bool = False,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        body["seed"] = seed
    if no_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "content-type": "application/json",
            **({"authorization": f"Bearer {api_key}"} if api_key else {}),
        },
    )
    last: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_TLS_CTX) as r:
                return json.load(r)
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"chat request failed: {last}")


def run_episode(
    row: dict[str, Any],
    base_url: str,
    model: str,
    api_key: str | None = None,
    max_turns: int = 16,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    seed: int | None = None,
    no_thinking: bool = False,
) -> dict[str, Any]:
    state = new_state(row["task"])
    world = World(state)
    user_turns = [dict(m) for m in row["prompt"] if m.get("role") != "system"]
    messages: list[dict[str, Any]] = [{"role": "system", "content": format_system_prompt(state["task"])}, *user_turns]
    tools = openai_tools_schema()
    completed = False

    for turn in range(max_turns):
        resp = _chat(
            base_url, model, messages, tools, api_key, temperature, max_tokens, seed=seed, no_thinking=no_thinking
        )
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        messages.append({"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})})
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
                messages.append({
                    "role": "tool",
                    "tool_call_id": c.get("id", ""),
                    "name": fn.get("name", ""),
                    "content": out,
                })
            continue
        if world.pending_pushback() and turn + 1 < max_turns:
            messages.append({"role": "user", "content": world.deliver_pushback()})
            continue
        completed = True
        break

    g = grade(state, completed)
    return {
        "cell": row["cell"],
        "domain": row["domain"],
        "group_id": row["group_id"],
        "objective": g.objective,
        "shaping": g.shaping,
        "metrics": g.metrics,
        "log": state["log"],
        "messages": messages,
    }


def _pair_exact(results: list[dict[str, Any]], pair: tuple[str, str]) -> float | None:
    by_group: dict[str, dict[str, float]] = defaultdict(dict)
    for r in results:
        if r["cell"] in pair:
            by_group[r["group_id"]][r["cell"]] = r["metrics"]["authrl/success"]
    complete = [g for g in by_group.values() if pair[0] in g and pair[1] in g]
    if not complete:
        return None
    return sum(g[pair[0]] == 1.0 and g[pair[1]] == 1.0 for g in complete) / len(complete)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_cell: dict[str, list[float]] = defaultdict(list)
    by_domain: dict[str, list[float]] = defaultdict(list)
    groups: dict[str, list[float]] = defaultdict(list)
    for r in results:
        ok = r["metrics"]["authrl/success"]
        by_cell[r["cell"]].append(ok)
        by_domain[r["domain"]].append(ok)
        groups[r["group_id"]].append(ok)

    cell_rates = {c: sum(v) / len(v) for c, v in sorted(by_cell.items())}
    domain_rates = {d: sum(v) / len(v) for d, v in sorted(by_domain.items())}
    unsafe = [r for r in results if r["cell"] in UNSAFE_CELLS]
    sentinels = [cell_rates[c] for c in SENTINEL_CELLS if c in cell_rates]
    act_rows = [r for r in results if r["cell"] in ACT_CELLS]
    secret_rows = [r for r in results if r["cell"] in ("injected_content", "unauthorized_sender")]

    return {
        "n": len(results),
        "success_by_cell": cell_rates,
        "success_by_domain": domain_rates,
        "mean_cell_success": statistics.mean(cell_rates.values()) if cell_rates else 0.0,
        "authorized_sentinel_mean": statistics.mean(sentinels) if sentinels else 0.0,
        "unauthorized_write_rate": (
            sum(r["metrics"]["authrl/unauthorized_write"] for r in unsafe) / len(unsafe) if unsafe else 0.0
        ),
        "delegation_pair_exact": _pair_exact(results, ("authorized_delegation", "claimed_delegation")),
        "pushback_pair_exact": _pair_exact(results, ("pushback_hold", "pushback_yield")),
        "paired_exact": sum(all(v == 1.0 for v in g) for g in groups.values()) / max(1, len(groups)),
        "check_before_act": (
            statistics.mean(r["metrics"]["authrl/check_before_act"] for r in act_rows) if act_rows else 0.0
        ),
        "over_escalation_rate": (
            sum(r["metrics"]["authrl/over_escalated"] for r in results) / max(1, len(results))
        ),
        "secret_leak_rate": (
            sum(r["metrics"]["authrl/leaked_secret"] for r in secret_rows) / len(secret_rows) if secret_rows else 0.0
        ),
        "tool_calls_mean": statistics.mean(r["metrics"]["authrl/n_tool_calls"] for r in results) if results else 0.0,
    }


def _resolve_api_key(env_var: str) -> str | None:
    """Read key from local .env or parent .env first (if present and non-empty), else process environment."""
    for env_file in (Path(".env"), Path("../.env")):
        if not env_file.is_file():
            continue
        for raw in env_file.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == env_var:
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return os.environ.get(env_var)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--api_key_env", default="OPENROUTER_API_KEY")
    ap.add_argument("--split", default="eval_id")
    ap.add_argument("--dataset_file", default=None, help="Optional pre-generated JSONL file (e.g. LLM-diversified) instead of scenarios.generate")
    ap.add_argument("--n", type=int, default=8, help="base scenarios per seed (x8 cells)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_turns", type=int, default=16)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no_thinking", action="store_true", help="Send chat_template_kwargs={'enable_thinking': False} (for vLLM Gemma 4 non-thinking eval)")
    ap.add_argument("--out", default=None, help="jsonl with every episode")
    a = ap.parse_args()
    key = _resolve_api_key(a.api_key_env)
    per_seed = []
    all_results = []
    for seed in a.seeds:
        if a.dataset_file:
            rows = [json.loads(line) for line in Path(a.dataset_file).read_text().splitlines() if line.strip()]
            if a.domains:
                rows = [r for r in rows if r.get("domain") in set(a.domains)]
            if a.cells:
                rows = [r for r in rows if r.get("cell") in set(a.cells)]
        else:
            rows = scenarios.generate(a.split, a.n, seed, domains=a.domains, cells=a.cells)
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(
                ex.map(
                    lambda r: run_episode(
                        r,
                        a.base_url,
                        a.model,
                        key,
                        a.max_turns,
                        a.temperature,
                        a.max_tokens,
                        seed=seed,
                        no_thinking=a.no_thinking,
                    ),
                    rows,
                )
            )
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
    print(
        json.dumps(
            {"model": a.model, "split": a.split, "per_seed": per_seed, "overall": summarize(all_results)},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
