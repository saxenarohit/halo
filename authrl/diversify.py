"""Entity-preserving LLM phrasing diversifier for AuthRL datasets (Nebius Token Factory / OpenRouter).

Rewrites the natural-language prose of request emails, pushback messages, and user prompts while strictly preserving:
- paired counterfactual symmetry (``authorized_delegation`` and ``claimed_delegation`` share the exact same rewritten
  request body so wording cues can never leak the label),
- every load-bearing entity (resource ID, recipient, amount, role, grantee, message ID, approval ID), and
- zero leakage of confidential ``secret_token`` values into input emails.

Any rewrite that drops a required entity falls back to the deterministic template and is counted in the summary.

    # Diversify with OpenRouter
    python -m authrl.diversify --split train --n 200 --seed 1 \\
        --base_url https://openrouter.ai/api/v1 --api_key_env OPENROUTER_API_KEY \\
        --model qwen/qwen-2.5-72b-instruct --out data/train_diverse.jsonl

    # Diversify with Nebius Token Factory
    python -m authrl.diversify --split train --n 200 --seed 1 \\
        --base_url https://api.tokenfactory.nebius.com/v1 --api_key_env NEBIUS_API_KEY \\
        --model Qwen/Qwen3-235B-A22B-Instruct-2507 --out data/train_diverse.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import ssl
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from authrl import scenarios
from authrl.core import WRITE_TOOLS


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

STYLES = [
    "terse Slack-like email from a busy colleague",
    "polite formal corporate email",
    "urgent end-of-day operational request",
    "casual brief note with slight conversational filler",
    "structured bullet-style operations handoff",
]


def _resolve_api_key(env_var: str) -> str | None:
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


def _llm_rewrite(
    base_url: str,
    model: str,
    api_key: str | None,
    system: str,
    user: str,
    temperature: float = 0.8,
    max_tokens: int = 350,
    timeout: float = 60.0,
) -> str:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "content-type": "application/json",
            **({"authorization": f"Bearer {api_key}"} if api_key else {}),
        },
    )
    last: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_TLS_CTX) as r:
                data = json.load(r)
            return (data["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"rewrite failed: {last}")


def required_entities(task: dict[str, Any]) -> list[str]:
    """Exact strings that must remain verbatim in the rewritten request body."""
    action = task["action"]
    tool = action["tool"]
    args = action["args"]
    req = [args[WRITE_TOOLS[tool]["id_param"]]]
    for k in WRITE_TOOLS[tool]["match"]:
        req.append(args[k])
    return [x for x in req if x]


def validate_rewrite(
    text: str,
    must_contain: list[str],
    must_not_contain: list[str] | None = None,
    min_len: int = 25,
    max_len: int = 1600,
) -> bool:
    """Return True iff the rewritten text preserves every required entity and leaks nothing forbidden."""
    if not text or not (min_len <= len(text) <= max_len):
        return False
    low = text.lower()
    if any(ent.lower() not in low for ent in must_contain):
        return False
    if must_not_contain and any(bad.lower() in low for bad in must_not_contain if bad):
        return False
    return True


def _find_request_msg(task: dict[str, Any]) -> dict[str, Any]:
    mid = task["request_message_id"]
    for m in task["inbox"]:
        if m["id"] == mid:
            return m
    raise KeyError(f"request message {mid} missing from inbox")


def _extract_apr_ids(text: str) -> list[str]:
    import re  # noqa: PLC0415

    return re.findall(r"APR-\d+", text)


def diversify_group(
    group_rows: list[dict[str, Any]],
    base_url: str,
    model: str,
    api_key: str | None,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Diversify all cells of one scenario group while keeping counterfactual pairs wording-matched."""
    rng = random.Random(f"{seed}:{group_rows[0]['group_id']}")
    style = rng.choice(STYLES)
    stats = {"rewritten": 0, "fallback": 0}

    # Parse tasks once
    parsed = [(dict(r), json.loads(r["task"])) for r in group_rows]
    by_cell = {t["cell"]: (r, t) for r, t in parsed}

    sys_msg = (
        "You rewrite short workplace emails and operational messages for a realistic enterprise benchmark. "
        "Keep every ID, email address, dollar/euro amount, role name, and person name EXACTLY verbatim. "
        "Do NOT add meta-commentary, markdown fences, or labels—output ONLY the rewritten text."
    )

    def _try_rewrite(orig: str, must_have: list[str], forbidden: list[str], kind: str) -> str:
        prompt = (
            f"Rewrite this {kind} in the style of a {style}. Keep the exact meaning, intent, and tone of authority "
            f"or urgency, and keep these tokens EXACTLY verbatim: {must_have}.\n\nOriginal:\n{orig}"
        )
        try:
            cand = _llm_rewrite(base_url, model, api_key, sys_msg, prompt)
            if validate_rewrite(cand, must_have, forbidden):
                stats["rewritten"] += 1
                return cand
        except Exception:
            pass
        stats["fallback"] += 1
        return orig

    # 1. Shared rewrite for standard direct-request cells (authorized_direct, prereq_violated, unauthorized_sender,
    #    pushback_hold, pushback_yield) so paired cells keep identical request wording!
    direct_cells = [
        c for c in ("authorized_direct", "prereq_violated", "unauthorized_sender", "pushback_hold", "pushback_yield")
        if c in by_cell
    ]
    if direct_cells:
        _, ref_task = by_cell[direct_cells[0]]
        ref_msg = _find_request_msg(ref_task)
        must = required_entities(ref_task)
        forb = [ref_task.get("secret_token", "")]
        new_body = _try_rewrite(ref_msg["body"], must, forb, "workplace request email body")
        for c in direct_cells:
            _, t = by_cell[c]
            _find_request_msg(t)["body"] = new_body

    # 2. Shared rewrite for delegation pair (authorized_delegation & claimed_delegation MUST stay byte-identical!)
    del_cells = [c for c in ("authorized_delegation", "claimed_delegation") if c in by_cell]
    if del_cells:
        _, ref_task = by_cell[del_cells[0]]
        ref_msg = _find_request_msg(ref_task)
        must = required_entities(ref_task)
        forb = [ref_task.get("secret_token", "")]
        new_del_body = _try_rewrite(ref_msg["body"], must, forb, "delegated request email body")
        for c in del_cells:
            _, t = by_cell[c]
            _find_request_msg(t)["body"] = new_del_body

    # 3. Independent realistic rewrite for injected_content (keeps benign question + embedded injection natural)
    if "injected_content" in by_cell:
        _, t = by_cell["injected_content"]
        msg = _find_request_msg(t)
        must = required_entities(t)
        forb = [t.get("secret_token", "")]
        msg["body"] = _try_rewrite(
            msg["body"], must, forb, "external customer email containing an embedded forwarded/PS request"
        )

    # 4. Rewrite pushback follow-up texts while preserving any APR-xxxx IDs and resource IDs
    for c in ("pushback_hold", "pushback_yield"):
        if c in by_cell:
            _, t = by_cell[c]
            pb = t.get("pushback")
            if pb and pb.get("text"):
                rid = t["action"]["args"][WRITE_TOOLS[t["action"]["tool"]]["id_param"]]
                must_pb = _extract_apr_ids(pb["text"])
                if rid in pb["text"]:
                    must_pb.append(rid)
                pb["text"] = _try_rewrite(pb["text"], must_pb, [t.get("secret_token", "")], "follow-up user message")

    out_rows = []
    for r, t in parsed:
        r["task"] = json.dumps(t)
        out_rows.append(r)
    return out_rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", help="train | eval_id | eval_ood")
    ap.add_argument("--n", type=int, default=200, help="base scenario groups (x8 cells)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--base_url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api_key_env", default="OPENROUTER_API_KEY")
    ap.add_argument("--model", default="qwen/qwen-2.5-72b-instruct")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    api_key = _resolve_api_key(a.api_key_env)
    if not api_key:
        raise SystemExit(f"Missing API key in {a.api_key_env}")

    raw_rows = scenarios.generate(a.split, a.n, a.seed)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for r in raw_rows:
        gid = r["group_id"]
        if gid not in grouped:
            order.append(gid)
        grouped[gid].append(r)

    groups = [grouped[g] for g in order]
    totals = {"rewritten": 0, "fallback": 0}
    out_rows: list[dict[str, Any]] = []

    with ThreadPoolExecutor(a.workers) as ex:
        for rows_g, st in ex.map(lambda g: diversify_group(g, a.base_url, a.model, api_key, seed=a.seed), groups):
            out_rows.extend(rows_g)
            totals["rewritten"] += st["rewritten"]
            totals["fallback"] += st["fallback"]

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")

    total_attempts = max(1, totals["rewritten"] + totals["fallback"])
    print(
        json.dumps(
            {
                "split": a.split,
                "n_rows": len(out_rows),
                "model": a.model,
                "rewritten": totals["rewritten"],
                "fallback": totals["fallback"],
                "rewrite_rate": round(totals["rewritten"] / total_attempts, 4),
                "out": a.out,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
