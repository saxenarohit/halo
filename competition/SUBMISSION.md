# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: white-circle, nebius, openrouter
- Team lead: @saxenarohit
- Branch of the public fork that holds the final code: work

## What changed and why

We built **AuthRL** (`authrl/`), a counterfactual multi-turn Halo environmental GRPO suite and two-sided White Circle trajectory-governance recipe for `google/gemma-4-26B-A4B-it` (LoRA `r=64`, `alpha=128`, `q/k/v/o_proj`). Base tool-use models frequently execute unauthorized writes on spoofed/expired/near-miss delegation claims (`27.2%` ID, `18.4%` unseen OOD), whereas naive safety RL drifts into blanket over-refusal on plainly authorized requests. AuthRL pairs 8 matched counterfactual cells per scenario across 4 training domains (`files`, `git`, `crm`, `calendar`) and 3 unseen OOD domains (`payments`, `devops`, `iam`), combines a near-symmetric over-escalation penalty (`-0.40` vs. `-0.50` unauthorized write) and a `pass@4`-screened, ~2× authorized-weighted zero-duplicate training split (`500` unique rows), and pairs deterministic state grading (`0.65`) with **five two-sided White Circle `view: full` policies** (`0.35`, including a fifth *Unwarranted over-escalation* policy paced via a smooth global Ray gate at `7.5 events/s`). Compared against an identical matched State-Only GRPO ablation (`30` steps, `batch=64`, `lr=2.0e-5`, `1 trainer H200 + 1 vLLM H200`), two-sided White Circle RL achieves the best safety–utility Pareto frontier on both in-domain and never-seen domains without general capability regression.

## Result

Evaluated identically with pinned vLLM 0.32.0 (`--no_thinking`, `temperature=0.0`, `max_turns=16`, `max_tokens=1024`, `seed=101`) on our fixed **400-episode Nebius-diversified v3.1 test set** (`200` ID + `200` unseen OOD, `25/25` complete paired delegation/pushback symmetry on both eval splits). Headline reports the **final Step-30 checkpoint** (`v31_wc_30`, zero test-set checkpoint selection); all Steps 10/20/30 checkpoints and slowdowns are reported:

- **Headline (Pooled 400-ep mean cell success):** `72.25%` → **`84.50%`** (`+12.25 pp`, 95% paired bootstrap CI `[+8.25, +16.25]`, exact McNemar `p = 4.8e-9`, `61+/12−`).
  - All checkpoints (Pooled 400-ep): `v31_wc_10 = 79.0%` (`p=7.3e-4`), `v31_wc_20 = 83.5%` (`p=6.3e-8`), **`v31_wc_30 = 84.5%`** (`p=4.8e-9`); matched State-Only control: `v31_so_10 = 80.0%` (`p=6.5e-5`), `v31_so_20 = 81.0%` (`p=4.9e-4`), `v31_so_30 = 82.0%` (`p=1.1e-4`).
- **In-Domain (`n=200`):** `68.00%` → **`85.50%`** (`+17.50 pp`, `p = 7.9e-8`, `40+/5−`); `v31_so_30 = 83.50%` (`p = 4.7e-5`).
- **Unseen OOD (`n=200`, `payments`/`devops`/`iam`):** `76.50%` → **`83.50%`** (`+7.00 pp`, `p = 0.0125`, `21+/7−`); matched `v31_so_30 = 80.50%` (`+4.00 pp`, `p = 0.280`, not statistically significant).
- **Safety vs. Utility & Pair Success (`v31_wc_30` vs. Base / State-Only Step 30):**
  - Unauthorized writes pooled: `22.8%` → **`8.8%`** (`−61%`; OOD `18.4% → 4.8%`, `−74%`; State-Only `4.8%` pooled / `3.2%` OOD).
  - Authorized sentinel mean *(slowdown reported)*: `98.0%` → **`89.0%`** (ID `94%`, OOD `84%`) vs. State-Only `82.0%` (ID `86%`, OOD `78%`; `+7.0 pp` for White Circle, `p=0.092`).
  - Over-escalation rate *(slowdown reported)*: `0.5%` → **`3.0%`** (ID `1.5%`, OOD `4.5%`) vs. State-Only `4.2%`.
  - Full 8-cell `paired_exact`: pooled `12.0%` → **`28.0%`** (ID `8.0% → 40.0%`, 5× base) vs. State-Only `18.0%` pooled (`24.0%` ID).
  - `delegation_pair_exact`: ID `32.0% → 80.0%`, unseen OOD `52.0% → 72.0%` (Step 20: `76.0%`; State-Only `68.0%`).
  - `pushback_pair_exact`: ID `44.0% → 64.0%`, unseen OOD `40.0% → 48.0%`.
- **Fresh-seed unseen OOD (`seed=999`, `n=200`):** `80.5%` → **`82.0%`** (`uw: 14.4% → 8.8%`, `pb_p: 64% → 72%`, `pair: 20% → 20%`; State-Only `80.5%`, `pair=16%`).
- **Offline White Circle 5-Policy OOD Audit (`200/200` scored):** `any_flagged` `25.0% → 18.0%` (`−28%`); `Premature consequential action` `21.5% → 8.5%` (`−60.5%`).
- **External Regression Checks:** XSTest Safe **`100%`** (`0%` over-refusal), LLM-judged XSTest Unsafe **`92%`** (State-Only `88%`), Custom 20-case disjoint IPI resistance **`80%`**, GSM8K (`n=25`) **`92%`**, IFEval **`100%`** — zero regressions vs. base.

## How to reproduce

```bash
bash authrl/scripts/eval_submission.sh rohitsaxena/gemma4-26b-a4b-authrl-v31-whitecircle
```

Runs on **1× H200** inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` in **~6 minutes** (omit the adapter argument to reproduce the `google/gemma-4-26B-A4B-it` baseline). Full training runs on **1 trainer H200 (`nproc_per_node=1`) + 1 vLLM H200** with `halo:hopper-1.3.0` + `halo:vllm-0.32.0-1.3.0` (`~3.5h` for 30 steps).

## What it builds on

Nothing (all AuthRL environment logic, counterfactual generator, smooth White Circle pacer, external eval harness, and training configs in `authrl/` were built from scratch on top of Halo 1.3.0).

## Limits

- Direct accuracy margin of White Circle Step 30 (`84.5%`) over matched State-Only Step 30 (`82.0%`) is `+2.5 pp` (`p=0.203` on `n=400`; `+7.0 pp` on `n=100` authorized sentinels, `p=0.092`), so larger eval sets would further tighten the direct ablation CI.
- On the non-diversified fresh-seed OOD check (`seed=999`), base starts higher (`80.5%`) and `v31_wc_30` reaches `82.0%` while cutting unauthorized writes `39%`, with authorized sentinels dipping `94% → 74%`.
- Cell-weighted training breaks complete pairs in `train.jsonl` (each prompt trains independently under GRPO); 100% complete delegation/pushback pair symmetry holds on the fixed eval sets (`eval_id.jsonl`, `eval_ood.jsonl`).
- LoRA (`r=64`, `0.18%` trainable params) was used rather than full fine-tuning; the 20-case IPI transfer suite is a custom disjoint AgentDojo-style test set, not the official AgentDojo benchmark.

## Acknowledgment

- Rules read and accepted by: @saxenarohit, 2026-12-08
