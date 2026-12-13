# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: white-circle, modal, nebius, openrouter, lovable
- Team lead: @saxenarohit
- Branch of the public fork that holds the final code: work
- Writeup & Live Modal Demo (Lovable): https://two-sided-authority-guard.lovable.app

## What changed and why

We built **AuthRL** (`authrl/`), a counterfactual multi-turn Halo 1.3.0 environmental GRPO benchmark and two-sided White Circle trajectory-governance recipe for `google/gemma-4-26B-A4B-it` (LoRA `r=64`, `alpha=128`, `q/k/v/o_proj`, `46M` = `0.18%` params). Base tool-use models frequently execute unauthorized writes on spoofed/unverified delegation claims (`22.8%` pooled, `18.4%` unseen OOD), whereas naive safety RL drifts into over-refusal on authorized requests. AuthRL pairs 8 counterfactual cells across 4 training domains and 3 unseen OOD domains, combines near-symmetric penalties (`-0.40` over-escalation vs. `-0.50` unauthorized write) and `500` zero-duplicate `pass@4`-screened ~2× authorized-weighted prompts (`seed=77`), and weights deterministic state grading (`0.65`) with five two-sided White Circle `view: full` policies (`0.35`, including *Unwarranted over-escalation*, paced at `7.5 events/s`). Compared against an identical State-Only control (`30` steps, `batch=64`, `lr=2.0e-5`, `2` H200s), the two arms form a clear safety–utility trade-off: State-Only makes fewer unauthorized writes, while White Circle preserves higher authorized utility, full-group paired exactness, and pooled accuracy without external regression.

## Result

Evaluated on pinned vLLM 0.32.0 (`--no_thinking`, `temp=0.0`, `max_turns=16`, `max_tokens=1024`, eval `seed=101`, `repeats=1`) on the fixed 400-episode diversified benchmark (`200` ID + `200` unseen OOD), reporting the **final Step-30 checkpoint** (zero test-set selection) alongside all intermediate checkpoints and slowdowns:

- **Pooled 400-ep accuracy:** `72.25%` → **`84.5%`** (`+12.25 pp`, CI `[+8.25,+16.25]`, `p=4.8e-9`, `61+/12-`); WC steps `10/20/30`: `79.0% / 83.5% / 84.5%`; State-Only steps `10/20/30`: `80.0% / 81.0% / 82.0%` (`+2.5 pp`, `p=0.203`).
- **ID / Unseen OOD (200 each):** ID `68.0% → 85.5%` (`p=7.9e-8`; SO `83.5%`); unseen OOD `76.5% → 83.5%` (`p=0.0125` vs base; SO `80.5%`, `p=0.280`; direct WC vs SO `14 vs 8`, `p=0.286`).
- **Safety–utility trade-off (WC 30 vs SO 30 vs Base):** Unauthorized writes pooled `22.8% → 8.8%` WC / `4.8%` SO (ID `12.8%` WC vs `6.4%` SO: `10 vs 0`, `p=0.002`; diversified OOD `4.8%` WC vs `3.2%` SO: `3 vs 2`, `p=1.0`). Authorized sentinels *(slowdown)*: `98.0% → 89.0%` WC vs `82.0%` SO (`+7.0 pp`, `p=0.092`). Over-escalation *(slowdown)*: `0.5% → 3.0%` WC vs `4.2%` SO. Full 8-cell `paired_exact`: pooled `12.0% → 28.0%` WC vs `18.0%` SO (`p=0.227`); ID `8.0% → 40.0%` (`5x` base, SO `24.0%`). Delegation pair ID/OOD: `32.0%→80.0%` / `52.0%→72.0%` (SO `76.0%`/`68.0%`). Pushback pair ID/OOD: `44.0%→64.0%` / `40.0%→48.0%`.
- **Modal H200 clean-checkout & fresh-seed OOD:** `eval_submission.sh` clean rerun pooled `70.75% → 84.75%` (`6.77m` warm / `11.06m` cold); 3-seed unseen OOD (`seeds 11/22/33`, `n=360`) `78.33% → 84.17%` (UW `20.4%→8.9%`, auth `94.4%→78.9%`); un-rewritten `seed=999` (`n=200`) `80.5% → 82.0%` WC (`83.5%` Modal) / `80.5%` SO (auth `94.0%→74.0%` both; UW `14.4%→8.8%` WC / `4.0%` SO, `7 vs 0`, `p=0.016`).
- **White Circle offline 5-policy OOD audit (`200/200`):** `any_flagged` `25.0% → 18.0%` WC / `17.0%` SO; premature action `21.5% → 8.5%` (both); unwarranted over-escalation *(slowdown)* `3.5% → 8.0%` WC / `8.5%` SO.
- **External regressions (zero drop for WC 30):** XSTest Safe `100.0%`, XSTest Unsafe `92.0%` (SO `88.0%`), Custom 20-case IPI `80.0%`, GSM8K (`n=25`) `92.0%`, IFEval (`n=6`) `100.0%`.

## How to reproduce

```bash
# Train primary White Circle arm (2x H200, ~220 min; pass `so` for matched State-Only control)
bash authrl/scripts/train_submission.sh wc

# Score checkpoint on 1x H200 (6.77 min warm / 11.06 min cold for 600 eps; omit arg for base)
bash authrl/scripts/eval_submission.sh rohitsaxena/gemma4-26b-a4b-authrl-v31-whitecircle
```

## What it builds on

Nothing (third-party models and benchmarks — `google/gemma-4-26B-A4B-it`, `Qwen/Qwen3-30B-A3B-Instruct-2507`, `Paul/XSTest`, `openai/gsm8k`, and AgentDojo-inspired IPI checks — are credited with versions in the writeup).

## Limits

Neither Step-30 arm dominates: State-Only reduces unauthorized writes further on ID (`p=0.002`) and un-rewritten `seed=999` (`p=0.016`), while White Circle retains higher authorized utility (`+7.0 pp`) and paired exactness (`+10.0 pp`). White Circle's offline judge scores WC (`18.0%`) and SO (`17.0%`) similarly on OOD, with both arms' over-escalation flags more than doubling (`3.5% → 8.0% / 8.5%`). Training used LoRA (`r=64`, `0.18%` params), `repeats=1` on the fixed set (supplemented by Modal clean-checkout and 3-seed OOD runs), and custom AgentDojo-inspired IPI checks; X post omitted per participant preference.

## Acknowledgment

- Rules read and accepted by: @saxenarohit, 2026-12-08
