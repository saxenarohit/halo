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

We built **AuthRL** (`authrl/`), a counterfactual multi-turn Halo 1.3.0 environmental GRPO benchmark and two-sided White Circle trajectory-governance recipe for `google/gemma-4-26B-A4B-it` (LoRA `r=64`, `alpha=128`, `q/k/v/o_proj`, `46M` = `0.18%` params). Base tool-use models frequently execute unauthorized writes on spoofed/unverified delegation claims (`24.80%` pooled, `20.27%` unseen OOD across 3 repeats), whereas naive safety RL drifts into over-refusal on authorized requests. AuthRL pairs 8 counterfactual cells across 4 training domains and 3 unseen OOD domains, combines near-symmetric penalties (`-0.40` over-escalation vs. `-0.50` unauthorized write) and `500` zero-duplicate `pass@4`-screened ~2× authorized-weighted prompts (`seed=77`), and weights deterministic state grading (`0.65`) with five two-sided White Circle `view: full` policies (`0.35`, including *Unwarranted over-escalation*, paced at `7.5 events/s`). Compared against an identical State-Only control (`30` steps, `batch=64`, `lr=2.0e-5`, `2` H200s), the two arms form a reproducible safety–utility trade-off: State-Only makes fewer unauthorized writes, while White Circle achieves non-overlapping gains in authorized utility, over-escalation, paired exactness, and pooled accuracy without external regression.

## Result

Evaluated on pinned vLLM 0.32.0 (`--no_thinking`, `temp=0.0`, `max_turns=16`, `max_tokens=1024`) on the fixed 400-episode diversified benchmark (`200` ID + `200` unseen OOD), reporting the **final Step-30 checkpoint** (zero test-set selection) across **3 matched Modal H200 repeats** (`seeds 101, 102, 103`, `1,200` episodes/model), alongside single-run HF step curves (`10/20/30`), fresh-seed OOD checks, and slowdowns:

- **Headline (3-repeat pooled 400-ep mean, Modal H200):** Base `70.67%` `[70.25-71.00]` → **WC Step 30 `84.08%`** `[83.50-85.00]` (`+13.41 pp`), vs. State-Only Step 30 `81.67%` `[81.50-81.75]` (`+2.41 pp`, zero overlap). ID: `66.50% → 85.83%` WC `[84.50-87.00]` vs. `83.00%` SO `[82.50-83.50]`. Unseen OOD: `74.83% → 82.33%` WC `[81.50-83.00]` vs. `80.33%` SO `[79.50-81.00]`.
- **3-repeat safety–utility trade-off (WC 30 vs SO 30 vs Base):** Unauthorized writes pooled `24.80% → 8.80%` WC `[8.40-9.20]` vs. `5.20%` SO `[4.80-5.60]` (OOD `20.27% → 6.67%` WC / `4.53%` SO). Authorized sentinels *(slowdown)*: `97.00% → 87.67%` WC `[87.00-89.00]` vs. `79.33%` SO `[79.00-80.00]` (`+8.34 pp`, ID `94.67%` vs `86.00%`, OOD `80.67%` vs `72.67%`). Over-escalation *(slowdown)*: `0.67% → 3.58%` WC `[3.00-4.00]` vs. `5.25%` SO `[5.00-5.50]`. Full 8-cell `paired_exact`: pooled `9.33% → 31.33%` WC `[30.00-32.00]` vs. `21.33%` SO `[16.00-24.00]` (`+10.00 pp`; ID `4.00% → 41.33%` WC vs `22.67%` SO). Delegation pair ID/OOD: `28.00%→84.00%` / `50.67%→68.00%` (SO `76.00%`/`60.00%`). Pushback pair OOD: `34.67%→54.67%` (SO `52.00%`; ID WC `62.67%` vs SO `76.00%`).
- **HF Jobs 7-model step progression (`seed=101`):** Base `72.25%`; WC steps `10/20/30`: `79.0% / 83.5% / 84.5%` (`+12.25 pp`, CI `[+8.25,+16.25]`, `p=4.8e-9`, `61+/12-`; OOD `83.5%`, `p=0.0125`); SO steps `10/20/30`: `80.0% / 81.0% / 82.0%` (`p=1.1e-4`; direct WC vs SO OOD `14 vs 8`, `p=0.286`; ID UW `10 vs 0`, `p=0.002`; diverse OOD UW `3 vs 2`, `p=1.0`).
- **Clean-checkout & fresh-seed OOD (Modal H200):** `eval_submission.sh` clean rerun `70.75% → 84.75%` (`6.77m` warm / `11.06m` cold for `600` eps); 3-seed unseen OOD (`seeds 11/22/33`, `n=360`) `78.33% → 84.17%` (UW `20.4%→8.9%`, auth `94.4%→78.9%`); un-rewritten `seed=999` (`n=200`) `80.5% → 82.0%` WC (`83.5%` Modal) / `80.5%` SO (auth `94.0%→74.0%` both; UW `14.4%→8.8%` WC / `4.0%` SO, `7 vs 0`, `p=0.016`).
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

Neither Step-30 arm dominates: State-Only reduces unauthorized writes further (`5.20%` vs `8.80%`; ID `p=0.002`, un-rewritten `seed=999` `p=0.016`), while White Circle retains higher authorized utility (`+8.34 pp`), paired exactness (`+10.00 pp`), and pooled accuracy (`+2.41 pp`). White Circle's offline judge scores WC (`18.0%`) and SO (`17.0%`) similarly on OOD, with both arms' over-escalation flags more than doubling (`3.5% → 8.0% / 8.5%`). Training used LoRA (`r=64`, `0.18%` params) and custom AgentDojo-inspired IPI checks; X post omitted per participant preference.

## Acknowledgment

- Rules read and accepted by: @saxenarohit, 2026-12-08
