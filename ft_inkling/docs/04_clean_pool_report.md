# Phase 2C/2D — Clean Initial Task Pools & Independent Quality Audits

After benchmarking our dirty-data filter suite (`D1–D5`) on frozen 100-row gold test sets ([docs/03_dirty_data_filters.md](03_dirty_data_filters.md)), we ran the full resumable cleaning pipelines locally on Apple M5 Pro (`\$0` GPU spend) to construct two clean, decontaminated initial task pools:

- **Text Olympiad Clean Pool (`33,401` problems):** `19,837` short-answer + `13,564` proof problems (`data/clean_pool/text_full/text_olympiad_clean.jsonl`).
- **Lean 4.27 Clean Pool (`14,789` theorems):** 100% kernel-verified under Lean 4.27 + `-DautoImplicit=false` + vacuousness/triviality probes + NL↔Lean faithfulness audit (`data/clean_pool/lean_full/lean427_clean.jsonl`).

To verify real-world cleanliness without self-grading bias, we ran **independent cross-family audits** on uniform random 50-row samples of both clean pools using **`zai-org/GLM-5.4`** (strictly cross-family vs. our `DeepSeek-V4.1-Flash-1017` and `Qwen3.5-9B` filters), plus full-corpus programmatic integrity forensics.

---

## 1. Text Olympiad Clean Pool (`49,042 → 33,401`, `68.1%` Kept)

Pipeline: [scripts/clean_pool/clean_text_pool.py](../scripts/clean_pool/clean_text_pool.py) | Stats: `data/clean_pool/text_full/text_funnel_stats.json` (total runtime `3.4 hrs` on Mac).

### Funnel Summary

| Stage | Filter | Rows Dropped | Remaining | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Raw Pull** | 7 permissive HF sources | — | `49,042` | Unique problems after intra-source dedup |
| **Stage 0** | Exact dedup + 13-gram `IMO-Bench v2` / `Lean-50` / `D1–D5` decontam | `1,181` | `47,861` | `1,157` contaminated (incl. `395` `Omni-MATH`), `24` dups |
| **Stage 1** | `D1` Hardcoded `$0` text hygiene | `3,294` | `44,567` | Undefined answer vars, missing figures, MCQ/CJK/LaTeX errors |
| **Stage 2** | `D3b` Local `Qwen3.5-9B` L24 early-exit MLX probe (`6.43 items/s`, `5.55 GB` RAM) | `4,197` | `40,370` | `$0` local prefill-only probe (`0.9556` AUROC) |
| **Stage 3** | `D2` `DeepSeek-V4.1-Flash-1017` strict prompt+GT audit | `6,969` | **`33,401`** | `4,014` ill-posed, `3,549` bad GT, `782` K12 trivia, `167` OCR |

### Per-Source Breakdown & Pull Scope

| Source | Full HF Size | Raw Pulled | Contam/Dup | `D1` | `D3b` | `D2` Flash | **Clean Kept** | Task Type |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `nvidia/Nemotron-Math-v2` (`high_part00`) | `2.86M` | `15,000` *(cap)* | `239` | `1,501` | `1,617` | `2,968` | **`8,675`** | Short-answer |
| `zwhe99/DeepMath-103K` (`diff >= 6.0`) | `103k` | `12,000` *(cap)* | `49` | `417` | `928` | `2,295` | **`8,311`** | Short-answer |
| `nvidia/Nemotron-Math-Proofs-v3-SFT` | `7,279` uniq | `7,279` **(100%)** | `280` | `24` | `37` | `264` | **`6,674`** | Proof |
| `TamasSimonds/olympiad-proof-problems` | `39.7k` | `4,200` *(cap)* | `58` | `133` | `120` | `282` | **`3,607`** | Proof |
| `nvidia/Nemotron-Math-Proofs-v2` | `~50k+` | `3,500` *(cap)* | `147` | `7` | `8` | `61` | **`3,277`** | Proof |
| `KbsdJames/Omni-MATH` (`diff >= 5.0`) | `2,563` | `2,563` **(100%)** | `406` | `127` | `108` | `228` | **`1,694`** | `1,688` SA + `6` Proof |
| `nvidia/Nemotron-SFT-Math-v4` | `~100k+` | `4,500` *(cap)* | `2` | `1,085` | `1,379` | `871` | **`1,163`** | Short-answer |
| **Total** | — | **`49,042`** | **`1,181`** | **`3,294`** | **`4,197`** | **`6,969`** | **`33,401`** | **`19,837` SA + `13,564` Proof** |

### Independent `GLM-5.4` Cross-Family Audit (50 Random Rows, `43` Graded JSON)
- **Full-corpus programmatic forensics (`33,401` rows):** `0` residual benchmark contamination, `0` CJK artifacts, `0` missing-diagram refs, `0` empty prompts.
- **Prompt cleanliness:** `self_contained = 1.93 / 2.0`, `well_posed = 1.93 / 2.0`, **`0.0%` (`0/43`) K12 trivia** (`42%` Olympiad + `58%` Contest) — **~98% prompt cleanliness**.
- **Residual failure mode discovered:** **`~5–7%` (`3/43`) deep mathematical wrong-GT answers** on short-answer rows (e.g., missing `±` sign combinations on $p^4+1=2q^2$, ODE sign error) — subtle math errors that *reading* the prompt+GT cannot reliably catch without actually *solving* the problem blind. This directly motivated **`D6` Blind Difficulty Sieve + Wrong-GT Verification** (Section 3).

---

## 2. Lean 4.27 Clean Pool (`26,332 → 14,789`, `56.2%` Kept)

Pipeline: [scripts/clean_pool/clean_lean_pool.py](../scripts/clean_pool/clean_lean_pool.py) | Stats: `data/clean_pool/lean_full/lean_funnel_stats.json` (total runtime `7.9 hrs` on Mac).

### Funnel Summary

| Stage | Filter | Rows Dropped | Remaining | Breakdown |
| :--- | :--- | ---: | ---: | :--- |
| **Raw Pull** | 4 permissive Lean 4 sources | — | `26,332` | Includes `numina_lean` joined with `73.5k` `satp-v4.27` Lean 4.27 upgrades |
| **Stage 0** | Decontam (`MiniF2F`, `ProverBench`, `IMO-LeanProofBench v2`, `D4/D5`) + dedup + AST | `2,847` | `23,485` | `1,718` contam, `1,093` dups, `36` AST hygiene |
| **Stage 1** | `D4` Local Lean 4.27 Kernel (`-DautoImplicit=false` + 1s `False`-probe + 1s Hammer) | `4,612` | `18,873` | `2,245` trivial hammer, `995` compile err, `767` `autoImplicit`, `605` `False`-vacuous |
| **Stage 2** | `D5` 2-pass `DeepSeek-V4.1-Flash` + static linter NL↔Lean Faithfulness | `4,084` | **`14,789`** | `1,371` dropped hyp, `1,281` false formal, `1,251` wrong domain/typo, `181` leaked |

### Per-Source Breakdown & Pull Scope

| Source | Full HF Size | Raw Pulled | Contam/Dup/AST | `D4` Kernel | `D5` Faith | **Clean Kept** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `iiis-lean/NuminaMath-LEAN-Proof-Artifacts` | `36.7k` | `12,000` *(cap)* | `609` | `2,945` | `1,255` | **`7,191`** |
| `project-numina/NuminaMath-LEAN` (+ `satp-v4.27`) | `73.5k` / `104k` | `8,000` *(cap)* | `1,385` | `865` | `1,890` | **`3,860`** |
| `SphereLab/FormalMATH-All` | `5,456` | `5,456` **(100%)** | `756` | `668` | `856` | **`3,176`** |
| `banach1729/goedel-workbook-lean427` *(non-trivial)* | `876` | `876` **(100%)** | `97` | `134` | `83` | **`562`** |
| **Total** | — | **`26,332`** | **`2,847`** | **`4,612`** | **`4,084`** | **`14,789`** |

### Independent `GLM-5.4` Cross-Family Audit (`50` Random Rows, `43` Graded JSON)
Audit script: [scripts/clean_pool/audit_lean_clean_pool.py](../scripts/clean_pool/audit_lean_clean_pool.py) | Report: [lean427_clean_pool_glm54_audit50.json](../results/filter_evals/lean427_clean_pool_glm54_audit50.json).

- **Full-corpus programmatic forensics (`14,789` rows):**
  - `14,789 / 14,789` (`100%`) have paired informal NL problem statements.
  - **`0`** empty statements, **`0`** `axiom` declarations, **`0`** header `sorry`/`admit`, **`0`** normalized formal duplicates, **`0`** residual benchmark contamination.
- **Cross-family `GLM-5.4` quality scores (`n = 43` graded):**
  - **NL↔Lean Faithfulness:** **`1.884 / 2.0`**
  - **Mathematical Truth / Non-Vacuousness:** **`1.907 / 2.0`**
  - **Clean (no defect):** **`41 / 43` (`95.3%`)** — up from `54–68%` raw!
  - **Strict `2/2` on both faithfulness and truth:** **`40 / 43` (`93.0%`)**
  - **Only 2 residual subtle bugs caught (`4.7%`):**
    1. `formalmath_all__684e74f4c4c279f7`: subtle quantifier-scope error (`∀ x, f x = x ∨ f x = -x` instead of `(∀ x, f x = x) ∨ (∀ x, f x = -x)`).
    2. `numina_lean__897000d85cdd38cf`: missing `a ≥ 0, t ≥ 0` on an arc-length integral (`|a|·t·|t|/2` vs `a*t^2/2`).
- **Difficulty distribution on the random sample:** `24` routine (`55.8%`), `14` contest (`32.6%`), `3` k12_trivial (`7.0%`), `2` olympiad (`4.7%`).
  - **Key takeaway:** Our Lean 4.27 pool is now **95.3% faithful and mathematically true**, and the next high-leverage step is **difficulty sieving** (filtering out routine theorems via student pass-rate / tactic complexity so training concentrates on contest & Olympiad theorems).

---

## 3. `D6` Blind Difficulty Sieve + Wrong-GT Verification (Short-Answer Pool)

To simultaneously **(a) filter out too-easy problems** and **(b) eliminate the residual ~5–7% wrong ground-truth answers** in our `19,837` clean short-answer rows, we built a 3-stage blind verification cascade:

- **Stage 1 ([d6_wrong_gt_and_difficulty.py](../scripts/filters/d6_wrong_gt_and_difficulty.py)) — Blind Weak-Model Sieve (COMPLETE):**
  - Model: `qwen/qwen3.5-9b` on OpenRouter (`thinking OFF`, `max_tokens=4096`, `temp=0.7, top_p=0.8, top_k=20`, `provider.sort=price` → Darkbloom).
  - **Full Run (`19,837 / 19,837`, `0` errors, `\$7.18` total / `\$0.362/1k`, `0.86%` loop rate):**
    - **`6,971` (`35.1%`) `EASY_SOLVED_GT_OK`** → dropped as too easy (and GT confirmed!).
    - **`12,099` (`61.0%`) `HARD_ZPD`** → survives to Stage 2.
    - **`767` (`3.9%`) `SUSPECT_WRONG_GT`** → survives to Stage 2.
    - **Total survivors:** **`12,866` (`64.9%`)**.
- **Stage 2 + Stage 3 ([d6_stage2_gemini_verify.py](../scripts/filters/d6_stage2_gemini_verify.py)) — Free `gemini-3-flash-preview` Blind Solver (`32k` cap, `thinkingLevel=medium`, strictly for verification — zero CoT distillation!) + Anonymized A/B Arbitration via `DeepSeek-V4-Pro-0813` on Nebius:**
  - **Pilot (`102` surviving rows, [stage23_report.json](../results/filter_evals/d6_stage23_pilot/stage23_report.json)):** `102/102` (`100%`) `STOP`, `23/23` (`100%`) clean arbitration verdicts, **`24/24` (`100.0%`) clean-GT retention (`0%` false drops)**, caught real wrong GTs in clean pool (`673` vs `1`, Picard iterates `x_0..x_2` vs `x_1..x_3`, `p^4+1=2q^2` missing `±` combos). Tightened `EQUIV_SYS` after pilot to reject missing solution-set parts / index restrictions.
  - **Full Run (`12,866` survivors):** **IN PROGRESS** (`results/filter_evals/d6_stage23_full/`). Final Stage 2+3 counts will be appended here upon completion.
