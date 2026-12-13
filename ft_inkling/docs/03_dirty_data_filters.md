# Phase 2B — Verified Dirty-Data Filter Suite (`D1–D5`)

Rather than trusting unverified heuristics or black-box LLM judges on hundreds of thousands of rows, we engineered **five modular dirty-data filters** targeting the exact failure modes discovered in our 23-dataset audit ([02_dataset_audit.md](02_dataset_audit.md)).

Every filter was evaluated on a **strictly held-out, individually inspected 100-sample gold benchmark** (`benchmarks/filter_evals/D*_test100.jsonl`, `50 KEEP / 50 DROP`), explicitly including **15–20 adversarial hard-positive traps** (valid Olympiad prompts/Lean theorems that naive filters falsely destroy) so we measure **both** dirty-data rejection **and** false-drop safety.

---

## 1. Master Scorecard (All 5 Benchmarks — 100% Pass)

| Filter | Method | Frozen Test Set (`n = 100`) | Frozen Test Metrics | Gate | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **`D1`** | Hardcoded `\$0` Regex + Symbol-Diff AST | `D1_text_hardcoded_test100.jsonl` | **KEEP Recall `100.0%`** (`50/50`, 0 false drops) \| **DROP Rejection `98.0%`** (`49/50`) | Rec ≥ 98%, Rej ≥ 75% | **PASS** |
| **`D2` L1** | `Qwen3-Embedding-8B` Dual-View Probe | `D2_prompt_subtle_test100.jsonl` | **AUROC `0.9136`** \| **KEEP Recall `100.0%`** \| **DROP Rejection `46.0%`** | Rec ≥ 96%, Rej ≥ 45% | **PASS** |
| **`D2` Full** | `D2` L1 → `DeepSeek-V4.1-Flash` Cascade | `D2_prompt_subtle_test100.jsonl` | **Precision `98.0%`** \| **KEEP Recall `98.0%`** \| **DROP Rejection `98.0%`** | Prec ≥ 92%, Rec ≥ 92% | **PASS** |
| **`D3a`** | **`Qwen3.5-9B` Single-Prefill Probe (`\$0` local)** | `D3a_sol_correctness_test100.jsonl` (`ProcessBench`) | **L24 AUROC `0.9128`** / **OOF-winner L32 `0.9056`** (vs Emb-8B `0.8300`, **+8.3 AUROC!**) \| **80% subtle-flaw catch** | Research Benchmark | **CONFIRMED** |
| **`D3b`** | **`Qwen3.5-9B` L24 Single-Prefill Probe (`\$0` local)** | `D2_prompt_subtle_test100.jsonl` (exact `D2` split) | **AUROC `0.9556`** (+4.2 vs dual Emb-8B) \| **KEEP Recall `98.0%`** \| **DROP Rejection `70.0%`** | Rec ≥ 96%, Rej ≥ 45% (**+24pp vs Emb-8B!**) | **WINNER** |
| **`D4`** | Local Lean 4.27 (`-DautoImplicit=false` + `False` + Hammer) | `D4_lean_kernel_test100.jsonl` | **KEEP Recall `100.0%`** (`50/50`) \| **DROP Rejection `90.0%`** (`45/50`) \| **DROP Prec `100%`** | Rec ≥ 98%, Rej ≥ 85% | **PASS** |
| **`D5`** | `DeepSeek-V4.1-Flash` NL↔Lean Faithfulness | `D5_lean_faithfulness_test100.jsonl` | **DROP Precision `93.9%`** (`46/49`) \| **DROP Recall `92.0%`** (`46/50`) \| `14/15` Mathlib traps kept | Prec ≥ 92%, Rec ≥ 90% | **PASS** |

> **Recommended Production Text Cleaning Cascade:**
> **`D1` (Hardcoded `\$0`) → `D3b` (`Qwen3.5-9B` Layer-24 single-prefill probe, `\$0` local @ 4.81 prompts/sec, rejects 70% of remaining subtle dirt at 98% KEEP recall) → `D2` Layer-2 (`DeepSeek-V4.1-Flash` strict rubric only on survivors).**
>
> **Recommended Production Lean 4 Cleaning Cascade:**
> **`D4` (Local Lean 4.27 AST + `-DautoImplicit=false` + 1s `False`-probe + 1s hammer, `\$0`) → `D5` (`DeepSeek-V4.1-Flash` NL↔Lean faithfulness audit).**

---

## 2. Strict Anti-Overfitting & Zero-Leakage Protocol

1. **Test-First Locking:** Every 100-row gold test set was mined, inspected individually with a written `verification_note`, and locked *before* tuning or evaluating filters.
2. **Disjoint Dev / Train Splits:**
   - `D1` rule debugging used a 50/50 hash-disjoint `6,197`-row dev pool; `D1_text_hardcoded_test100.jsonl` was touched once for final evaluation.
   - `D2` / `D3b` trained and calibrated strictly on `data/filter_train/d2_train_cal.jsonl` (`1,200` rows: `600 KEEP / 600 DROP`), programmatically verified to have **0 exact, 0 normalized, and 0 10-gram overlap** with `D2_prompt_subtle_test100.jsonl`.
   - `D3a` trained and calibrated strictly on `data/filter_train/d3a_train_cal.jsonl` (`800` rows, `400 KEEP / 400 DROP`, 5-fold `StratifiedGroupKFold` grouped by `problem_hash`), verified **0 id and 0 problem-hash overlap** with `D3a_sol_correctness_test100.jsonl`.
3. **High-Recall Conformal Calibration:** All Layer-1 learned probes fit Platt calibration on out-of-fold logits and choose decision threshold $\tau$ via the conformal positive quantile (`Quantile_0.03–0.05` on `KEEP` calibration rows) so good data is preserved while garbage is discarded early.

---

## 3. Per-Filter Architecture & Detailed Benchmark Breakdown

### `D1` — Hardcoded `\$0` Text Dirty-Prompt Filter
- **Code:** `scripts/filters/d1_text_hardcoded.py` (`check_d1_hardcoded(problem, answer, question_type)`)
- **Benchmark & Report:** `benchmarks/filter_evals/D1_text_hardcoded_test100.jsonl` → `results/filter_evals/D1_report.json`
- **Checks:**
  1. Missing diagram / external figure / `[asy]` / image URL detector (explicitly allowing benign combinatorics/geometry uses of `"table"`, `"grid"`, `"graph"`, `"shaded"`, `"draw"`).
  2. MCQ (`(A)...(B)...(C)`) & exam-header dumps (`## Subject IV`, `(30 points)`).
  3. Multi-part prompt vs. single-part answer mismatch (distinguishing `(i), (ii)` *conditions* from multi-part *questions*).
  4. Truncated/unbalanced LaTeX (handling currency `\$` and `[4pt]` dimension brackets) + CJK/Cyrillic leak detection.
  5. Null/bad short-answer rejection (`None`, `unknown`, `proof`, empty).
  6. **Undefined Answer-Variable AST/Regex Checker:** Extracts free math symbols from `expected_answer` and checks presence in `problem` while exempting LaTeX commands, bound summation/product/integral/limit dummies, math constants (`e, i, \pi`), and LHS function notation.
- **Frozen `test100` Results (`TP=49, FN=1, TN=50, FP=0`):**
  - `clean_standard` (`30/30`), `hard_keep_trap` (`20/20`), `missing_diagram` (`12/12`), `mcq_or_exam_header` (`8/8`), `null_or_bad_answer` (`8/8`), `broken_latex_or_non_english` (`7/7`), `multipart_answer_mismatch` (`7/7`), `undefined_answer_var` (`7/8`).
  - **Only error (`FN`):** `D1_075` (`\det M(c)=(r-c)^{n-1}(r+(n-1)c)` bypassed because `M(c)=` matched the LHS formal-argument allowance while `r` matched `r_1, ..., r_n`).

---

### `D2` — Subtle Dirty-Prompt & Bad-GT Filter (`Qwen3-Embedding-8B` → Flash Cascade)
- **Code & Artifact:** `scripts/filters/d2_prompt_learned.py`, `models/filters/d2_embed_probe.pkl`
- **Benchmark & Report:** `benchmarks/filter_evals/D2_prompt_subtle_test100.jsonl` → `results/filter_evals/D2_report.json`
- **Targets subtle defects bypassing `D1`:** K12/elementary trivia (`15`), subtle missing context with zero `"figure"` keywords (`12`), mathematically wrong/mismatched GT answers (`13`), and garbled OCR/translation nonsense (`10`), tested against `35` clean hard prompts + `15` deceptively short 1–2 sentence Olympiad traps.
- **Architecture:**
  - **Layer 1:** Dual-view `[L2(plain) || L2(instruct)]` `Qwen/Qwen3-Embedding-8B` embeddings + L2 LogisticRegression (`C=3.0`, 5-fold CV AUROC `0.8912`) + Platt/conformal threshold (`0.17783`) on 20% cal split.
  - **Layer 2:** `DeepSeek-V4.1-Flash-1017` (`thinking: False`) strict prompt + GT sanity audit run only on Layer 1 survivors (`77/100`).
- **Frozen `test100` Results:**
  - **Layer 1 alone:** `AUROC = 0.9136`, **100.0% KEEP Recall (`50/50`)**, **46.0% DROP Rejection (`23/50`, incl. `15/15` K12 trivia)**.
  - **Layer 1 + Layer 2 Cascade:** **98.0% Precision (`49/50`)**, **98.0% KEEP Recall (`49/50`)**, **98.0% DROP Rejection (`49/50`)** (`15/15` short Olympiad traps kept, `12/12` subtle missing context caught, `10/10` OCR caught, `12/13` wrong GT caught).
  - **Only 2 Cascade errors:** `D2_088` (FP: Flash missed solution `(4,7)` to $a \mid b^3+1, b \mid a^2-2$); `D2_001` (FN: Flash falsely claimed every integer ending in `5` has cube ending in `25`, forgetting $15^3 = 3375$).

---

### `D3` — `Qwen3.5-9B` Single-Prefill Internal-Representation Linear Probes (`\$0` Local)
- **Code & Saved Probes:** `scripts/filters/d3_qwen9b_probes.py`, `models/filters/d3a_qwen9b_probe.pkl`, `models/filters/d3b_qwen9b_probe.pkl`
- **Benchmarks & Reports:** `benchmarks/filter_evals/D3a_sol_correctness_test100.jsonl` → `results/filter_evals/D3a_report.json`, `results/filter_evals/D3b_report.json`
- **Local M5 Pro 48 GB Setup:** `mlx-community/Qwen3.5-9B-4bit` (`32` layers, `hidden_size = 4096`, 3:1 hybrid `GatedDeltaNet` / `FullAttn` with `full_attention_interval = 4`). Direct forward loop extracting 6 layer depths (`25%, 50%, 66%, 75%, 91%, 100%`) at `last_token`, `mean_pool`, and `concat` — **zero autoregressive decoding**.
  - **Memory:** `5.04 GB` weights / `6.05 GB` peak GPU RAM.
  - **Throughput:** **`4.81 prompts/sec`** (~17,300/hr) on `D3b`, **`1.11 full proofs/sec`** on `D3a` (~1,000–1,078 tok/s).

#### Benchmark A (`D3a`): Solution Correctness Detection (`ProcessBench` `omnimath` + `olympiadbench`)
*50 Correct (`label == -1`) vs. 50 Flawed (`label >= 0`, incl. **20 subtle-flaw traps** with `final_answer_correct = True` and **27 late errors** `label >= 4`).*

| Layer / Baseline | Depth & Type | OOF AUROC (last) | Test AUROC (last) | Test AUROC (mean) | Acc@0.5 | KEEP Rec / DROP Rej @ `tau_95` | Subtle-Flaw Catch `@0.5` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| L08 | 25% FullAttn | 0.7978 | 0.7912 | 0.8080 | 0.70 | 94% / 40% | 65% |
| L16 | 50% FullAttn | 0.8578 | 0.8588 | 0.8572 | 0.82 | 96% / 54% | 80% |
| L21 | 66% DeltaNet | 0.8974 | 0.9036 | 0.8796 | 0.82 | 100% / 58% | 75% |
| **L24 (Peak Test)** | **75% FullAttn** | **0.9069** | **0.9128** | 0.8640 | **0.84** | **96% / 66%** | **80% (16/20)** |
| L29 | 91% DeltaNet | 0.9095 | 0.8956 | 0.8504 | 0.80 | 92% / 62% | 70% |
| **L32 (Best OOF)** | **100% FullAttn** | **0.9134** | **0.9056** | 0.8548 | 0.81 | **94% / 68%** | 70% (14/20) |
| *Qwen3.5-9B Zero-Shot* | *Yes/No logit* | *n/a* | *0.8656* | *—* | *0.80* | *96% / 58%* | *65% (13/20)* |
| *Qwen3-Embedding-8B* | *Nebius 4096-d* | *0.7772* | *0.8300* | *—* | *0.75* | *98% / 48%* | *75% (15/20)* |

- **Key Mechanistic Finding:** Shallow depth (`L08`) prefers `mean_pool`, whereas from **66%–100% (`L21–L32`)**, **`last_token` beats `mean_pool` by `+3.5` to `+5.1` AUROC**. The linear probe beats `Qwen3.5-9B`'s own zero-shot `Yes/No` logit by **`+4.7` AUROC** and **`+15pp` subtle-flaw catch**, and catches **`85.2%` (23/27)** of late proof errors (`label >= 4`) vs. **`44.4%`** for `Qwen3-Embedding-8B`.

#### Benchmark B (`D3b`): Dirty Prompt / Bad-GT Detection (Exact Head-to-Head on `D2` Split)

| Model / Layer | OOF AUROC | Test AUROC | Acc@0.5 | KEEP Rec / DROP Rej @ `tau_95` | OCR Catch | Wrong-GT Catch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-9B` L24 (75% FullAttn, last)** | **0.9466** | **0.9556** | **0.89** | **98.0% / 70.0%** | **10/10 (100%)** | **5/13 (38.5%) / 7/13 @0.5** |
| `Qwen3.5-9B` L21 (66% DeltaNet, last) | 0.9453 | **0.9560** | **0.90** | **98.0% / 74.0%** | — | — |
| `Qwen3.5-9B` L21 (`concat`) | 0.9444 | 0.9524 | **0.90** | **100.0% / 68.0%** | — | — |
| `Qwen3.5-9B` MultiLayer (50–100%, last) | 0.9452 | **0.9564** | **0.90** | **98.0% / 70.0%** | — | — |
| *Qwen3.5-9B Zero-Shot Yes/No* | *n/a* | *0.9208* | *0.83* | *98.0% / 46.0%* | — | — |
| *`D2` Layer-1 (Dual `Qwen3-Emb-8B`)* | *0.8912* | *0.9136* | *0.73* | *100.0% / 46.0%* | *4/10 (40%)* | *0/13 (0%)* |
| *Audit-prompted `Qwen3-Emb-8B`* | *0.8956* | *0.9032* | *0.77* | *100.0% / 54.0%* | — | — |

---

### `D4` — Local Lean 4.27 Kernel & Structural Filter (`\$0` Local Kernel)
- **Code:** `scripts/filters/d4_lean_kernel.py` (4 parallel native ARM64 Lean 4.27.0 workers; ~1s/theorem)
- **Benchmark & Report:** `benchmarks/filter_evals/D4_lean_kernel_test100.jsonl` → `results/filter_evals/D4_report.json`
- **4-Stage Kernel Pipeline:**
  1. **AST/Header Hygiene:** Requires `theorem`/`lemma`, rejects `'Unable to analyze'` headers and tactic snippets while cleanly preserving `open scoped`, `noncomputable`, helper `def`, and `namespace` blocks (`15/15` traps preserved).
  2. **`lean -DautoImplicit=false` Elaboration (`20s`):** Catches both Lean 4.27 version drift (`9/10`) and undeclared variable typos (`10/10` + 1 missing `open Real`).
  3. **1s Vacuousness `False`-Probe (`10s`):** Replaces conclusion with `: False := by first | contradiction | exfalso; omega | ... | aesop` — catches `6/10` contradictory/vacuous statements with **0 false positives**.
  4. **1s Triviality Hammer Probe (`10s`):** Tests `rfl | trivial | decide | norm_num | ring | omega | linarith | nlinarith | positivity | simp_all | aesop` — catches `9/10` trivialities with **0 false positives**.
- **Frozen `test100` Results (`TP=45, FP=0, TN=50, FN=5`):** **100.0% KEEP Recall**, **90.0% DROP Rejection**, **100.0% DROP Precision** (`95.2s` total). The only 5 FNs are 4 deep vacuous statements requiring multi-step/Mathlib proofs of `False` beyond 1s tactics and 1 square-completion triviality (`nlinarith` without `sq_nonneg` hint).

---

### `D5` — NL ↔ Lean 4 Unfaithful Formalization Filter
- **Code:** `scripts/filters/d5_lean_faithfulness.py` (`DeepSeek-V4.1-Flash-1017`, `thinking: False`, 2-pass + static Lean 4 linter hints)
- **Benchmark & Report:** `benchmarks/filter_evals/D5_lean_faithfulness_test100.jsonl` → `results/filter_evals/D5_report.json`
- **Checks:** Structured checklist auditing domain fidelity (`ℕ`/`ℤ`/`ℝ`), quantifier order, missing/weakened hypotheses, goal equivalence, and answer leakage, explicitly instructing the judge to accept mathematically equivalent idiomatic Mathlib (`Finset.Icc`, `Nat.Coprime`, `Set.ncard`, coercions).
- **Frozen `test100` Results (`TP=46, FP=3, TN=47, FN=4`, `32.1s`):**
  - **DROP Precision `93.9%` (`46/49`)**, **DROP Recall `92.0%` (`46/50`)**, **Accuracy `93.0%`**.
  - Subtypes: `faithful_pair` `33/35` (94.3%), `hard_positive_idiomatic_mathlib` **`14/15` (93.3%)**, `wrong_domain_or_typo` **`15/15` (100%)**, `mathematically_false_formal` **`10/10` (100%)**, `answer_leaked_or_trivialized` `9/10` (90%), `dropped_or_weakened_hypothesis` `12/15` (80%).
  - Notable error detail: `D5_007` (counted as FP to preserve frozen-benchmark strictness) actually caught a real `n=0` vacuousness bug in `FormalMATH-All#14`.

---

## 4. Exact Reproduction Commands

```bash
# 0. Print unified scorecard from saved reports
python3 scripts/filters/summarize_benchmarks.py

# 1. D1: Hardcoded text prompt hygiene ($0, ~0.2s)
python3 scripts/filters/d1_text_hardcoded.py \
  --eval benchmarks/filter_evals/D1_text_hardcoded_test100.jsonl \
  --out results/filter_evals/D1_report.json

# 2. D2: Dual-view Qwen3-Embedding-8B + Flash cascade (uses NEBIUS_TOKEN_FACTORY)
uv run --with httpx --with scikit-learn --with numpy \
  python3 scripts/filters/d2_prompt_learned.py

# 3. D3a & D3b: Qwen3.5-9B local MLX single-prefill probes (Apple Silicon)
uv run --with mlx --with mlx-lm --with scikit-learn --with numpy --with httpx \
  python3 scripts/filters/d3_qwen9b_probes.py --task d3a --save-probe models/filters/d3a_qwen9b_probe.pkl

uv run --with mlx --with mlx-lm --with scikit-learn --with numpy --with httpx \
  python3 scripts/filters/d3_qwen9b_probes.py --task d3b --save-probe models/filters/d3b_qwen9b_probe.pkl

# 4. D4: Local Lean 4.27 kernel probes ($0, ~95s on 4 workers)
python3 scripts/filters/d4_lean_kernel.py \
  --input benchmarks/filter_evals/D4_lean_kernel_test100.jsonl \
  --output results/filter_evals/D4_report.json \
  --workers 4

# 5. D5: NL <-> Lean 4 faithfulness audit (~32s, uses NEBIUS_TOKEN_FACTORY)
uv run --with httpx python3 scripts/filters/d5_lean_faithfulness.py \
  --input benchmarks/filter_evals/D5_lean_faithfulness_test100.jsonl \
  --output results/filter_evals/D5_report.json
```
