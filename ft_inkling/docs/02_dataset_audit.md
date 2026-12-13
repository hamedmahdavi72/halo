# Phase 2A — 23-Dataset Quality Audit (1,150 Random Samples)

Open math and Lean 4 datasets on HuggingFace vary wildly in actual data quality. Before choosing any prompt or trace source, we ran a systematic, zero-download empirical audit across **23 permissive-license (Apache-2.0 / MIT / CC-BY-4.0) datasets** — sampling **50 uniform random rows per dataset (`1,150` rows total)** via HTTP-Range Parquet reads (`scripts/audit/sample_datasets.py`, `scripts/audit/sample_parquet.py`).

Every sample was audited with:
1. **Local Lean 4.27.0 kernel compilation** (`scripts/audit/audit_lean_kernel.py`) on all 500 Lean rows.
2. **Programmatic text & trace forensics + 13-gram `IMO-Bench v2` contamination scan** (`scripts/audit/audit_text_programmatic.py`) on all 650 Text Olympiad rows.
3. **Group-specific LLM rubric grading** (`DeepSeek-V4.1-Flash-1017`, `thinking: False`) tailored to each of the 4 data groups (`scripts/audit/audit_rubric_llm.py`, `scripts/audit/recheck_traces_clean.py`), followed by manual inspection of verbatim failure examples to verify zero judge-clipping artifacts.

---

## 1. The Four Group-Specific Audit Rubrics

| Group | Criteria Audited | Pass Definition (`CLEAN`) |
| :--- | :--- | :--- |
| **1. Lean 4 Prompts** | Local Lean 4.27 elaboration; NL↔Lean faithfulness (`0–2`); non-vacuousness & soundness (`0–2`); non-triviality (`0–2`); prompt cleanliness (`0–1`). | Faith ≥ 1, Sound = 2, Diff ≥ 1, Clean = 1. |
| **2. Lean 4 Proof Traces** | Local Lean 4.27 full-proof pass (0 `sorry`/`admit`/`axiom`); completeness (`0–2`); modularity (`have >= 2`, `0–2`); difficulty (`0–2`). | Sound = 2, Mod ≥ 1, Diff ≥ 1. |
| **3. Text Olympiad Prompts** | Self-containedness (`0–2`, zero missing diagrams); well-posedness (`0–2`, clean LaTeX/no exam dumps); GT answer sanity (`0–2`); Olympiad difficulty (`0–2`). | Self = 2, Well = 2, GT ≥ 1, Diff ≥ 1. |
| **4. Text Traces & Verifiers** | Full prompt cleanliness (`0–2`) + `IMO-Bench v2` 13-gram check; SFT token window (`0.5k–16k` est tok), closed `</think>`, tail 3-gram uniqueness (`>= 0.70`); rigor / ProcessBench label accuracy (`0–2`). | Clean prompt, rigorous math/label, SFT-compatible length & hygiene. |

---

## 2. Empirical Results Across All 23 Datasets

### Group 1: Lean 4 Prompts & Formal Statements (`50` random rows each)

| Dataset (HF ID) | License | Size | Lean 4.27 Compile | Rubric Clean | Diff (0–2) | Main Failure Modes Observed | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `ChristianZ97/NuminaMath-LEAN-satp-v4.27` | Apache-2.0 | 75k | **100% (50/50)** | **72%** | **1.53** | 11/50 opaque/mismatched, 9/50 vacuous/false (no NL paired) | **KEEP (apply D4 kernel + vacuousness filter)** |
| `project-numina/NuminaMath-LEAN` | Apache-2.0 | 104k | 90% (45/50) | 58% | **1.51** | **19/50 unfaithful NL↔Lean**, 10/50 vacuous/false, 8/50 answer leaked | **KEEP (filter via D4 + D5 faithfulness)** |
| `SphereLab/FormalMATH-All` | MIT | 5.5k | 80% (40/50) | 54% | **1.63** | **19/50 unfaithful autoformalization**, 8/50 vacuous/false | **FILTER HARD (high difficulty, noisy autoform)** |
| `banach1729/goedel-workbook-lean427` | Apache-2.0 | ~25k | **94% (47/50)** *(proofs)* | 60% | 0.74 | 16/50 trivial 1-liners, 6/50 unfaithful | **KEEP (drop 1-liners via D4 hammer)** |
| `internlm/Lean-Workbook` | Apache-2.0 | 25k | 88% (44/50) | 50% | 0.78 | **21/50 trivial**, 17/50 unfaithful, 10/50 broken NL | **DROP / low priority** |
| `phanerozoic/Lean4-Mathlib` | Apache-2.0 | 232k | N/A | 34% | 0.34 | **35/50 (70%) are `def`/plumbing, not theorems** | **DROP** |

**Concrete Group 1 bugs inspected:**
- `NuminaMath-LEAN #3`: NL refers to decimal digits $\overline{ESCAPE}$; formal statement reversed digits to `EPACSE` and leaked answer `319`.
- `NuminaMath-LEAN-satp-v4.27 #11` (`other_151930`): `v1, v2` left undeclared; Lean's default `autoImplicit true` silently quantified over them, making `d / v2 = 7.2` mathematically false despite compiling cleanly.
- `FormalMATH-All #7`: Power series $\frac{1}{1-x-x^2-x^3} = \sum a_n x^n$ quantified over **all** $x \in \mathbb{R}$ (divergent → vacuous hypothesis).
- `Lean-Workbook #6`: *"Demonstrate $0.\overline{9} = 1$"* formalized trivially as `9/9 = 1`.

---

### Group 2: Lean 4 Proof Traces & Artifacts (`50` random rows each)

| Dataset (HF ID) | License | Size | Lean 4.27 Proof Pass | Rubric Clean | `have >= 2` Modular | Main Failure Modes Observed | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `iiis-lean/NuminaMath-LEAN-Proof-Artifacts` | Apache-2.0 | 36.7k | **58% (29/50)** | **68%** | **66% (33/50)** | 0/50 trivial; 42% fail Lean 4.27 due to Mathlib drift (`List.range_add`, `ring_nf`) | **STRONG KEEP (filter by Lean 4.27 pass)** |
| `kfdong/STP_Lean_0320` | MIT | 3.26M | 50% (25/50) | 46% | 62% (31/50) | 50% fail Lean 4.27 (`le_div_iff`, old `BigOperators` `in`); synthetic/weird conjectures | **FILTER HARD** |
| `FrenzyMath/Herald_proofs` | Apache-2.0 | 44.5k | **0% (0/50)** | 52% | 2% (1/50) | `header` column literally contains `'Unable to analyze'` + deprecated imports + 22/50 1-liners | **DROP** |
| `leanpolish-anon/lean-proof-compression` | Apache-2.0 | 20.8k | N/A | **0% (0/50)** | 0% | Not full proofs — raw 1-line tactic diff snippets (`<;> ring_nf`, `<;> simp`) | **DROP** |

---

### Group 3: Text Olympiad Prompts & Tasks (`50` random rows each)

| Dataset (HF ID) | License | Size | Rubric Clean | Diff (0–2) | Missing Diag | Bad/Undef Ans | IMO-Bench 13g Hit | Main Failure Modes Observed | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `nvidia/Nemotron-Math-v2` (`high`) | CC-BY-4.0/SA | 2.86M | **80% (40/50)** | 1.32 | 4/50 | 8/50 | **1/50 (2%)** | Undefined vars in answer (`p_i, r_i`), missing `a_0`, occasional missing grid | **TOP KEEP (filter via D1 + D3b/D2 + decontam)** |
| `zwhe99/DeepMath-103K` | MIT | 103k | **78% (39/50)** | 1.40 | 1/50 | 9/50 | 0/50 | ~18% wrong/mismatched `final_answer` (`10∛2` vs `2√5`; single value vs range) | **TOP KEEP (`diff >= 6` + D1/D3b/D2)** |
| `KbsdJames/Omni-MATH` | Apache-2.0 | 4.4k | 74% (37/50) | **1.50** | 6/50 | 11/50 | **2/50 (4%)** | 6/50 missing geometry diagrams; **4% direct `IMO-Bench v2` overlap!** | **KEEP ONLY AFTER STRICT DECONTAM + D1/D2** |
| `DeepStudentLlama/AoPS-Instruct` | MIT | 647k | 74% (37/50) | 1.16 | 2/50 | 11/50 | 0/50 | Occasional missing geometry figures, noisy community solutions | **SECONDARY PROMPT SOURCE** |
| `TamasSimonds/olympiad-proof-problems` | MIT | 39.7k | 70% (35/50) | **1.58** | 6/50 | 15/50 | 0/50 | Double-escaped LaTeX (`\\(`), undefined vars (`c`), sketchy completions | **PROMPTS ONLY (after D1 + D2)** |
| `project-numina/NuminaMath-1.5` | Apache-2.0 | 896k | **50% (25/50)** | **0.98** | 1/50 | **14/50 (28%)** | 0/50 | **32% `cn_k12` trivia**, 28% `answer=None`, Gaokao dumps. Even `valid=Yes` gives only **52% (23/44)** clean! | **DROP (or strictly `olympiads/aops_forum` + filters)** |

**Concrete Group 3 bugs inspected:**
- `Nemotron-Math-v2 #0`: *"Let $G$ be an abelian group with $|G|=n$. Compute $\min \sum \operatorname{ord}(g)$."* Expected answer uses undefined symbols $p_i, r_i, k$.
- `Nemotron-Math-v2 #6` & `#11`: Grid problem with missing numbered grid; recursion $a_n = n + \frac{n-1}{n+1}a_{n-1}$ with missing initial condition $a_0$.
- `DeepMath-103K #12`: Ground-truth answer `10∛2 ≈ 12.6` is mathematically wrong (true value `2√5 ≈ 4.47`).
- `NuminaMath-1.5 #1`: *"List all possible integer roots of $x^3 + a_2 x^2 + a_1 x + 24 = 0$"* (elementary trivia).

---

### Group 4: Text Olympiad Traces & Verifiers (`50` random rows each)

| Dataset (HF ID) | License | Prompt Clean (0–2) | Fits `0.5k–16k` Tok | Med `reasoning` / `content` Tok | Loops | IMO-Bench 13g | Key Empirical Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen/ProcessBench` (`omnimath`) | Apache-2.0 | **1.88** | **100%** | 665 total | 3/50 | 0/50 | **82% (41/50) clean & accurate step-error labels** (40 flawed + 10 correct). Great seed for grading benchmarks & flaw-hunting. |
| `nvidia/Nemotron-SFT-Math-v4` | CC-BY-4.0/SA | 1.64–1.76 | **76% (38/50)** | **3,625 / 336** | **0/50** | **0/50** | Cleanest open CoT pool (`DeepSeek-V4-Pro`, 0 loops, 0 unclosed `<think>`), still needs prompt + GT filtering. |
| `nvidia/OpenMathReasoning` (`cot`) | CC-BY-4.0 | **1.88–1.96** | **100%** | 4,808 total | **6/50 (12%)** | 0/50 | Clean prompts + free `pass_rate_72b_tir`, but **12% QwQ-32B tail looping**. |
| `open-r1/OpenR1-Math-220k` | Apache-2.0 | 1.82 | 98% | 3,792 total | 0/50 | **1/50 (2%)** | Inherits NuminaMath exam junk (`4` MCQ, `6` multi-part, `2` diag, `1` CJK). |
| `nvidia/Nemotron-Math-Proofs-v2` | CC-BY-4.0 | **1.96** *(highest)* | **6% (3/50)** | **31,687 / 345** | 0/50 | **1/50 (2%)** | Highest difficulty (`1.72/2.0`) & **74% verification/grading prompts**, but `reasoning_content` is far too long for 8k–16k LoRA SFT. |
| `nvidia/Nemotron-Math-Proofs-v3-SFT` | CC-BY-4.0 | **1.92** | **0% (0/50)** | **182,846 / 1,829** | 0/50 | 0/50 | **Critical catch:** `reasoning_content` is **33k–323k tokens** (med **183k**)! Unusable raw for SFT, though its **15.8k AoPS proof prompts + 1.8k-tok final proofs (`content`)** are very clean! |
| `nvidia/OpenMathReasoning` (`genselect`) | CC-BY-4.0 | 1.20 | 86% | 633 verdict | 4/50 | 0/50 | Multi-solution meta-selection wrapper; weaker than `ProcessBench` / direct grading tasks. |

---

## 3. Core Audit Takeaway

Even on the **cleanest** open datasets (`Nemotron-Math-v2`, `DeepMath-103K`, `Omni-MATH`, `NuminaMath-LEAN-satp-v4.27`), **20–28% of raw prompts/statements contain real defects** (missing diagrams, undefined answer variables, wrong ground-truth answers, `autoImplicit` bugs, vacuous hypotheses, or unfaithful NL↔Lean formalizations). Moreover, raw open reasoning traces frequently suffer from massive token bloat (`32k–183k`) or looping (`12%`).

Therefore, our strategy is:
1. First, build and benchmark **strict dirty-data filters** (`D1–D5`) to strip out every observed defect and create a clean initial task pool.
2. Later, curate and **generate fresh, concise, verified traces** using strong open frontier teachers (`DeepSeek-V4-Pro`, `Kimi-K3.1-Pro`, `GLM-5.4`) rather than blindly training on noisy open traces.
