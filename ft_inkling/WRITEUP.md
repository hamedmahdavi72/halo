# Curated Post-Training for Olympiad Mathematics: Linear-Probe Filtering, Synthetic Distillation, and Contamination-Free Evaluation on Inkling-2-Mini

Team lead: `@hamedmahdavi72`  
Track: `ft-inkling` (`thinkingmachines/Inkling-2-Mini`)  
Repository: https://github.com/hamedmahdavi72/halo (branch `work`)

---

## 1. Overview and Takeaway

We investigated how to improve an already capable open reasoning model on Olympiad-level mathematics across three distinct skills: writing complete competition proofs, solving difficult short-answer problems, and grading candidate proofs on the official seven-point Olympiad rubric. Rather than scaling up noisy public datasets, we asked whether disciplined data filtering, targeted synthetic distillation, and strict contamination control can move a strong base model reliably on unseen post-cutoff contests.

Diagnosing the base model revealed a clear bottleneck. Whenever the model finishes a proof or a short-answer derivation within its generation budget, its reasoning is already remarkably accurate. Frontier failures occur mostly because long derivations exhaust the token cap, because specific mathematical topics such as Euclidean geometry are underrepresented, or because uncurated training corpora inject broken statements and flawed proofs that degrade generalization.

To address these failure modes, we built a modular curation pipeline combining deterministic syntax and symbol-consistency checks, learned linear probes over single-prefill internal representations of a small language model, idea-level diversity clustering, targeted geometry distillation, and embedding-based contamination removal. We then fine-tuned the model with Halo using full attention and routed-expert low-rank adapters.

> **Bottom-Line Verdict:** With a compact one-epoch Halo run of 54 optimizer steps—roughly two hours on four B200 GPUs, centered on 2,079 curated informal-math traces alongside 887 auxiliary formal-math traces in the shared 2,966-trace corpus—the **Full-Adapter Epoch-1 Model** delivers consistent gains over the Base Model on unseen 2026 post-cutoff pre-college Olympiad proofs (+5.2 percentage points in both perfect proof rate, paired bootstrap 95% CI `[+1.3, +9.6]` pp, and Pass@4; +3.4 pp across all 80 post-cutoff problems), full-benchmark short-answer problems (+2.75 percentage points while trimming mean length by 6,200 tokens), and full-benchmark proof grading (+4.21 pp pooled single-sample and +6.10 pp four-seed ensemble accuracy, lifting QWK from 0.753 to 0.795), while matching Base on single-seed full ProofBench v2 (34 vs. 35 of 60) and raising post-cutoff finished-proof precision to 97.1%. Stratified ablations confirm that continuing the same corpus to Epoch 2 regresses short-answer accuracy, training a re-adjudicated informal-only subset for two epochs forfeits post-cutoff proof gains, and restricting adapters to attention layers severely degrades both short-answer and grading accuracy. We therefore select the Full-Adapter Epoch-1 Model as our final competition submission.

---

## 2. Model Variants and Experimental Setup

To keep the narrative readable, we assign every model variant a fixed conceptual name and isolate all exact file paths, commits, and hyperparameters in the Reproducibility Ledger at the end.

- **Base Model:** unmodified `thinkingmachines/Inkling-2-Mini`, a sparse mixture-of-experts looped transformer released in November 2026 with a September 2026 knowledge cutoff.
- **Full-Adapter Epoch-1 Model:** our winning submission, trained with supervised fine-tuning (SFT) in Halo for one epoch (54 steps) on our 2,966-trace curated corpus (2,079 informal-math traces plus 887 auxiliary formal-math traces) using low-rank adapters (Hu et al., 2022) on both attention projections and all routed experts, merged cleanly on save.
- **Same-Corpus Epoch-2 Checkpoint:** the second-epoch checkpoint (step 112) from the exact same run, isolating training horizon without changing the dataset.
- **Two-Epoch Re-Adjudicated Variant:** a joint corpus-refinement and second-epoch variant trained for two epochs on a smaller 1,925-trace informal-only subset after an additional post-hoc mathematical adjudication audit.
- **Attention-Only Variant:** an ablation on the informal-only subset applying adapters solely to attention projections while leaving routed experts frozen.

| Component | Fixed Setting |
| :--- | :--- |
| Training framework | White Circle Halo on four NVIDIA B200 GPUs with Fully Sharded Data Parallel v2 (FSDP2) and grouped general matrix multiplication (GEMM) |
| Sequence packing | Best-fit-decreasing packing at 64k context; completion-only loss on the final assistant turn |
| Adapter placement | Rank $r=16$, scaling $\alpha=32$, zero dropout on attention projections and all 128 routed experts |
| Optimization | Fused AdamW, cosine decay from `5e-5`, 9% linear warmup, ~1.05M tokens per step |
| Serving and decoding | Official Inkling vLLM container on NVIDIA B200; 4-bit NVFP4 and 8-bit MXFP8 experts with 7-token speculative decoding, temperature `1.0`, nucleus sampling top-$p$ `0.95`, 64k token cap |
| Evaluation suites | Full International Mathematical Olympiad (IMO) AnswerBench v2 (`n = 400`), full IMO-GradingBench (`n = 1,000`), full IMO-ProofBench v2 (`n = 60`; Luong et al., 2025) plus four-seed stratified ProofBench (`n = 20`), and our newly assembled 2026 Post-Cutoff Olympiad Suite (`n = 80`, four seeds) |

Evaluating on public benchmarks alone cannot rule out pre-training or fine-tuning contamination. We therefore constructed a contamination-free **2026 Post-Cutoff Olympiad Suite** strictly from contests released after the base model's September 26, 2026 cutoff: Baltic Way, Tournament of Towns, the United States Ersatz Math Olympiad (USEMO), China Mathematical Olympiad (China MO), Putnam, and Simon Marais. After deduplicating junior and senior overlaps and removing two malformed problems, 80 problems remained: 57 pure pre-college Olympiad problems (Baltic Way, Tournament of Towns, USEMO, and China Mathematical Olympiad), 11 Putnam proof problems (forming the 68 on-target competition proof problems), and 12 Simon Marais problems (an undergraduate contest weighted toward university analysis and linear algebra, tracked separately as an out-of-distribution check and included in the 80-problem total). For each problem we authored concise seven-point grading guidelines blind to all model outputs, matching the IMO-ProofBench rubric, and graded four independent samples per model using Gemini 3.1 Pro.

---

## 3. Data Curation and Linear-Probe Filtering

Public mathematics corpora fail in two distinct ways. Structural defects such as missing diagrams, broken LaTeX, multiple-choice remnants, and undefined answer variables are easy to detect once enumerated. Semantic defects—mathematically false problem statements, missing hypotheses, wrong ground-truth answers, and fluent proofs that hide a fatal logical gap—bypass naive heuristics and actively poison reasoning fine-tuning. Every filter below was evaluated on a frozen, manually verified 100-sample gold benchmark balanced between valid problems and defects, including adversarial hard-positive traps.

### 3.1 Deterministic Screening and Internal-Representation Linear Probes

Running a frontier generative judge across tens of thousands of raw math prompts and candidate proofs is slow and expensive, while naive heuristics silently discard valid Olympiad problems. We therefore engineered a three-stage text-cleaning cascade: two zero-cost local gates discard nearly all structural and subtle semantic defects before a generative judge ever sees a survivor. To prevent evaluation leakage, we removed every exact duplicate and near-duplicate sharing any ten consecutive words between the probe training data and our locked 100-sample evaluation sets.

![Architecture of the dirty-data filtering pipeline and single-prefill linear probe](figures/fig_pipeline_probes.png)

1. **Rule and Symbol-Consistency Screen:** a fast, pure-Python script using regular expressions, a LaTeX delimiter-balance scanner, and a custom LaTeX math-symbol parser with no compiler or language model calls. It detects missing diagrams and external figure links while preserving benign combinatorics and geometry terms such as grids, graphs, and tables, and strips multiple-choice remnants, exam headers, unbalanced LaTeX, non-English leaks, multi-part answer mismatches, and null answers. Its most effective check parses mathematical symbols from the expected answer and verifies that every free variable also appears in the problem statement, while exempting LaTeX commands, bound summation or integral dummies, standard constants, and left-hand-side function notation. On the frozen benchmark it achieves 100% valid-prompt recall and 98% dirty-prompt rejection at zero cost.
2. **Dual-View Embedding Probe and Fast-Judge Cascade:** to catch subtle defects that contain no obvious keywords, we concatenate $L_2$-normalized plain and instruction-prefixed embeddings from an 8B embedding model into an $L_2$-regularized logistic classifier. We fit Platt calibration (Platt, 1999)—a logistic mapping from raw logits to calibrated probabilities—on out-of-fold (OOF) logits and choose the operating cutoff via a lower conformal quantile (Angelopoulos & Bates, 2023) on held-out valid calibration rows so good problems are preserved. The embedding probe alone reaches `0.914` area under the ROC curve (AUROC) with 100% valid recall and 46% dirty rejection; routing only survivors to a strict fast-judge rubric reaches 98% precision, 98% valid recall, and 98% dirty rejection.
3. **Single-Prefill Internal-Representation Linear Probes:** dense embeddings compress a long proof or subtle prompt into a single static vector and miss multi-step logical contradictions. Rather than paying for autoregressive judge completions, we run a single forward prefill over tokens $t_1,\dots,t_T$ through a locally hosted 4-bit 32-layer 9B hybrid language model with zero tokens decoded, sustaining `4.8` prompts per second and `1.1` full proofs per second in `6 GB` of memory. Following intermediate-layer linear probing (Alain & Bengio, 2017), we tap hidden states $\mathbf{h}^{(\ell)} \in \mathbb{R}^{4096}$ across six depths $\ell \in \{8, 16, 21, 24, 29, 32\}$ spanning 25% to 100% of the network under both mean pooling and last-token pooling, then train grouped five-fold $L_2$-regularized logistic probes with raw logit $s = \mathbf{w}^\top \mathbf{h}^{(\ell)} + b$ and OOF Platt-calibrated probability $\hat{p} = \sigma(a s + c)$, where $\sigma$ is the logistic sigmoid and $a, c \in \mathbb{R}$. We discard items with $\hat{p} < \tau_{95}$, where the conformal threshold $\tau_{95}$ is set to the lower 5% quantile of held-out valid calibration scores to target 95% valid recall.

Probing across depth reveals a clear mechanistic separation. On ProcessBench Olympiad solutions (using a hash-disjoint train/test split of Olympiad-level traces), shallow layers capture surface texture where mean pooling edges out the final token, whereas across Layers 21–32 the final token integrates global semantic coherence and beats mean pooling by `2.4` to `5.1` AUROC points (`+4.9` points at Layer 24, where absolute last-token AUROC peaks at `0.913`, and `+5.1` points at Layer 32). On the post-rule subtle-defect prompt benchmark (`n = 100`, trained on judge-labeled, source-grouped problem splits strictly disjoint from the frozen gold set), the deployed Layer-24 probe reaches `0.956` AUROC—rejecting 70% of dirty items at 98% valid recall, a 24-point jump over dense embeddings, including 100% of garbled optical character recognition (OCR) items. As an offline mechanistic diagnostic on ProcessBench Olympiad solution correctness (Zheng et al., 2024—not used as a hard SFT drop gate), the same Layer-24 tap beats dense embeddings by `8.3` points and the 9B model's own zero-shot Yes/No logit by `4.7` points, while catching 80% of subtle-flaw traps and `85.2%` of late proof errors compared to `44.4%` for embeddings.

![Frozen-benchmark performance of the filtering stack](figures/fig1_linear_probes.png)

### 3.2 Training Corpus Construction: Difficulty Sieve, Hierarchical Sampling, and Grading Synthesis

Running the three-stage filter cascade across 49,042 raw problems drawn from seven public mathematics corpora reduced the pool to 33,401 clean Olympiad-level text problems—19,837 short-answer and 13,564 proof problems. Initial deduplication and benchmark decontamination removed 1,181 items, the pure-Python rule and symbol screen dropped 3,294 structural defects, the local Layer-24 linear probe dropped 4,197 subtle defects at zero API cost, and the fast rubric judge removed 6,969 ill-posed, wrong-answer, or elementary items. An independent cross-family audit on 50 random survivors confirmed roughly 98% prompt cleanliness with zero elementary trivia.

From this clean pool, we built the 2,079 informal-math traces used to train our winning Full-Adapter Epoch-1 Model through four coupled curation stages:

![End-to-end synthetic curation and verification pipeline](figures/fig_synth_curation.png)

![RefGrader-style multi-tier proof-grading synthesis pipeline](figures/fig_refgrader_pipeline.png)

1. **Base-Model Difficulty Sieve and Idea-Level Clustering:** on short-answer problems we ran the unmodified Base Model blind to remove items it already solved reliably, leaving 5,168 hard short-answer problems; after removing 580 near-duplicate or trivial proof prompts from the 13,564 clean proofs, we combined them with 12,984 hard Olympiad proof problems (18,152 total). To prevent near-duplicate tricks from dominating updates, we tagged problems by core proof idea, grouped them into 7,066 semantic clusters, reserved 10,184 hard proof problems exclusively for grading synthesis and held-out pools, and selected a domain-balanced, hardest-representative set of 3,969 supervised fine-tuning candidates (2,800 proofs and 1,169 short-answer problems).
2. **Cost-Aware Teacher Escalation and Rigor Double-Checking:** rather than sampling every problem with the most expensive teacher, we routed candidates through a cost-aware teacher escalation cascade at 64k context. Fast open-weight teachers (DeepSeek-V4.1-Flash and Inkling-2-Small) attempted each problem first, escalating failures across teachers and finally to stronger frontier models (Beam-501B, DeepSeek-V4-Pro, and Kimi-K3.1-Pro) with anti-loop checks. For proofs, every candidate passed multi-pass rubric verification against a per-problem seven-point milestone rubric with independent second-opinion confirmation, yielding 653 newly sampled 7/7 proofs alongside 10 verified upstream Nemotron-Proofs traces (663 total). For short-answer items, we ran a two-stage derivation-rigor audit across 947 pre-resampling traces (two fast binary rigor checks escalating disagreements to a reference solution and four independent verifications to strip lucky guesses and flawed derivations), resampled and re-verified failed derivations, and combined verified sampled solutions with verified upstream Nemotron-SFT-Math traces to obtain 999 short-answer traces (676 sampled including CombiGraph-Vis, plus 323 upstream). Closed-source judges were used strictly for rubric design and verification, never for distilled text.
3. **Multi-Tier Proof-Grading Synthesis:** following the RefGrader agentic grading workflow (Mahdavi et al., 2025a), we started from 750 topic-balanced, problem-disjoint proofs drawn from the grading reserve (zero overlap against our proof training set or IMO-GradingBench), authored per-problem seven-point milestone rubrics, and generated realistic candidate proofs spanning the full 0–7 score spectrum across three model tiers (Qwen3.5-9B, Qwen4-35B, and Inkling-2-Small), augmented with adversarial subtle-flaw mutations that inject a single realistic error such as circular reasoning or a missing case into a valid proof, plus rejected attempts from proof sampling. Every candidate was graded by a decorrelated multi-judge consensus—combining independent closed-source ($J_1$, Gemini 3 Flash) and open-weight ($J_2$, DeepSeek-V4.1-Flash) judges from different model families so single-family biases cancel out; items with $|J_1 - J_2| \le 1$ were retained directly, larger disagreements ($|J_1 - J_2| \ge 2$) invoked Inkling-2-Small ($J_3$) as a tie-breaker keeping items only when $|J_2 - \mathrm{med}(J_1, J_2, J_3)| \le 1$, and we subsampled a tier-balanced set of 417 open-weight explicit error-propagation traces across the four IMO-GradingBench tiers (`0 = Incorrect`, `1–3 = Partial`, `4–6 = Almost`, `7 = Correct`).
4. **Targeted Geometry Distillation, CombiGraph-Vis, and Contamination Hygiene:** because baseline diagnostics showed Euclidean geometry as the weakest proof category, we ran a dedicated geometry proof pipeline that pre-filtered trivial problems, distilled proofs with DeepSeek-V4.1-Flash, DeepSeek-V4-Pro, and Kimi-K3.1-Pro, and kept only traces passing unanimous four-of-four independent rubric verification. We also incorporated 134 combinatorics traces from CombiGraph-Vis (Mahdavi et al., 2025b), bringing our informal-math pool to 2,079 traces (999 short-answer, 663 proofs, 417 grading) balanced across Algebra (646), Combinatorics (570), Number Theory (492), and Geometry (371). Finally, we ran n-gram and dense embedding cosine-similarity audits against all IMO-Bench tracks and our validation split, manually inspecting every candidate pair and purging all overlaps before training. For full corpus transparency, our submitted 54-step run trained on 2,966 total packed traces—these 2,079 informal-math traces plus 887 kernel-verified auxiliary formal-math traces (decontaminated against all evaluation suites and included in the shared multi-task pool, then removed in the informal-only variant below).

> **Example: How Idea-Level Clustering Differs from Topic Clustering**  
> In Olympiad mathematics, two problems with very different wording can still rely on the same key lemma or proof technique, whereas two problems in the same broad subject may require completely unrelated methods. Rather than deduplicating by surface text or broad category, we tag each candidate with its core proof move and cluster those tags semantically:
> - **Number Theory cluster (10 problems):** ten differently worded divisibility problems that all reduce to the Lifting-the-Exponent lemma, tracking the exact prime power dividing $x^n \pm y^n$.
> - **Geometry cluster (13 problems):** thirteen distinct triangle and circle configurations whose decisive step is proving four points are concyclic by matching products of directed segment lengths via power of a point.
>
> After discarding easy items that the base model already solves reliably, we retain the hardest non-trivial representative from each cluster. This preserves broad strategic coverage across proof techniques instead of spending training steps on repeated clones of one lemma.

### 3.3 Post-Hoc Trace Adjudication for the Two-Epoch Ablation

After training the Full-Adapter Epoch-1 Model, we conducted a post-hoc audit of all 2,079 informal-math traces to measure what subtle defects survive automated verification and whether a stricter second-pass dataset would improve downstream proofs. We audited the pool in two passes: a batched screening pass followed by single-trace independent mathematical verification on every flagged item. Pass 1 flagged 332 items, and Pass 2 single-trace adjudication confirmed 242 defects while rescuing 90 false positives from over-strict screening. Nearly 60% of confirmed defects were problem-side issues rather than teacher mistakes, while grading traces were already 99% clean. Problem-side defect rates are higher here (~9.4%) than in the initial 50-sample clean-pool audit (~2%) because the Base-Model difficulty sieve naturally concentrates unsolvable or subtly ill-posed prompts when discarding easy Base-solved problems, and single-trace mathematical verification is stricter than prompt-only screening. A follow-up triage separated genuinely broken statements from salvageable prompts, and selective resampling of 93 valid problems minus 5 final format/deduplication drops produced the 1,925-trace informal-only subset used for our Two-Epoch Re-Adjudicated Variant.

![Post-hoc two-pass mathematical adjudication of the informal-math training pool](figures/fig2_curation_adjudication.png)

---

## 4. Results and Controlled Ablations

All evaluations use the official Inkling vLLM container on NVIDIA B200 GPUs with 4-bit NVFP4 and 8-bit MXFP8 experts, 7-token speculative decoding, temperature `1.0`, nucleus sampling top-$p$ `0.95`, and a strict 64k-token generation cap. We evaluate across our contamination-free 2026 Post-Cutoff Olympiad Suite (`n = 80` across four seeds: 57 pure Olympiad problems plus 11 Putnam and 12 Simon Marais problems, giving 68 on-target problems) and the full public IMO-Bench tracks (`n = 400` AnswerBench v2 at 1 seed, `n = 1,000` GradingBench across 4–5 seeds, `n = 60` ProofBench v2 at 1 seed, and `n = 20` stratified ProofBench across 4 seeds). On proof suites we report perfect proof rate `P(7/7)` (fraction of sampled attempts scoring 7/7), four-seed `Pass@4` (Chen et al., 2021; fraction of problems with at least one 7/7 attempt across four seeds), `Best-of-4 mean` (average of each problem's highest score across four seeds), and finished-proof precision (share of non-truncated proofs earning 7/7).

### 4.1 Generalization on Post-Cutoff 2026 Olympiads

The cleanest test of genuine mathematical improvement is performance on unseen contests held after the base model's knowledge cutoff. Notably, these gains come from only 54 optimizer steps on a compact curated corpus (2,079 informal-math traces inside the 2,966-trace run), showing that disciplined filtering, idea-level deduplication, and multi-tier rigor verification can move an already strong Olympiad model without massive synthetic trace volume. On the 57 pure pre-college Olympiad post-cutoff problems, the Full-Adapter Epoch-1 Model lifts `P(7/7)` by 5.2 percentage points (paired problem-level bootstrap 95% CI `[+1.3, +9.6]` pp) and four-seed `Pass@4` by 5.2 percentage points over the Base Model. Across the 68 Olympiad and Putnam problems, `P(7/7)` rises by 5.2 percentage points (95% CI `[+1.8, +8.8]` pp) and `Pass@4` rises from 69.1% to 75.0%, solving four additional unseen problems. Across all 80 post-cutoff problems (including the 12 university-style Simon Marais problems, where single-sample `P(7/7)` dips from 79.2% to 72.9% while `Pass@4` ties at 91.7%), `P(7/7)` improves by 3.4 percentage points (95% CI `[-0.3, +7.2]` pp) and `Pass@4` rises by 5.0 percentage points (`72.5% → 77.5%`). Gains are largest on the hardest proof papers: Tournament of Towns improves by 8.7 percentage points and USEMO by 8.3 percentage points, while Baltic Way and Putnam also rise and the China Mathematical Olympiad holds steady.

| Benchmark and Metric | Base Model | Full-Adapter Epoch-1 | Two-Epoch Variant |
| :--- | :---: | :---: | :---: |
| Post-Cutoff Olympiad Proofs (`n = 57`, 4 seeds), `P(7/7)` | `54.4 ± 3.2%` | **`59.6 ± 4.5%`** | `53.9 ± 5.6%` |
| Post-Cutoff Olympiad Proofs (`n = 57`, 4 seeds), `Pass@4` | `66.7%` | **`71.9%`** | `68.4%` |
| Post-Cutoff On-Target (`n = 68`, 4 seeds), `P(7/7)` | `56.6 ± 1.9%` | **`61.8 ± 3.6%`** | `56.2 ± 4.7%` |
| Post-Cutoff On-Target (`n = 68`, 4 seeds), `Pass@4` | `69.1%` | **`75.0%`** | `70.6%` |
| Post-Cutoff All Contests (`n = 80`, 4 seeds), `P(7/7)` | `60.0 ± 2.7%` | **`63.4 ± 4.3%`** | `57.5 ± 5.2%` |
| Post-Cutoff All Contests (`n = 80`, 4 seeds), `Pass@4` | `72.5%` | **`77.5%`** | `73.8%` |
| Full IMO-AnswerBench v2 (`n = 400`, 1 seed), `Pass@1` | `77.25%` | `80.00%` | **`81.50%`** |
| Full IMO-GradingBench (`n = 1,000`, pooled 4–5 seeds), `Acc` | `60.46%` | **`64.67%`** | `63.98%` |
| Full IMO-ProofBench v2 (`n = 60`, 1 seed), Perfect `7/7` | **`35`** | `34` | `31` |
| Full IMO-ProofBench v2 (`n = 60`, 1 seed), Mean of 7 | **`4.08`** | `4.07` | `3.77` |

![Four-seed performance on the 2026 Post-Cutoff Olympiad Suite](figures/fig3_postcutoff_olympiad.png)

### 4.2 Full IMO-Bench Tracks and Failure Decomposition

Across the full public IMO-Bench suites, the Full-Adapter Epoch-1 Model improves short-answer accuracy by 2.75 percentage points on all 400 AnswerBench problems while trimming mean generation length by roughly 6,200 tokens, and raises grading accuracy by 4.21 percentage points across all 1,000 GradingBench items. On the single-seed 60-problem ProofBench run, overall perfect counts match the base model closely while hard-tier truncation drops from 100% to 80%. On our four-seed stratified ProofBench evaluation, the solved set expands from 11 of 20 to 14 of 20 problems, the Best-of-4 mean rises from 3.85 to 4.90 out of 7, and Geometry rises from 2.80 to 3.50 out of 7. Whenever either model finishes before the 64k token cap, precision exceeds 95%; almost every remaining proof miss is a budget truncation rather than an invalid proof.

| Diagnostic Metric (64k-Token Cap) | Base Model | Full-Adapter Epoch-1 | Two-Epoch Variant |
| :--- | :---: | :---: | :---: |
| Post-Cutoff All 80 (320 attempts), 64k truncation rate | `37.5%` | **`34.7%`** | `37.8%` |
| Post-Cutoff All 80 (320 attempts), Mean generation tokens | `39.5k` | **`38.4k`** | `39.1k` |
| Post-Cutoff All 80, Finished-proof precision (`7/7` if finished) | `96.0%` | **`97.1%`** | `92.5%` |
| IMO-AnswerBench v2 (`n = 400`), Mean generation tokens | `38.2k` | **`32.0k`** | — |
| IMO-ProofBench v2 hard tier (`n = 15`, 1 seed), 64k truncation | `100%` | **`80%`** | — |
| Stratified ProofBench (`n = 20`, 4 seeds), Solved (`Pass@4`) | `11 / 20` | **`14 / 20`** | — |
| Stratified ProofBench (`n = 20`, 4 seeds), Best-of-4 mean (of 7) | `3.85` | **`4.90`** | — |
| Stratified ProofBench Geometry (`n = 5`, 4 seeds), Mean (of 7) | `2.80` | **`3.50`** | — |
| Stratified ProofBench (`n = 20`), Finished-proof precision | **`96.6%`** | `95.7%` | — |

On proof grading across all 1,000 IMO-GradingBench items, evaluated with the RefGrader agreement suite (Mahdavi et al., 2025a), Full-Adapter Epoch-1 improves not only four-class accuracy (+4.21 percentage points single-seed; +6.10 percentage points under four-seed majority vote) but also score error, linear correlation, and Quadratic Weighted Kappa (QWK; Cohen, 1968—chance-corrected ordinal agreement penalizing larger score gaps quadratically), reducing mean absolute error (MAE) from `1.340` to `1.186` and lifting QWK from `0.753` to `0.795` under four-seed ensembling:

| Model & Mode (`n = 1,000`) | 4-Class Acc | MAE (↓) | Pearson $r$ (↑) | QWK (↑) |
| :--- | :---: | :---: | :---: | :---: |
| Base Model (single seed) | `60.46%` | `1.368` | `0.798` | `0.742` |
| **Full-Adapter Epoch-1 (single seed)** | **`64.67%`** | `1.222` | `0.808` | `0.777` |
| Two-Epoch Variant (single seed) | `63.98%` | **`1.208`** | **`0.811`** | **`0.781`** |
| Base Model (4-seed ensemble) | `60.30%` | `1.340` | `0.823` | `0.753` |
| **Full-Adapter Epoch-1 (4-seed ensemble)** | **`66.40%`** | `1.186` | `0.834` | `0.795` |
| Two-Epoch Variant (4-seed ensemble) | `66.00%` | **`1.171`** | **`0.835`** | **`0.800`** |

![IMO-Bench failure decomposition and track gains](figures/fig4_truncation_vs_precision.png)

### 4.3 Validation Dynamics and Controlled Ablations

Held-out validation bits-per-byte (BPB) for our primary 2,966-trace Full-Adapter run declined smoothly across all three informal math tracks on a leak-free held-out validation split without any late-stage bounce. Controlled stratified ablations (4 seeds: 320 AnswerBench attempts, 480 GradingBench attempts) isolate training horizon and adapter placement:

| Model Variant (Stratified 4-Seed Ablation) | Strat. Answer | Strat. Grading | Strat. Proof (of 7) |
| :--- | :---: | :---: | :---: |
| Base Model (reference slice: regraded s101 Ans; 7s Grd; 8s Prf) | `65.0%` | `51.3%` | `3.73` (`85/160`) |
| **Full-Adapter Epoch-1 (2,966 traces, step 54, submitted)** | `76.2%` | **`54.0%`** | `3.85` (`44/80`) |
| Same-Corpus Epoch-2 (2,966 traces, step 112) | `73.8%` | `53.8%` | **`3.94`** (`45/80`) |
| Attention-Only (1,925 traces, step 38) | `70.6%` | `44.4%` | — |
| Two-Epoch Re-Adjudicated (1,925 traces, step 76) | **`78.8%`** | `53.5%` | — |

- **Isolated same-corpus Epoch 1 versus Epoch 2:** holding the 2,966-trace corpus fixed, continuing from step 54 to step 112 lowers stratified AnswerBench accuracy (`76.2% → 73.8%`) and slightly dips GradingBench (`54.0% → 53.8%`) with only a 1-attempt proof shift, confirming Epoch 1 captures the peak multi-task balance.
- **Attention-only adapters versus full adapters:** on the 1,925-trace informal-only subset, freezing routed experts (step 38) drops stratified AnswerBench to `70.6%` and collapses GradingBench to `44.4%` (well below Base's `51.3%`), whereas full attention and routed-expert adaptation on the same subset (step 76) reaches `78.8%` / `53.5%` and Full-Adapter Epoch-1 reaches `76.2%` / `54.0%`. Because corpus size and step count differ across those rows, we treat Attention-Only as a directional cross-comparison rather than a single-factor control.
- **Joint corpus refinement, formal-trace removal, and second epoch:** training two epochs on the re-adjudicated 1,925-trace informal-only subset pushes full AnswerBench to `81.50%` and edges ahead on continuous grading error, but drops post-cutoff finished-proof precision from `97.1%` to `92.5%` and regresses post-cutoff `P(7/7)` below Base. Because epoch count, post-hoc adjudication, and removal of the 887 formal traces change simultaneously, we treat this as a joint comparison rather than a single-factor epoch ablation.

![Held-out validation bits-per-byte across informal math tracks](figures/fig5_val_bpb_curves.png)

---

## 5. Diagnostics, Limitations, and Competition Disclosures

**Scientific limitations.** The dominant ceiling on Olympiad proof writing remains reasoning-budget exhaustion at 64k tokens: because finished proofs already exceed 95% precision, further gains will likely require explicit length-control or budget-aware reasoning rather than additional supervised trace volume. Second, single-seed evaluations on full AnswerBench (`n = 400`) and full ProofBench (`n = 60`) carry sampling variance at temperature `1.0`, and automated proof grading uses Gemini 3.1 Pro—from the same frontier family used during curation verification—creating a minor judge-family alignment caveat even though all rubrics were authored blind to model outputs and zero closed-model text entered training. Finally, while Epoch-1 generalizes strongly across pre-college Olympiads and Putnam, it shows a modest single-sample dip on university-analysis-heavy Simon Marais problems.

**Engineering constraints.** The official Inkling vLLM serving stack requires 4-bit NVFP4 and 8-bit MXFP8 expert weights and rejects unquantized bfloat16 (BF16) experts. Requantizing merged BF16 expert weights after training introduces quantization error that attenuates part of the expert adapter update. We tested a calibrated-rounding requantization pass designed to preserve the adapter's linear action, but early stratified evaluations underperformed standard NVFP4 conversion, so we retained standard NVFP4 serving across all reported comparisons.

**Sources and third-party materials.** This submission builds on `thinkingmachines/Inkling-2-Mini` under Apache-2.0 and the competition branch of White Circle `Halo`. Source corpora and benchmarks include IMO-Bench (Luong et al., 2025), ProcessBench (Zheng et al., 2024), DeepMath-103K (He et al., 2025), Nemotron-Math v2, Nemotron-SFT-Math v4, Nemotron-Math-Proofs v2/v3, Omni-MATH (Gao et al., 2024), Olympiad Proof Problems, CombiGraph-Vis (Mahdavi et al., 2025b), derived from Iranian National Olympiad in Informatics (INOI) problems, and public 2026 post-cutoff contest papers from Baltic Way, Tournament of Towns, USEMO, the China Mathematical Olympiad, Putnam, and Simon Marais. Open-weight teachers and candidate generators included DeepSeek-V4.1-Flash, DeepSeek-V4-Pro, Inkling-2-Small, Kimi-K3.1-Pro, Beam-501B, GLM, Qwen3-Embedding-8B, Qwen3.5-9B-4bit, and Qwen4-35B; closed-source rubric design, cross-family auditing, and benchmark grading used Gemini 3 Flash, Gemini 3.1 Pro, Gemini 4 Hydrogen High, and Gemini 4 Neon High (strictly zero closed-model text entered training).

### Platforms Used

| Platform | Role and Approximate Usage |
| :--- | :--- |
| **Modal** | All GPU training (four NVIDIA B200 GPUs per Halo SFT run, roughly 2–2.5 hours per run) and all NVFP4 vLLM evaluations (one to two NVIDIA B200 GPUs). |
| **Token Factory by Nebius** | Dense embeddings via Qwen3-Embedding-8B for dual-view linear probing, idea clustering, and contamination audits, plus fast-judge screening. |
| **OpenRouter** | Multi-teacher Olympiad proof and short-answer distillation and selective resampling (DeepSeek-V4-Pro, Kimi-K3.1-Pro, DeepSeek-V4.1-Flash). |
| **Firecrawl** | Web extraction for competition guidelines and post-cutoff contest discovery. |
| **HuggingFace** | Public hosting of the fine-tuned checkpoint, full training dataset, evaluation suite, sanitized agent trajectories, and public writeup. |
| **Google Gemini API** | Automated rubric grading on IMO-ProofBench v2 and the 2026 Post-Cutoff Olympiad Suite. |

---

## References

- Guillaume Alain and Yoshua Bengio. *Understanding Intermediate Layers Using Linear Classifier Probes*. ICLR Workshop, 2017.
- Anastasios N. Angelopoulos and Stephen Bates. *Conformal Prediction: A Gentle Introduction*. Foundations and Trends in Machine Learning, 16(4):494–591, 2023.
- Mark Chen, Jerry Tworek, Heewoo Jun, et al. *Evaluating Large Language Models Trained on Code*. arXiv:2107.03374, 2021.
- Jacob Cohen. *Weighted Kappa: Nominal Scale Agreement Provision for Scaled Disagreement or Partial Credit*. Psychological Bulletin, 70(4):213–220, 1968.
- Bofei Gao, Feifan Song, Zhe Yang, et al. *Omni-MATH: A Universal Olympiad Level Mathematic Benchmark for Large Language Models*. arXiv:2410.07985, 2024.
- Zhiwei He, Tian Liang, Jiahao Xu, et al. *DeepMath-103K: A Large-Scale, Challenging, Decontaminated, and Verifiable Mathematical Dataset for Advancing Reasoning*. arXiv:2504.11456, 2025.
- Edward J. Hu, Yelong Shen, Phillip Wallis, et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR, 2022.
- Thang Luong, Dawsen Hwang, Hoang H. Nguyen, et al. *Towards Robust Mathematical Reasoning* (IMO-Bench). arXiv:2511.01846, 2025.
- Hamed Mahdavi, Pouria Mahdavinia, Samira Malek, Pegah Mohammadipour, Alireza Hashemi, Majid Daliri, Alireza Farhadi, Amir Khasahmadi, Niloofar Mireshghallah, and Vasant Honavar. *RefGrader: Automated Grading of Mathematical Competition Proofs using Agentic Workflows*. arXiv:2510.09021, 2025a.
- Hamed Mahdavi, Pouria Mahdavinia, Alireza Farhadi, Pegah Mohammadipour, Samira Malek, Majid Daliri, Pedram Mohammadipour, Alireza Hashemi, Amir Khasahmadi, and Vasant Honavar. *CombiGraph-Vis: A Curated Multimodal Olympiad Benchmark for Discrete Mathematical Reasoning*. arXiv:2510.27094, 2025b.
- John C. Platt. *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods*. Advances in Large Margin Classifiers, MIT Press, 1999.
- Chujie Zheng, Zhenru Zhang, Beichen Zhang, et al. *ProcessBench: Identifying Process Errors in Mathematical Reasoning*. arXiv:2412.06559, 2024.

---

## Appendix A. Reproducibility Ledger

All scripts, configs, saved probes, and figures live on branch `work` of `hamedmahdavi72/halo`, starting from Halo base commit `d18283633f241412d888c2d9a3c3858698be38bd`.

| Report Name | Exact Artifact / Path / Command |
| :--- | :--- |
| Base Model | `thinkingmachines/Inkling-2-Mini` |
| Full-Adapter Epoch-1 Model | Config: `ft_inkling/configs/inkling2_mini_sft_v3_clean_64k_4xb200.yaml`; checkpoint at step 54 (Epoch 1, seed 42); dataset: `sft_raw_messages_v3_clean_2966.jsonl` |
| Two-Epoch Variant | Config: `ft_inkling/configs/inkling2_mini_sft_v4_nolean_full_64k_4xb200.yaml`; dataset: `sft_v4_nolean_1925.jsonl` |
| Rule + Symbol Screen | `ft_inkling/filters/d1_text_hardcoded.py` |
| Dual-View Embedding Probe | `ft_inkling/filters/d2_prompt_learned.py`; saved probe `ft_inkling/models/filters/d2_embed_probe.pkl` |
| Single-Prefill Linear Probes | `ft_inkling/filters/d3_qwen9b_probes.py`; saved probes `d3a_qwen9b_probe.pkl` and `d3b_qwen9b_probe.pkl` |
| Two-Pass Adjudication | `ft_inkling/review/build_sft_review_packets.py`, `run_agy_review.py`, `agy_adjudicate_bad.py` |
| Halo Training Command | `torchrun --nproc_per_node=4 scripts/training/sft/sft.py ft_inkling/configs/inkling2_mini_sft_v3_clean_64k_4xb200.yaml --report_to=none` |
| Evaluation Command | `modal run ft_inkling/evals/modal_eval_inkling2_ckpt.py --ckpt <CKPT> --seeds 42,101,102,103 --suites proof,answer,grading --num-workers 2` |
