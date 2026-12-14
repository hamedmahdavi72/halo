# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`
- Team lead: `@hamedmahdavi72`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `thinkingmachines/Inkling-2-Mini` with White Circle Halo on four NVIDIA B200 GPUs using 64k best-fit-decreasing sequence packing and rank-16 low-rank adapters (`r=16`, `alpha=32`) across both attention projections and all 128 routed experts, stopping at Epoch 1 (step 54, ~2 hours) where Olympiad proof generalization peaks. Rather than scaling noisy public corpora, we built a modular curation pipeline over 49,042 raw problems combining a pure-Python rule and symbol-consistency screen, local single-prefill Layer-24 linear probes on Qwen3.5-9B (`0.956` AUROC on post-rule subtle dirty prompts, `0.913` AUROC on ProcessBench), fast rubric auditing (`49,042 -> 33,401` clean problems), a base-model difficulty sieve, core proof-idea clustering, cost-aware multi-teacher escalation with two-stage derivation-rigor auditing, RefGrader-style multi-tier proof-grading synthesis with adversarial subtle-flaw mutations, targeted Euclidean geometry distillation, 134 CombiGraph-Vis combinatorics traces, and strict n-gram + dense embedding decontamination. The submitted Epoch-1 run trained on 2,966 curated traces centered on 2,079 informal-math traces (999 short-answer, 663 Olympiad proofs, 417 proof-grading) plus 887 kernel-verified auxiliary formal-math traces.

## Result

Measured on NVIDIA B200 (`vllm/vllm-openai:inkling-2-mini`, 4-bit NVFP4 and 8-bit MXFP8 experts, 7-token speculative decoding, `max_tokens = 65536`, `temperature = 1.0`, `top_p = 0.95`, blind Gemini 3.1 Pro rubric judge):

- **2026 Post-Cutoff Pre-College Olympiad Proofs (`n = 57`, 4 seeds):** `P(7/7)` `54.4% -> 59.6%` (`+5.2` pp, paired bootstrap 95% CI `[+1.3, +9.6]` pp), `Pass@4` `66.7% -> 71.9%` (`+5.2` pp).
- **2026 Post-Cutoff Olympiad + Putnam (`n = 68`, 4 seeds):** `P(7/7)` `56.6% -> 61.8%` (`+5.2` pp, 95% CI `[+1.8, +8.8]` pp), `Pass@4` `69.1% -> 75.0%` (`+5.9` pp).
- **2026 Post-Cutoff All Contests (`n = 80`, 4 seeds):** `P(7/7)` `60.0% -> 63.4%` (`+3.4` pp, 95% CI `[-0.3, +7.2]` pp), `Pass@4` `72.5% -> 77.5%` (`+5.0` pp); 64k truncation cut `37.5% -> 34.7%` and finished-proof precision lifted `96.0% -> 97.1%`.
- **Full IMO-AnswerBench v2 (`n = 400`, 1 seed):** `Pass@1` `77.25% -> 80.00%` (`+2.75` pp; mean tokens trimmed from `38.2k` to `32.0k`).
- **Full IMO-GradingBench (`n = 1,000`, 4–5 seeds):** pooled single-sample 4-class accuracy `60.46% -> 64.67%` (`+4.21` pp); 4-seed ensemble accuracy `60.30% -> 66.40%` (`+6.10` pp), MAE `1.340 -> 1.186`, Pearson `r` `0.823 -> 0.834`, QWK `0.753 -> 0.795`.
- **Full IMO-ProofBench v2 (`n = 60`, 1 seed):** Mean `4.08 -> 4.07 / 7` (`35` vs. `34` perfect; IMO-hard truncation cut from `100%` to `80%`).
- **Stratified IMO-ProofBench v2 (`n = 20`, 4 seeds):** Solved `11/20 -> 14/20`, Best-of-4 `3.85 -> 4.90 / 7`, Geometry `2.80 -> 3.50 / 7`.

## Public Links

- **Public Writeup & PDF Report:** https://huggingface.co/spaces/hamedmahdavi72/halo-olympiad-writeup
- **Fine-Tuned Checkpoint:** https://huggingface.co/hamedmahdavi72/inkling2-mini-halo-olympiad
- **Training Dataset:** https://huggingface.co/datasets/hamedmahdavi72/halo-olympiad-sft-corpus
- **Evaluation Suite:** https://huggingface.co/datasets/hamedmahdavi72/halo-olympiad-postcutoff-eval
- **Sanitized Agent Trajectories:** https://huggingface.co/datasets/hamedmahdavi72/halo-olympiad-trajectories
- **Public X Post:** https://x.com/HamedMahdavi93/status/2132338271111848251

## How to reproduce

```bash
torchrun --nproc_per_node=4 scripts/training/sft/sft.py ft_inkling/configs/inkling2_mini_sft_v3_clean_64k_4xb200.yaml --report_to=none
```

Requires four NVIDIA B200 GPUs (~75 minutes for Epoch 1, checkpoint at step 54). Evaluation runs on two NVIDIA B200 GPUs via `ft_inkling/evals/modal_eval_inkling2_ckpt.py`.

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (Apache-2.0)
- White Circle `Halo` (`competition` branch, `d18283633f241412d888c2d9a3c3858698be38bd`)
- Public Olympiad benchmarks and corpora: IMO-Bench (Luong et al., 2025), ProcessBench (Zheng et al., 2024), DeepMath-103K (He et al., 2025), Nemotron-Math v2 / SFT-Math v4 / Math-Proofs v2–v3, Omni-MATH (Gao et al., 2024), Olympiad Proof Problems, RefGrader (Mahdavi et al., 2025a), CombiGraph-Vis (Mahdavi et al., 2025b), and 2026 post-cutoff public contests.

## Limits

Finished proofs already exceed 95% precision, so remaining IMO-hard misses are overwhelmingly 64k-token truncations. Serving requires NVFP4/MXFP8 expert quantization (vLLM rejects BF16 experts for Inkling-2-Mini), which attenuates part of the expert adapter update. Single-seed full AnswerBench and ProofBench runs carry temperature-1.0 sampling variance, automated proof grading uses Gemini 3.1 Pro (blind rubrics, zero closed-model text distilled), and Epoch-1 shows a modest `-6.3` pp single-sample dip on university-analysis-heavy Simon Marais problems (Pass@4 tied at `91.7%`).

## Acknowledgment

- Rules read and accepted by: `@hamedmahdavi72`, `2026-12-13`
