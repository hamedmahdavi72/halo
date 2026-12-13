# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`
- Team lead: `@hamedmahdavi72`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `thinkingmachines/Inkling-2-Mini` with Halo on four NVIDIA B200 GPUs using 64k best-fit-decreasing sequence packing and rank-16 low-rank adapters across both attention projections and all 128 routed MoE experts, stopping at Epoch 1 where Olympiad proof generalization peaks. Rather than scaling noisy math corpora, we built a verified curation pipeline combining deterministic regex and undefined-variable AST checks, a dual-view embedding probe with a fast-judge cascade, local single-prefill 9B internal-representation linear probes (0.956 AUROC on subtle dirty prompts and 0.913 AUROC on ProcessBench subtle proof flaws), idea-level diversity clustering with targeted geometry distillation, and dual lexical-plus-embedding leakage removal.

## Result

Measured on NVIDIA B200 (`vllm/vllm-openai:inkling-2-mini`, NVFP4/MXFP8 experts, DSpark-7 speculative decoding, `max_tokens = 65536`, `temperature = 1.0`, `top_p = 0.95`, Gemini 3.1 Pro guideline judge):

- **Post-cutoff 2026 Olympiad suite, all 80 problems (4 seeds):** Pass@4 `72.5% → 77.5%`, `P(7/7)` `60.0% → 63.4%`.
- **Post-cutoff Olympiad contests, 57 problems (4 seeds):** Pass@4 `66.7% → 71.9%`, `P(7/7)` `54.4% → 59.6%`.
- **Full IMO-AnswerBench v2 (400 problems, 1 seed):** Pass@1 `77.25% → 80.00%` (mean tokens cut from 38.2k to 32.0k).
- **Full IMO-GradingBench (1,000 items, 4–5 seeds):** Accuracy `60.46% → 64.67%`.
- **Full IMO-ProofBench v2 (60 problems, seed 101):** Mean `4.08 → 4.07 / 7` (`35` vs. `34` perfect; IMO-hard truncation cut from `100%` to `80%`).
- **Stratified IMO-ProofBench v2 (20 problems, 4 seeds):** Best-of-4 `3.85 → 4.90 / 7`, Geometry `2.80 → 3.50 / 7` (solved set `11/20 → 14/20`).

## How to reproduce

```bash
torchrun --nproc_per_node=4 scripts/training/sft/sft.py ft_inkling/configs/inkling2_mini_sft_v3_clean_64k_4xb200.yaml --report_to=none
```

Requires four NVIDIA B200 GPUs (~75 minutes for Epoch 1, checkpoint at step 54). Evaluation runs on two NVIDIA B200 GPUs via `ft_inkling/evals/modal_eval_inkling2_ckpt.py`.

## What it builds on

- `thinkingmachines/Inkling-2-Mini`
- White Circle `Halo` (`competition` branch, `d18283633f241412d888c2d9a3c3858698be38bd`)
- Public Olympiad benchmarks and corpora (IMO-Bench, ProcessBench, DeepMath-103K, Nemotron-Math/Proofs, OlympiadBench, INOI archives, and 2026 post-cutoff public contests)

## Limits

Finished proofs already exceed 95% precision, so remaining IMO-hard misses are 64k-token truncations. Serving requires NVFP4/MXFP8 expert quantization (vLLM rejects BF16 experts for Inkling-2-Mini), which attenuates part of the expert adapter update. Training a second epoch improved short-answer accuracy further but regressed post-cutoff proofs; attention-only LoRA, Lean 4 training, and offline CISPO RL were tested and excluded after failing to outperform one-epoch full-adapter SFT.

## Acknowledgment

- Rules read and accepted by: `@hamedmahdavi72`, `2026-12-13`
