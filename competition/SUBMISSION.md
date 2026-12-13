# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`
- Team lead: `@hamedmahdavi72`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `thinkingmachines/Inkling-2-Mini` with Halo (`4× B200`, 64k BFD packing, LoRA `r=16, alpha=32` on attention + all 128 routed MoE experts) on a strictly curated `1,925`-trace (`38.65M`-token) Olympiad mathematics dataset covering informal proofs, hard short-answer problems, and 0–7 proof grading. Rather than scaling noisy math corpora, we built a verified four-stage curation pipeline: deterministic regex/AST hygiene (`D1`), dual-view `Qwen3-Embedding-8B` + `DeepSeek-V4.1-Flash` cascade (`D2`), local single-prefill `Qwen3.5-9B` internal-representation linear probes (`D3a/D3b`, `0.9556` AUROC on dirty prompts and `0.9128` AUROC on `ProcessBench` subtle proof flaws), idea-level clustering with targeted geometry distillation, embedding-based eval leakage removal, and a two-pass mathematical adjudication audit that caught `242` defective traces (`59%` broken problem statements), rescued `90` false positives, and resampled `93` valid problems.

## Result

Measured on `NVIDIA B200` (`vllm/vllm-openai:inkling-2-mini`, `NVFP4 + MXFP8`, DSpark-7, `max_tokens = 65536`, `temperature = 1.0`, `top_p = 0.95`, 4 seeds).

- **Post-cutoff 2026 Olympiad suite (69 on-target problems after Sept 26, 2026 cutoff, Gemini 3.1 Pro guideline judge):** `P(7/7)` `58.0% → 62.7%` (`+4.7` pp), `Pass@4` `69.6% (48/69) → 75.4% (52/69)` (`+5.8` pp), mean `4.11 → 4.39 / 7`.
- **Tournament of Towns (20):** `P(7/7)` `57.5% → 66.2%`, `Pass@4` `75.0% → 85.0%`.
- **USEMO (12):** `P(7/7)` `22.9% → 31.2%`, mean `1.60 → 2.19 / 7`.
- **Baltic Way (20):** `P(7/7)` `68.8% → 70.0%`, `Pass@4` `75.0% → 80.0%`.
- **Putnam Olympiad-type (11):** `P(7/7)` `68.2% → 72.7%`, `Pass@4` `81.8% → 90.9%`.
- **China MO (5):** `P(7/7)` `60.0% → 60.0%`, `Pass@4` `60.0% → 60.0%`.
- **Stratified IMO-ProofBench v2 (20 problems, 4 seeds):** Solved set `11/20 → 14/20`, Best-of-4 `3.85 → 4.90 / 7`, Geometry `2.80 → 3.50 / 7` (`95.7%` finished precision).
- **Stratified IMO-AnswerBench v2 (80 problems, 4 seeds):** `76.25%` Pass@1, `93.75%` Pass@4 (mean tokens cut `38.2k → 32.0k`).
- **Stratified IMO-GradingBench (120 items, 4 seeds):** `53.96%` 4-class Acc, `MAE 1.559`, Pearson `r = 0.655` (`0.688` 4-seed ensemble).
- *(Update with final SFT v4 numbers before setting `final_review: true`.)*

## How to reproduce

```bash
torchrun --nproc_per_node=4 scripts/training/sft/sft.py ft_inkling/configs/inkling2_mini_sft_v4_nolean_full_64k_4xb200.yaml
```

Needs `4× NVIDIA B200` (~135 minutes for 2 epochs). Evaluation command in `submission.yaml` runs on `2× B200` (~25 minutes for 4 seeds on the stratified IMO-Bench suite).

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (base model)
- White Circle `Halo` (`competition` branch, `d18283633f241412d888c2d9a3c3858698be38bd`)
- Public Olympiad benchmarks and source corpora (IMO-Bench, ProcessBench, DeepMath-103K, Nemotron-Math/Proofs, OlympiadBench, 2026 post-cutoff public contests)

## Limits

Finished proofs already reach `96–98%` precision, so remaining IMO-hard misses are `64k`-token truncations. Serving requires `NVFP4/MXFP8` expert quantization (vLLM rejects BF16 experts for Inkling-2-Mini), which slightly attenuates expert LoRA updates. Attention-only LoRA, Lean 4 formal proofs, and offline CISPO RL were tested and excluded after failing to beat clean full-LoRA SFT on informal Olympiad tracks.

## Acknowledgment

- Rules read and accepted by: `@hamedmahdavi72`, `2026-12-13`
