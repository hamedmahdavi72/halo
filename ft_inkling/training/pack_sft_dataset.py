#!/usr/bin/env python3
"""Build & BFD-pack the unified 65,536-token SFT training dataset for thinkingmachines/Inkling-2-Mini.

Sources (all verified open-weight teachers, 0% closed-model CoT):
  1. free_proofs_v2_traces.jsonl      (filtered <= 64k, non-loop)
  2. modal_proofs/* (verified_7of7)   (<= 64k, non-loop)
  3. free_sa_v4_traces.jsonl          (<= 64k, non-loop)
  4. modal_sa/* (verified=True)       (<= 64k, non-loop)
  5. lean_teacher_traces + pass1      (verified=True, single-turn + 2-turn repair w/ Turn-1 masked!)
  6. grading_07/sft_grading_07.jsonl  (<= 64k)

Enforces:
  - 0% 13-gram overlap with benchmarks/imobench/*.csv and benchmarks/lean50/lean50.jsonl
  - 0% problem-ID overlap with data/val_200/val_200_manifest.jsonl and data/splits/rl_*.jsonl
  - Native thinkingmachines/Inkling-2-Mini chat_template.jinja with reasoning_effort=0.9
  - Exact assistant-only labels (system, user, and Turn-1 failed Lean drafts + compiler errors masked to -100!)
  - Best-Fit Decreasing (BFD) optimal bin-packing to 65,536 tokens (zero doc splitting, randomized intra-pack order!)

Outputs (in data/packed_sft_64k/):
  - sft_raw_messages.jsonl        (HF-ready clean messages dataset for public upload)
  - train_packed_64k.parquet      (input_ids, labels, seq_lengths, doc_tracks — ready for Halo SFT!)
  - pack_report.json
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path("/Users/hamed/Projects/halo-competition")
SFT_DIR = ROOT / "data/sft_traces"
OUT_DIR = ROOT / "data/packed_sft_64k"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_SEQ_LEN = 65536
SEED = 20261206
LABEL_IGNORE_INDEX = -100

ANSWER_SYSTEM_PROMPT = (
    "You are an expert mathematical olympiad problem solver. "
    "Solve the problem carefully and rigorously. "
    "End your response with the exact final short answer inside \\boxed{...}."
)

PROOF_SYSTEM_PROMPT = (
    "You are an expert International Mathematical Olympiad (IMO) mathematician. "
    "Write a complete, rigorous, self-contained mathematical proof. "
    "State every lemma, case split, and boundary condition explicitly. "
    "Do not skip steps or rely on hand-waving. If the problem asks to find all objects "
    "satisfying a condition, prove both that your candidates work and that no others exist."
)

LEAN_SYSTEM_PROMPT = (
    "You are an expert Lean 4 and Mathlib mathematician. "
    "Complete the given Lean 4 theorem proof without using `sorry`, `admit`, or adding any new `axiom`. "
    "Keep the exact imports, header, and theorem declaration unchanged. "
    "Return the complete, self-contained Lean 4 file inside a single ```lean4 ... ``` code block."
)

GRADING_SYSTEM_PROMPT = (
    "You are an official International Mathematical Olympiad (IMO) coordinator and proof grader. "
    "Grade the candidate's proof strictly according to the reference solution and grading guidelines. "
    "Before assigning a score, systematically analyze: (1) main proof structure and completeness, "
    "(2) substep errors (proof-by-example, circular reasoning, invented facts, calculation mistakes, unjustified leaps), "
    "(3) consistency with the reference solution (valid alternative approaches deserve full credit), and "
    "(4) how any error propagates to break downstream steps or the final conclusion. "
    "Do NOT be fooled by confident wording or length—award 0 points if the core argument is fatally flawed, circular, "
    "unjustified, or proves only special cases. "
    "Output a valid JSON object at the end of your response inside ```json ... ``` with keys:\n"
    '  "points": integer from 0 to 7,\n'
    '  "reward": one of "Incorrect", "Partial", "Almost", "Correct",\n'
    '  "brief_reason": concise 1-2 sentence explanation of key errors or completeness.\n'
    "Official IMO-GradingBench scoring map: 0 -> Incorrect, 1-3 -> Partial, 4-6 -> Almost, 7 -> Correct."
)


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def sanitize_lean_error(err: str) -> str:
    """Replace local Mac/Modal temp file paths with clean `solution.lean`."""
    if not err:
        return ""
    return re.sub(r"/(?:var|tmp|private|Users|root)[^\s:]+\.lean", "solution.lean", err).strip()[:2200]


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def ngrams13(text: str) -> set[tuple[str, ...]]:
    w = norm_words(text)
    if len(w) < 13:
        return set()
    return {tuple(w[i : i + 13]) for i in range(len(w) - 12)}


def load_eval_ngrams() -> set[tuple[str, ...]]:
    ng: set[tuple[str, ...]] = set()
    for p in (ROOT / "benchmarks/imobench").glob("*.csv"):
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for k in ("Problem", "problem", "prompt", "question"):
                    if row.get(k):
                        ng |= ngrams13(row[k])
    lean50 = ROOT / "benchmarks/lean50/lean50.jsonl"
    if lean50.exists():
        for r in load_jsonl(lean50):
            for k in ("formal_statement", "informal_statement", "problem", "statement"):
                if r.get(k):
                    ng |= ngrams13(r[k])
    return ng


def tokenize_conversation(
    tok,
    messages: list[dict],
    mask_earlier_assistant_turns: bool = False,
) -> tuple[list[int], list[int], int]:
    """Tokenize with Inkling-2-Mini native chat_template (reasoning_effort=0.9) and return (input_ids, labels, n_asst)."""
    # Pre-check: tokenizer.apply_chat_template with return_assistant_tokens_mask=True gives exact 0/1 mask!
    out = tok.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
        reasoning_effort=0.9,
    )
    ids = list(out["input_ids"])
    amask = list(out["assistant_masks"])

    if mask_earlier_assistant_turns:
        # Keep ONLY the final assistant turn unmasked!
        # Find last contiguous block of 1s in amask
        last_one = -1
        for i in range(len(amask) - 1, -1, -1):
            if amask[i] == 1:
                last_one = i
                break
        if last_one >= 0:
            start_last = last_one
            while start_last > 0 and amask[start_last - 1] == 1:
                start_last -= 1
            amask = [1 if start_last <= i <= last_one else 0 for i in range(len(amask))]

    labels = [tid if m == 1 else LABEL_IGNORE_INDEX for tid, m in zip(ids, amask)]
    # First token of a document can never be predicted causally
    if labels:
        labels[0] = LABEL_IGNORE_INDEX
    n_asst = sum(1 for x in labels if x != LABEL_IGNORE_INDEX)
    return ids, labels, n_asst


def bfd_pack(docs: list[dict], cap: int, rng: random.Random) -> list[dict]:
    """Best-Fit Decreasing bin-packing with zero document splitting and randomized intra-pack doc order."""
    # Sort descending by token length
    ordered = sorted(docs, key=lambda d: len(d["input_ids"]), reverse=True)
    # Bins: list of (remaining_cap, list[doc])
    bins: list[tuple[int, list[dict]]] = []
    for d in ordered:
        L = len(d["input_ids"])
        if L > cap:
            continue
        best_idx = -1
        best_rem = cap + 1
        for idx, (rem, _) in enumerate(bins):
            if L <= rem < best_rem:
                best_rem = rem
                best_idx = idx
                if rem == L:
                    break
        if best_idx >= 0:
            rem, items = bins[best_idx]
            items.append(d)
            bins[best_idx] = (rem - L, items)
        else:
            bins.append((cap - L, [d]))

    # Shuffle bin order AND intra-bin document order so long/short traces mix evenly across steps!
    rng.shuffle(bins)
    packed_rows = []
    for rem, items in bins:
        rng.shuffle(items)
        input_ids: list[int] = []
        labels: list[int] = []
        seq_lengths: list[int] = []
        tracks: list[str] = []
        doc_ids: list[str] = []
        for it in items:
            input_ids.extend(it["input_ids"])
            labels.extend(it["labels"])
            seq_lengths.append(len(it["input_ids"]))
            tracks.append(it["track"])
            doc_ids.append(it["id"])
        packed_rows.append(
            {
                "input_ids": input_ids,
                "labels": labels,
                "seq_lengths": seq_lengths,
                "tracks": tracks,
                "doc_ids": doc_ids,
                "total_tokens": len(input_ids),
                "assistant_tokens": sum(1 for x in labels if x != LABEL_IGNORE_INDEX),
            }
        )
    return packed_rows


def main() -> None:
    rng = random.Random(SEED)
    print("Loading thinkingmachines/Inkling-2-Mini tokenizer...", flush=True)
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")

    eval_ng = load_eval_ngrams()
    val_ids = {r["id"] for r in load_jsonl(ROOT / "data/val_200/val_200_manifest.jsonl")}
    rl_ids = set()
    for fn in ["rl_sa_warm.jsonl", "rl_sa_hard.jsonl", "rl_lean_warm.jsonl", "rl_lean_hard_proved.jsonl"]:
        rl_ids |= {r["id"] for r in load_jsonl(ROOT / "data/splits" / fn)}
    rl_ids |= {
        r.get("problem_id") or r.get("id")
        for r in load_jsonl(ROOT / "data/sft_traces/grading_07/rl_grading_07.jsonl")
    }
    print(f"Loaded {len(eval_ng):,} eval 13-grams, {len(val_ids)} val IDs, {len(rl_ids):,} RL IDs", flush=True)

    raw_items: list[dict] = []
    seen_ids: set[str] = set()
    stats_drop = Counter()

    def add_item(item_id: str, track: str, domain: str, teacher: str, messages: list[dict], check_text: str, mask_earlier: bool = False):
        if item_id in seen_ids:
            stats_drop["duplicate_id"] += 1
            return
        if item_id in val_ids:
            stats_drop["overlap_val"] += 1
            return
        if item_id in rl_ids:
            stats_drop["overlap_rl"] += 1
            return
        if ngrams13(check_text) & eval_ng:
            stats_drop["eval_13gram"] += 1
            return
        seen_ids.add(item_id)
        raw_items.append(
            {
                "id": item_id,
                "track": track,
                "domain": domain or "Unknown",
                "teacher": teacher or "unknown",
                "messages": messages,
                "mask_earlier_assistant": mask_earlier,
            }
        )

    # 1. Free Nemotron Proofs v2
    for r in load_jsonl(SFT_DIR / "free_proofs_v2_traces.jsonl"):
        if r.get("is_loop") or not r.get("reasoning") or not r.get("content"):
            stats_drop["v2_loop_or_empty"] += 1
            continue
        prob = r["problem"].strip()
        msgs = [
            {"role": "system", "content": PROOF_SYSTEM_PROMPT},
            {"role": "user", "content": prob},
            {"role": "assistant", "reasoning_content": r["reasoning"].strip(), "content": r["content"].strip()},
        ]
        add_item(r["id"], "proof_v2", r.get("domain", ""), r.get("teacher", "nemotron_proofs_v2"), msgs, prob)

    # 2. Sampled Multi-Teacher Proofs (7/7 rubric verified!)
    for fn in ["modal_proofs/proof_traces_ckpt.jsonl", "modal_proofs/proof_prime_pass1_ckpt.jsonl"]:
        for r in load_jsonl(SFT_DIR / fn):
            if not r.get("verified_7of7") or not r.get("reasoning") or not r.get("content"):
                continue
            if (r.get("tail_u3") or 1.0) < 0.45:
                stats_drop["sampled_proof_loop"] += 1
                continue
            prob = r["problem"].strip()
            msgs = [
                {"role": "system", "content": PROOF_SYSTEM_PROMPT},
                {"role": "user", "content": prob},
                {"role": "assistant", "reasoning_content": r["reasoning"].strip(), "content": r["content"].strip()},
            ]
            add_item(r["id"], "proof_sampled", r.get("domain", ""), r.get("teacher", "multi_teacher"), msgs, prob)

    # 3. Free Nemotron SA v4
    for r in load_jsonl(SFT_DIR / "free_sa_v4_traces.jsonl"):
        if r.get("is_loop") or not r.get("reasoning") or not r.get("content"):
            stats_drop["v4_loop_or_empty"] += 1
            continue
        prob = r["problem"].strip()
        msgs = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": prob},
            {"role": "assistant", "reasoning_content": r["reasoning"].strip(), "content": r["content"].strip()},
        ]
        add_item(r["id"], "sa_v4", r.get("domain", ""), r.get("teacher", "nemotron_sft_math_v4"), msgs, prob)

    # 4. Sampled Multi-Teacher SA (verified=True)
    for fn in ["modal_sa/sa_traces_ckpt.jsonl", "modal_sa/sa_prime_pass1_ckpt.jsonl"]:
        for r in load_jsonl(SFT_DIR / fn):
            if not r.get("verified") or not r.get("reasoning") or not r.get("content"):
                continue
            if (r.get("tail_u3") or 1.0) < 0.45:
                stats_drop["sampled_sa_loop"] += 1
                continue
            prob = r["problem"].strip()
            msgs = [
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": prob},
                {"role": "assistant", "reasoning_content": r["reasoning"].strip(), "content": r["content"].strip()},
            ]
            add_item(r["id"], "sa_sampled", r.get("domain", ""), r.get("teacher", "multi_teacher"), msgs, prob)

    # 5. Lean 4.27 (verified=True, single-turn AND 2-turn compiler-error repair w/ Turn-1 masked!)
    for fn in ["lean_teacher_traces_ckpt.jsonl", "lean_prime_pass1_ckpt.jsonl"]:
        for r in load_jsonl(SFT_DIR / fn):
            if not r.get("verified") or not r.get("reasoning") or not r.get("content"):
                continue
            if (r.get("tail_u3") or 1.0) < 0.45:
                stats_drop["lean_loop"] += 1
                continue
            stmt = (r.get("formal_statement") or "").strip()
            user1 = f"Prove the following Lean 4 theorem (toolchain `leanprover/lean4:v4.27.0`):\n\n```lean4\n{stmt}\n```"
            is_two_turn = (
                r.get("trace_type") == "two_turn_repair"
                and r.get("turn1_content")
                and r.get("turn1_error")
            )
            if is_two_turn:
                err_clean = sanitize_lean_error(r["turn1_error"])
                msgs = [
                    {"role": "system", "content": LEAN_SYSTEM_PROMPT},
                    {"role": "user", "content": user1},
                    {
                        "role": "assistant",
                        "reasoning_content": (r.get("turn1_reasoning") or "").strip(),
                        "content": r["turn1_content"].strip(),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Your Lean 4 proof failed to compile with the following error:\n\n"
                            f"```\n{err_clean}\n```\n\n"
                            "Fix all errors and return the complete, corrected Lean 4 proof inside a single ```lean4 ... ``` block."
                        ),
                    },
                    {
                        "role": "assistant",
                        "reasoning_content": r["reasoning"].strip(),
                        "content": r["content"].strip(),
                    },
                ]
                add_item(r["id"], "lean_2turn", r.get("domain", ""), r.get("teacher", "multi_teacher"), msgs, stmt, mask_earlier=True)
            else:
                msgs = [
                    {"role": "system", "content": LEAN_SYSTEM_PROMPT},
                    {"role": "user", "content": user1},
                    {"role": "assistant", "reasoning_content": r["reasoning"].strip(), "content": r["content"].strip()},
                ]
                add_item(r["id"], "lean_1turn", r.get("domain", ""), r.get("teacher", "multi_teacher"), msgs, stmt, mask_earlier=False)

    # 6. Proof Grading 0-7
    for r in load_jsonl(SFT_DIR / "grading_07/sft_grading_07.jsonl"):
        if not r.get("reasoning") or not r.get("content"):
            continue
        pid = r.get("problem_id") or r["id"]
        msgs = [
            {"role": "system", "content": r.get("system") or GRADING_SYSTEM_PROMPT},
            {"role": "user", "content": r["user"].strip()},
            {"role": "assistant", "reasoning_content": r["reasoning"].strip(), "content": r["content"].strip()},
        ]
        add_item(r["id"], "grading_07", r.get("domain", ""), r.get("teacher", "multi_teacher"), msgs, r["user"])

    print(f"Collected {len(raw_items):,} candidate SFT items (dropped: {dict(stats_drop)}). Tokenizing...", flush=True)

    tokenized_docs: list[dict] = []
    kept_raw: list[dict] = []
    over_64k = Counter()
    track_counts = Counter()
    track_tokens = Counter()
    track_asst_tokens = Counter()
    teacher_counts = Counter()

    for idx, item in enumerate(raw_items):
        ids, labels, n_asst = tokenize_conversation(
            tok, item["messages"], mask_earlier_assistant_turns=item["mask_earlier_assistant"]
        )
        if len(ids) > MAX_SEQ_LEN:
            over_64k[item["track"]] += 1
            continue
        if n_asst < 16:
            stats_drop["too_few_asst_tokens"] += 1
            continue
        tokenized_docs.append(
            {
                "id": item["id"],
                "track": item["track"],
                "domain": item["domain"],
                "teacher": item["teacher"],
                "input_ids": ids,
                "labels": labels,
            }
        )
        kept_raw.append(
            {
                "id": item["id"],
                "track": item["track"],
                "domain": item["domain"],
                "teacher": item["teacher"],
                "messages": item["messages"],
                "mask_earlier_assistant": item["mask_earlier_assistant"],
                "num_tokens": len(ids),
                "num_assistant_tokens": n_asst,
            }
        )
        track_counts[item["track"]] += 1
        track_tokens[item["track"]] += len(ids)
        track_asst_tokens[item["track"]] += n_asst
        teacher_counts[item["teacher"]] += 1
        if (idx + 1) % 1000 == 0:
            print(f"  tokenized {idx + 1}/{len(raw_items)} (kept={len(tokenized_docs)})...", flush=True)

    # Save raw HF-ready messages JSONL
    with open(OUT_DIR / "sft_raw_messages.jsonl", "w", encoding="utf-8") as f:
        for r in kept_raw:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Run Best-Fit Decreasing (BFD) packing to 65,536 tokens!
    packed_rows = bfd_pack(tokenized_docs, MAX_SEQ_LEN, rng)
    tot_tokens = sum(r["total_tokens"] for r in packed_rows)
    tot_asst = sum(r["assistant_tokens"] for r in packed_rows)
    packing_eff = 100.0 * tot_tokens / (len(packed_rows) * MAX_SEQ_LEN)

    # Save Parquet
    table = pa.Table.from_pylist(packed_rows)
    pq.write_table(table, OUT_DIR / "train_packed_64k.parquet", compression="zstd")

    report = {
        "max_seq_len": MAX_SEQ_LEN,
        "total_docs_kept": len(tokenized_docs),
        "total_packed_64k_bins": len(packed_rows),
        "packing_efficiency_pct": round(packing_eff, 3),
        "total_tokens": tot_tokens,
        "total_assistant_tokens": tot_asst,
        "assistant_token_ratio_pct": round(100.0 * tot_asst / tot_tokens, 2),
        "dropped_over_64k": dict(over_64k),
        "other_dropped": dict(stats_drop),
        "by_track_docs": dict(track_counts),
        "by_track_tokens_M": {k: round(v / 1e6, 2) for k, v in track_tokens.items()},
        "by_track_asst_tokens_M": {k: round(v / 1e6, 2) for k, v in track_asst_tokens.items()},
        "by_teacher": dict(teacher_counts.most_common(20)),
        "decontamination": "0 eval 13-gram overlaps, 0 val_200 overlaps, 0 GRPO RL overlaps",
    }
    (OUT_DIR / "pack_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== 64K BFD SFT PACKING REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
