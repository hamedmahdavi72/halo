#!/usr/bin/env python3
"""Stages 3 & 4 of Hard-First Diverse Geometry Proof Curation:
  Stage 3: 1-round 16k Inkling-2-Mini prefilter on OpenRouter (Darkbloom/Chutes) +
           direct Gemini 3 Flash reference-backed grading ($0). Immediately drops any
           problem solved 7/7 inside 16k tokens.
  Stage 4: Greedy submodular L3 max-coverage over clusters.json STRICTLY on the
           confirmed hard survivors -> selects the 180 hardest, maximally diverse
           Geometry proofs (plus top-1 eval cosine table for final eyeball check).
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from scripts.filters.openrouter_sft_inkling_pass4_sieve import (
    ROOT,
    judge_proof_gemini,
    load_env_key,
    sample_inkling_openrouter,
)

OUT_DIR = ROOT / "results" / "geom_hard_first_curation"
SHORTLIST_PATH = OUT_DIR / "stage2_shortlist_450.jsonl"
STAGE3_CKPT = OUT_DIR / "stage3_inkling16k.jsonl"
STAGE4_OUT = OUT_DIR / "stage4_hard_diverse_180.jsonl"

PROOF_SYS = (
    "You are a gold-medalist IMO mathematician. Write a complete, rigorous, self-contained "
    "mathematical proof for the given Olympiad problem. State every geometric claim, "
    "construction, and case clearly with full justification."
)


async def run_stage3() -> list[dict[str, Any]]:
    or_key = load_env_key("OPENROUTER_API_KEY")
    gkey = load_env_key("GEMINI_API_KEY")

    shortlist = [json.loads(l) for l in SHORTLIST_PATH.open(encoding="utf-8") if l.strip()]
    done_by_id: dict[str, dict[str, Any]] = {}
    if STAGE3_CKPT.exists():
        for l in STAGE3_CKPT.open(encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done_by_id[r["id"]] = r

    todo = [r for r in shortlist if r["id"] not in done_by_id]
    print(f"[Stage 3] Shortlist={len(shortlist)} | cached={len(done_by_id)} | todo={len(todo)}", flush=True)

    if todo:
        or_sem = asyncio.Semaphore(48)
        gem_sem = asyncio.Semaphore(10)
        or_jdg_sem = asyncio.Semaphore(16)
        write_lock = asyncio.Lock()
        t0 = time.time()
        prog = {"done": 0, "hard": 0, "easy": 0, "tok": 0, "gen_cost": 0.0, "jdg_cost": 0.0, "prov": Counter(), "jb": Counter()}

        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0)) as client:
            async def _one(row: dict[str, Any]) -> None:
                item = {
                    "id": row["id"],
                    "max_tokens": 16384,
                    "problem_text": row["input"],
                    "rubric_or_ref": f"[Reference Solution]\n{row['reference_solution'][:8000]}",
                    "messages": [
                        {"role": "system", "content": PROOF_SYS},
                        {"role": "user", "content": row["input"]},
                    ],
                }
                gen = await sample_inkling_openrouter(client, or_sem, or_key, item, round_idx=1)
                fin = gen["finish_reason"]
                cand = (gen["content"] or "").strip()

                if not gen["ok"]:
                    # API error -> treat conservatively as unfinished (will retry if re-run, don't cache error)
                    rec = {
                        "id": row["id"],
                        "ok": False,
                        "is_hard": True,
                        "passed_16k": False,
                        "score": -1,
                        "finish_reason": fin,
                        "completion_tokens": gen["completion_tokens"],
                        "gen_cost_usd": gen["cost_usd"],
                        "judge_cost_usd": 0.0,
                        "judge_backend": "api_error",
                        "reason": gen["error"][:120],
                        "provider": gen["provider"],
                    }
                elif fin == "length" or not cand:
                    rec = {
                        "id": row["id"],
                        "ok": True,
                        "is_hard": True,
                        "passed_16k": False,
                        "score": 0,
                        "finish_reason": fin,
                        "completion_tokens": gen["completion_tokens"],
                        "gen_cost_usd": gen["cost_usd"],
                        "judge_cost_usd": 0.0,
                        "judge_backend": "auto_trunc_hard",
                        "reason": f"truncated/empty at 16k ({fin})",
                        "provider": gen["provider"],
                    }
                else:
                    jdg = await judge_proof_gemini(client, gem_sem, or_jdg_sem, gkey, or_key, item, cand)
                    sc_val = int(jdg.get("score", 0))
                    passed = bool(jdg.get("passed") or jdg.get("pass_7of7") or sc_val >= 7)
                    rec = {
                        "id": row["id"],
                        "ok": True,
                        "is_hard": not passed,
                        "passed_16k": passed,
                        "score": sc_val,
                        "finish_reason": fin,
                        "completion_tokens": gen["completion_tokens"],
                        "gen_cost_usd": gen["cost_usd"],
                        "judge_cost_usd": float(jdg.get("cost_usd", 0.0)),
                        "judge_backend": jdg.get("backend", ""),
                        "reason": str(jdg.get("reason", ""))[:160],
                        "provider": gen["provider"],
                    }

                async with write_lock:
                    if rec["ok"]:
                        with STAGE3_CKPT.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done_by_id[rec["id"]] = rec
                    prog["done"] += 1
                    prog["hard"] += int(rec["is_hard"])
                    prog["easy"] += int(rec["passed_16k"])
                    prog["tok"] += rec["completion_tokens"]
                    prog["gen_cost"] += rec["gen_cost_usd"]
                    prog["jdg_cost"] += rec["judge_cost_usd"]
                    if rec["provider"]:
                        prog["prov"][rec["provider"]] += 1
                    prog["jb"][rec["judge_backend"]] += 1
                    if prog["done"] % 25 == 0 or prog["done"] == len(todo):
                        dt = max(1.0, time.time() - t0)
                        print(
                            f"  [Stage 3] {prog['done']:3d}/{len(todo)} | hard={prog['hard']} ({100*prog['hard']/prog['done']:.1f}%) "
                            f"| easy_drop={prog['easy']} | tok={prog['tok']/1e6:.2f}M ({prog['tok']/dt:.0f} tok/s) "
                            f"| cost=${prog['gen_cost']+prog['jdg_cost']:.3f} (gen=${prog['gen_cost']:.3f} jdg=${prog['jdg_cost']:.3f}) "
                            f"| jb={dict(prog['jb'])} | {dt/60:.1f}m",
                            flush=True,
                        )

            await asyncio.gather(*(_one(r) for r in todo))

    # Merge shortlist metadata + Stage 3 outcome
    merged = []
    for r in shortlist:
        s3 = done_by_id.get(r["id"])
        if s3:
            merged.append({**r, "stage3": s3})
    return merged


def run_stage4(merged: list[dict[str, Any]], target_n: int = 180) -> dict[str, Any]:
    hard = [r for r in merged if r["stage3"]["is_hard"] and r["stage3"]["score"] < 7]
    easy = [r for r in merged if not (r["stage3"]["is_hard"] and r["stage3"]["score"] < 7)]

    # Prefer genuinely hard failures: truncated at 16k or score 0-3 > score 4-6; tie-break by complexity
    def _hard_bonus(r: dict[str, Any]) -> float:
        s3 = r["stage3"]
        sc = s3["score"]
        b = 0.0
        if s3["finish_reason"] == "length":
            b += 0.30  # genuinely long/hard proof that couldn't finish in 16k
        elif sc <= 2:
            b += 0.25  # decisive failure
        elif sc <= 5:
            b += 0.15
        b += 0.03 * r.get("complexity_score", 0.0)
        return b

    # Strict submodular greedy max-coverage over L3 clusters ONLY on confirmed hard survivors!
    covered: set[str] = set()
    rem = list(hard)
    selected: list[dict[str, Any]] = []
    for _ in range(min(target_n, len(rem))):
        best_i = -1
        best_val = -1.0
        for i, r in enumerate(rem):
            gain = len(set(r["clusters"]) - covered)
            val = gain + _hard_bonus(r)
            if val > best_val:
                best_val = val
                best_i = i
        pick = rem.pop(best_i)
        selected.append(pick)
        covered |= set(pick["clusters"])

    with STAGE4_OUT.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary stats
    tot_gen = sum(r["stage3"]["gen_cost_usd"] for r in merged)
    tot_jdg = sum(r["stage3"]["judge_cost_usd"] for r in merged)
    tot_tok = sum(r["stage3"]["completion_tokens"] for r in merged)
    score_dist = Counter(r["stage3"]["score"] for r in merged)
    sel_scores = Counter(r["stage3"]["score"] for r in selected)
    sel_fin = Counter(r["stage3"]["finish_reason"] for r in selected)
    sel_high_cos = sorted([r for r in selected if r["max_eval_cos"] >= 0.72], key=lambda x: -x["max_eval_cos"])

    summary = {
        "stage3_total": len(merged),
        "stage3_hard_survivors": len(hard),
        "stage3_easy_dropped": len(easy),
        "stage3_hard_rate_pct": round(100.0 * len(hard) / max(1, len(merged)), 1),
        "stage3_score_dist": dict(sorted(score_dist.items())),
        "stage3_total_tokens": tot_tok,
        "stage3_gen_cost_usd": round(tot_gen, 4),
        "stage3_jdg_cost_usd": round(tot_jdg, 4),
        "stage3_total_cost_usd": round(tot_gen + tot_jdg, 4),
        "stage4_selected_n": len(selected),
        "stage4_unique_l3_clusters": len(covered),
        "stage4_selected_scores": dict(sorted(sel_scores.items())),
        "stage4_selected_finish_reasons": dict(sel_fin),
        "stage4_selected_origin": dict(Counter(r["split_origin"] for r in selected)),
        "stage4_high_cos_ge072_count": len(sel_high_cos),
    }
    (OUT_DIR / "stage34_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Dump high-cosine (>= 0.72) winners for manual eyeball leakage check
    with (OUT_DIR / "stage4_eyeball_ge072.txt").open("w", encoding="utf-8") as f:
        for r in sel_high_cos:
            f.write(f"[cos={r['max_eval_cos']:.4f}] {r['id']} <--> {r['top_eval_id']}\n  CAND: {r['input'][:300].replace(chr(10),' ')}\n\n")

    print("\n================ STAGE 3 & 4 SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


async def main() -> None:
    merged = await run_stage3()
    run_stage4(merged, target_n=180)


if __name__ == "__main__":
    asyncio.run(main())
