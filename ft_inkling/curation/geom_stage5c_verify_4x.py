#!/usr/bin/env python3
"""Stage 5C: 4x independent Gemini 3 Flash binary verification of all cleanly finished
Geometry proofs (from V4.1-Flash + any finished V4-Pro trace), strictly excluding the
11 defective/false literal problem statements caught by the Hydrogen audit.

For the 140 Hydrogen-audited rubrics, passes ONLY Problem + Hydrogen Rubric (omitting
potentially flawed upstream reference solutions so Flash is never misled).
Outputs unanimous 4/4 gold traces in exact sft_raw_messages.jsonl schema.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from scripts.curation.geom_stage5_distill_v4pro import (
    FLASH_MODEL,
    FLASH_SYS,
    GOLD_OUT,
    OUT_DIR,
    RUBRIC_CKPT,
    SFT_PROOF_SYS,
    STAGE4_IN,
    SUMMARY_OUT,
    call_gemini_or_fallback,
    load_env_key,
    parse_json_verdict,
)

V41_TRACES = OUT_DIR / "stage5b_v41flash_traces_180.jsonl"
V4PRO_TRACES = OUT_DIR / "stage5b_v4pro_traces_180.jsonl"
DEFECTIVE_PATH = OUT_DIR / "defective_statement_ids.json"
VERIFY_OUT = OUT_DIR / "stage5c_verify_4x_v41flash.jsonl"


def _is_clean(tr: dict[str, Any] | None) -> bool:
    return bool(
        tr
        and tr.get("ok")
        and tr.get("finish_reason") == "stop"
        and (tr.get("content") or "").strip()
        and not tr.get("loop_detected")
    )


async def main() -> None:
    or_key = load_env_key("OPENROUTER_API_KEY")
    gkey = load_env_key("GEMINI_API_KEY")

    rows = [json.loads(l) for l in STAGE4_IN.open(encoding="utf-8") if l.strip()]
    defective = set(json.loads(DEFECTIVE_PATH.read_text(encoding="utf-8"))) if DEFECTIVE_PATH.exists() else set()
    rubrics = {json.loads(l)["id"]: json.loads(l) for l in RUBRIC_CKPT.open(encoding="utf-8") if l.strip()}

    traces: dict[str, dict[str, Any]] = {}
    if V4PRO_TRACES.exists():
        for l in V4PRO_TRACES.open(encoding="utf-8"):
            if l.strip():
                t = json.loads(l)
                if _is_clean(t):
                    traces[t["id"]] = t
    if V41_TRACES.exists():
        for l in V41_TRACES.open(encoding="utf-8"):
            if l.strip():
                t = json.loads(l)
                if _is_clean(t) or t["id"] not in traces:
                    traces[t["id"]] = t

    done_votes: dict[str, dict[int, dict[str, Any]]] = {}
    if VERIFY_OUT.exists():
        for l in VERIFY_OUT.open(encoding="utf-8"):
            if l.strip():
                v = json.loads(l)
                if v.get("parsed_ok"):
                    done_votes.setdefault(v["id"], {})[int(v["vote_idx"])] = v

    eligible = [r for r in rows if r["id"] not in defective and _is_clean(traces.get(r["id"]))]
    jobs: list[tuple[dict[str, Any], int]] = []
    for r in eligible:
        ex = done_votes.get(r["id"], {})
        for k in range(4):
            if k not in ex:
                jobs.append((r, k))

    print(
        f"[Stage 5C 4x Flash Verify] total={len(rows)} | defective_excluded={len(defective)} "
        f"| clean_eligible={len(eligible)} | cached_votes={sum(len(v) for v in done_votes.values())} | todo_votes={len(jobs)}",
        flush=True,
    )

    t0 = time.time()
    if jobs:
        dsem = asyncio.Semaphore(14)
        osem = asyncio.Semaphore(24)
        wlock = asyncio.Lock()
        dstate = {"consec_429": 0}
        prog = {"done": 0, "pass": 0, "fail": 0, "err": 0, "cost": 0.0, "bk": Counter()}

        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
            async def _one(row: dict[str, Any], k: int) -> None:
                rid = row["id"]
                rub_rec = rubrics[rid]
                rub_txt = rub_rec["rubric"]
                cand = traces[rid]["content"]
                # For Hydrogen-audited rubrics, do NOT feed potentially broken upstream reference solutions!
                if rub_rec.get("backend") == "agy_subagent_hydrogen":
                    u = (
                        f"## [Problem Statement]\n{row['input']}\n\n"
                        f"## [Audited 7-Point Milestone Rubric & Critical Pitfalls]\n{rub_txt[:6500]}\n\n"
                        f"## [Candidate Final Proof]\n{cand[:18000]}\n\n"
                        "Verify this candidate proof strictly step-by-step and return ONLY JSON inside ```json ... ```."
                    )
                else:
                    u = (
                        f"## [Problem Statement]\n{row['input']}\n\n"
                        f"## [Reference Solution]\n{row['reference_solution'][:5000]}\n\n"
                        f"## [7-Point Milestone Rubric]\n{rub_txt[:5000]}\n\n"
                        f"## [Candidate Final Proof]\n{cand[:18000]}\n\n"
                        "Verify this candidate proof strictly step-by-step and return ONLY JSON inside ```json ... ```."
                    )
                parsed, bk_used, tot_cost, last_err = None, "", 0.0, ""
                for _ in range(4):
                    txt, bk, cost, err = await call_gemini_or_fallback(
                        client, dsem, osem, gkey, or_key,
                        FLASH_MODEL, FLASH_SYS, u,
                        temperature=0.7, thinking_level="medium", max_output_tokens=8192,
                        direct_state=dstate,
                    )
                    bk_used = bk
                    tot_cost += cost
                    last_err = err
                    parsed = parse_json_verdict(txt)
                    if parsed is not None:
                        break
                    last_err = f"parse_fail:{txt[:80]}"

                rec = {
                    "id": rid,
                    "vote_idx": k,
                    "parsed_ok": parsed is not None,
                    "correct": bool(parsed["correct"]) if parsed else False,
                    "points": int(parsed["points"]) if parsed else 0,
                    "errors": parsed["errors"] if parsed else [last_err],
                    "brief_reason": parsed["brief_reason"] if parsed else last_err,
                    "backend": bk_used,
                    "cost_usd": tot_cost,
                }
                async with wlock:
                    if rec["parsed_ok"]:
                        with VERIFY_OUT.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done_votes.setdefault(rid, {})[k] = rec
                        if rec["correct"]:
                            prog["pass"] += 1
                        else:
                            prog["fail"] += 1
                    else:
                        prog["err"] += 1
                    prog["done"] += 1
                    prog["cost"] += tot_cost
                    prog["bk"][bk_used] += 1
                    if prog["done"] % 40 == 0 or prog["done"] == len(jobs):
                        print(
                            f"  [5C Flash 4x] {prog['done']:3d}/{len(jobs)} | pass={prog['pass']} fail={prog['fail']} err={prog['err']} "
                            f"| cost=${prog['cost']:.3f} bk={dict(prog['bk'])} ({(time.time()-t0)/60:.1f}m)",
                            flush=True,
                        )

            await asyncio.gather(*(_one(r, k) for r, k in jobs))

    # Build final unanimous 4/4 gold Geometry SFT set + leftover hard list
    vote_hist = Counter()
    gold_rows = []
    covered_clusters: set[str] = set()
    leftovers_for_pass2 = []

    for r in rows:
        rid = r["id"]
        if rid in defective:
            vote_hist["defective_statement_excluded"] += 1
            continue
        tr = traces.get(rid)
        if not _is_clean(tr):
            vote_hist["trunc_or_not_finished"] += 1
            leftovers_for_pass2.append({"id": rid, "reason": "trunc_or_not_finished"})
            continue
        vs = [done_votes.get(rid, {}).get(k) for k in range(4)]
        vs = [v for v in vs if v is not None]
        if len(vs) < 4:
            vote_hist["incomplete_votes"] += 1
            continue
        n_pass = sum(1 for v in vs if v["correct"])
        vote_hist[f"{n_pass}/4"] += 1
        if n_pass == 4:
            sft_row = {
                "id": rid,
                "track": "proof_sampled",
                "domain": "Geometry",
                "teacher": tr.get("teacher", "ds_flash"),
                "messages": [
                    {"role": "system", "content": SFT_PROOF_SYS},
                    {"role": "user", "content": r["input"]},
                    {
                        "role": "assistant",
                        "reasoning_content": tr["reasoning_content"],
                        "content": tr["content"],
                    },
                ],
                "mask_earlier_assistant": False,
                "num_tokens": tr["total_tokens"],
                "num_assistant_tokens": tr["completion_tokens"],
            }
            gold_rows.append(sft_row)
            covered_clusters |= set(r.get("clusters") or [])
        else:
            leftovers_for_pass2.append({"id": rid, "reason": f"failed_verify_{n_pass}of4"})

    with GOLD_OUT.open("w", encoding="utf-8") as f:
        for gr in gold_rows:
            f.write(json.dumps(gr, ensure_ascii=False) + "\n")
    (OUT_DIR / "stage5_leftovers_pass2.json").write_text(json.dumps(leftovers_for_pass2, indent=2), encoding="utf-8")

    comp_toks = [gr["num_assistant_tokens"] for gr in gold_rows]
    cost_5c = sum(float(v.get("cost_usd", 0.0)) for vs in done_votes.values() for v in vs.values())
    cost_5b = sum(float(t.get("cost_usd", 0.0)) for t in traces.values())
    summary = {
        "input_n": len(rows),
        "defective_excluded": len(defective),
        "clean_traces_eligible": len(eligible),
        "vote_histogram": dict(vote_hist),
        "gold_4of4_count": len(gold_rows),
        "gold_unique_l3_clusters": len(covered_clusters),
        "gold_mean_asst_tokens": round(sum(comp_toks) / max(1, len(comp_toks)), 1),
        "gold_max_asst_tokens": max(comp_toks) if comp_toks else 0,
        "leftovers_for_pass2": len(leftovers_for_pass2),
        "cost_5b_v41flash_usd": round(cost_5b, 4),
        "cost_5c_flash4x_usd": round(cost_5c, 4),
        "wall_minutes_5c": round((time.time() - t0) / 60.0, 2),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ STAGE 5C VERIFICATION SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
