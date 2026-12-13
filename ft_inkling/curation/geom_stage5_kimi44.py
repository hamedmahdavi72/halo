#!/usr/bin/env python3
"""Distill the 44 clean truncated Geometry leftovers via OpenRouter `moonshotai/kimi-k3.1-pro`
and verify every cleanly finished proof with 4x Gemini 3 Flash against our audited rubrics.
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
    OPENROUTER_URL,
    OUT_DIR,
    RUBRIC_CKPT,
    SFT_PROOF_SYS,
    STAGE4_IN,
    call_gemini_or_fallback,
    detect_loop,
    load_env_key,
    parse_json_verdict,
)

KIMI_MODEL = "moonshotai/kimi-k3.1-pro"
LEFTOVERS_IN = OUT_DIR / "stage5_leftovers_pass2.json"
KIMI_TRACE_CKPT = OUT_DIR / "stage5b_kimi44_traces.jsonl"
KIMI_VERIFY_CKPT = OUT_DIR / "stage5c_kimi44_verify_4x.jsonl"
KIMI_SUMMARY = OUT_DIR / "stage5_kimi44_summary.json"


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

    rows_by_id = {json.loads(l)["id"]: json.loads(l) for l in STAGE4_IN.open(encoding="utf-8") if l.strip()}
    rubrics = {json.loads(l)["id"]: json.loads(l) for l in RUBRIC_CKPT.open(encoding="utf-8") if l.strip()}
    leftovers = json.loads(LEFTOVERS_IN.read_text(encoding="utf-8"))
    target_ids = [x["id"] for x in leftovers if x.get("reason") == "trunc_or_not_finished"]
    rows = [rows_by_id[i] for i in target_ids]

    done: dict[str, dict[str, Any]] = {}
    if KIMI_TRACE_CKPT.exists():
        for l in KIMI_TRACE_CKPT.open(encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("ok"):
                    done[r["id"]] = r

    todo = [r for r in rows if r["id"] not in done]
    print(f"[Kimi Pro 44] target={len(rows)} | cached={len(done)} | todo={len(todo)}", flush=True)

    headers = {"Authorization": f"Bearer {or_key}", "Content-Type": "application/json"}
    t0 = time.time()
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0)) as client:
        if todo:
            # Concurrency 10 keeps concurrent OpenRouter pre-reservation safely inside balance
            sem = asyncio.Semaphore(10)
            wlock = asyncio.Lock()
            prog = {"done": 0, "fin": 0, "trunc": 0, "loop": 0, "err": 0, "tok": 0, "cost": 0.0}

            async def _gen(row: dict[str, Any]) -> None:
                payload = {
                    "model": KIMI_MODEL,
                    "messages": [
                        {"role": "system", "content": SFT_PROOF_SYS},
                        {"role": "user", "content": row["input"]},
                    ],
                    "max_tokens": 52000,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "seed": 95000 + (abs(hash(row["id"])) % 100000),
                }
                rec: dict[str, Any] = {"id": row["id"], "ok": False, "error": ""}
                ts = time.time()
                for att in range(7):
                    try:
                        async with sem:
                            resp = await client.post(OPENROUTER_URL, json=payload, headers=headers)
                        if resp.status_code == 200:
                            data = resp.json()
                            if "error" in data:
                                rec["error"] = f"or_body:{str(data['error'])[:120]}"
                                await asyncio.sleep(min(30.0, 2.0 * (1.7 ** att)))
                                continue
                            ch = (data.get("choices") or [{}])[0]
                            msg = ch.get("message") or {}
                            content = (msg.get("content") or "").strip()
                            reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
                            if not reasoning and "</think>" in content:
                                p0, p1 = content.split("</think>", 1)
                                reasoning = p0.replace("<think>", "").strip()
                                content = p1.strip()
                            fin = ch.get("finish_reason") or ""
                            u = data.get("usage") or {}
                            ptok = int(u.get("prompt_tokens") or 0)
                            ctok = int(u.get("completion_tokens") or 0)
                            cost = float(u.get("cost") or 0.0)
                            looped = detect_loop(reasoning) or detect_loop(content)
                            rec = {
                                "id": row["id"],
                                "ok": True,
                                "teacher": "kimi_k31_pro",
                                "model": KIMI_MODEL,
                                "provider": data.get("provider") or "",
                                "finish_reason": fin,
                                "loop_detected": looped,
                                "reasoning_content": reasoning,
                                "content": content,
                                "prompt_tokens": ptok,
                                "completion_tokens": ctok,
                                "total_tokens": ptok + ctok,
                                "cost_usd": cost,
                                "wall_s": round(time.time() - ts, 2),
                                "error": "",
                            }
                            break
                        rec["error"] = f"http_{resp.status_code}:{resp.text[:140]}"
                        await asyncio.sleep(min(35.0, 2.5 * (1.7 ** att)))
                    except Exception as e:
                        rec["error"] = f"exc:{type(e).__name__}:{str(e)[:100]}"
                        await asyncio.sleep(min(35.0, 2.5 * (1.7 ** att)))

                async with wlock:
                    if rec["ok"]:
                        with KIMI_TRACE_CKPT.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done[row["id"]] = rec
                        if _is_clean(rec):
                            prog["fin"] += 1
                        elif rec.get("loop_detected"):
                            prog["loop"] += 1
                        else:
                            prog["trunc"] += 1
                        prog["tok"] += rec["completion_tokens"]
                        prog["cost"] += rec["cost_usd"]
                    else:
                        prog["err"] += 1
                    prog["done"] += 1
                    if prog["done"] % 5 == 0 or prog["done"] == len(todo):
                        dt = max(1.0, time.time() - t0)
                        print(
                            f"  [Kimi Pro] {prog['done']:2d}/{len(todo)} | fin_clean={prog['fin']} trunc={prog['trunc']} "
                            f"loop={prog['loop']} err={prog['err']} | tok={prog['tok']/1e6:.2f}M ({prog['tok']/dt:.0f} tok/s) "
                            f"| cost=${prog['cost']:.3f} ({dt/60:.1f}m)",
                            flush=True,
                        )

            await asyncio.gather(*(_gen(r) for r in todo))

        # 4x Gemini 3 Flash verification on all cleanly finished Kimi proofs
        done_votes: dict[str, dict[int, dict[str, Any]]] = {}
        if KIMI_VERIFY_CKPT.exists():
            for l in KIMI_VERIFY_CKPT.open(encoding="utf-8"):
                if l.strip():
                    v = json.loads(l)
                    if v.get("parsed_ok"):
                        done_votes.setdefault(v["id"], {})[int(v["vote_idx"])] = v

        eligible = [r for r in rows if _is_clean(done.get(r["id"]))]
        jobs = [(r, k) for r in eligible for k in range(4) if k not in done_votes.get(r["id"], {})]
        print(f"[Kimi Pro Verify 4x] clean_finished={len(eligible)}/{len(rows)} | todo_votes={len(jobs)}", flush=True)

        if jobs:
            dsem = asyncio.Semaphore(14)
            osem = asyncio.Semaphore(20)
            vlock = asyncio.Lock()
            dstate = {"consec_429": 0}
            vprog = {"done": 0, "pass": 0, "fail": 0, "err": 0, "cost": 0.0, "bk": Counter()}
            tv = time.time()

            async def _ver(row: dict[str, Any], k: int) -> None:
                rid = row["id"]
                rub_rec = rubrics[rid]
                rub_txt = rub_rec["rubric"]
                cand = done[rid]["content"]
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
                    bk_used, tot_cost, last_err = bk, tot_cost + cost, err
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
                async with vlock:
                    if rec["parsed_ok"]:
                        with KIMI_VERIFY_CKPT.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done_votes.setdefault(rid, {})[k] = rec
                        if rec["correct"]:
                            vprog["pass"] += 1
                        else:
                            vprog["fail"] += 1
                    else:
                        vprog["err"] += 1
                    vprog["done"] += 1
                    vprog["cost"] += tot_cost
                    vprog["bk"][bk_used] += 1
                    if vprog["done"] % 20 == 0 or vprog["done"] == len(jobs):
                        print(
                            f"  [Kimi Verify 4x] {vprog['done']:3d}/{len(jobs)} | pass={vprog['pass']} fail={vprog['fail']} err={vprog['err']} "
                            f"| cost=${vprog['cost']:.3f} bk={dict(vprog['bk'])} ({(time.time()-tv)/60:.1f}m)",
                            flush=True,
                        )

            await asyncio.gather(*(_ver(r, k) for r, k in jobs))

    vhist = Counter()
    gold_ids = []
    borderline_ids = []
    for r in rows:
        rid = r["id"]
        if not _is_clean(done.get(rid)):
            vhist["trunc_or_err"] += 1
            continue
        vs = [done_votes.get(rid, {}).get(k) for k in range(4)]
        vs = [v for v in vs if v is not None]
        if len(vs) < 4:
            vhist["incomplete"] += 1
            continue
        np_ = sum(1 for v in vs if v["correct"])
        vhist[f"{np_}/4"] += 1
        if np_ == 4:
            gold_ids.append(rid)
        elif np_ == 3:
            borderline_ids.append(rid)

    cost_gen = sum(float(t.get("cost_usd", 0.0)) for t in done.values())
    cost_ver = sum(float(v.get("cost_usd", 0.0)) for vs in done_votes.values() for v in vs.values())
    summary = {
        "target_n": len(rows),
        "traces_ok": len(done),
        "clean_finished": sum(1 for t in done.values() if _is_clean(t)),
        "vote_histogram": dict(vhist),
        "gold_4of4_ids": gold_ids,
        "borderline_3of4_ids": borderline_ids,
        "cost_kimi_gen_usd": round(cost_gen, 4),
        "cost_verify_usd": round(cost_ver, 4),
        "wall_minutes": round((time.time() - t0) / 60.0, 2),
    }
    KIMI_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ KIMI PRO 44 SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
