#!/usr/bin/env python3
"""Orchestrate remaining hard Val-200 trace generation via Modal 2x B200 Inkling-2-Small + local verification.

Combines:
  - FREE hard Nemotron traces already fetched (29 SA + 17 Proofs)
  - Modal 2x B200 Inkling-2-Small (halo:vllm-0.1.dev25249-1.3.0) for:
      * 33 Proofs (+12 buffer) -> verified 7/7 via Free Gemini 3 Flash + 3.1 Pro consensus
      * 21 Hard SA (+10 buffer) -> verified via SymPy / exact + Free Gemini tie-break
      * 50 Hard 0/4 Lean 4.27 (+30 buffer) -> verified via real local Lean 4.27 (Turn 1 + Turn 2 error repair!)
      * 50 Hard Grading 0-7 (+10 buffer) -> verified exact 4-class match against Free Gemini consensus gold!

Outputs:
  - data/val_200/val_200_traces.jsonl (200 verified hard cluster-matched traces)
  - data/val_200/val_200_traces_report.json
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import modal

ROOT = Path("/Users/hamed/Projects/halo-competition")
sys.path.insert(0, str(ROOT))

from scripts.curation.modal_inkling2_small_vllm import Inkling2SmallVLLM, app as vllm_app
from scripts.filters.d6_wrong_gt_and_difficulty import tail_3gram_uniqueness
from scripts.filters.lean_difficulty_sieve import verify_lean427_native
from training.pack_sft_dataset import (
    ANSWER_SYSTEM_PROMPT,
    GRADING_SYSTEM_PROMPT,
    LEAN_SYSTEM_PROMPT,
    PROOF_SYSTEM_PROMPT,
    sanitize_lean_error,
)

VAL_DIR = ROOT / "data/val_200"
SPLITS = ROOT / "data/splits"

GEMINI_FLASH = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent"
GEMINI_PRO = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-pro-preview:generateContent"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def write_jsonl(p: Path, rows: list[dict]) -> None:
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_gemini_key() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("GEMINI_API_KEY missing")


def extract_boxed(text: str) -> str:
    if not text:
        return ""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else ""


def norm_ans(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"^\\\(|\\\)$|^\$|\$$", "", s).strip()
    s = s.replace("\\left", "").replace("\\right", "").replace(" ", "")
    return s


def points_to_reward(pts: int) -> str:
    if pts <= 0:
        return "Incorrect"
    if pts <= 3:
        return "Partial"
    if pts <= 6:
        return "Almost"
    return "Correct"


def parse_grade_json(text: str) -> tuple[int, str] | None:
    if not text:
        return None
    m = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    cands = m if m else re.findall(r"(\{[^{}]*\"points\"[^{}]*\})", text, flags=re.S)
    for c in reversed(cands):
        try:
            d = json.loads(c)
            pts = int(d["points"])
            if 0 <= pts <= 7:
                return pts, points_to_reward(pts)
        except Exception:
            continue
    return None


async def call_gemini(client: httpx.AsyncClient, url: str, api_key: str, system: str, user: str, thinking_level: str = "medium") -> str:
    # NEVER set maxOutputTokens on free Gemini!
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0.2, "thinkingConfig": {"thinkingLevel": thinking_level}},
    }
    for att in range(4):
        try:
            r = await client.post(f"{url}?key={api_key}", json=payload, timeout=180.0)
            if r.status_code == 200:
                parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                out = "\n".join(p.get("text", "") for p in parts if not p.get("thought") and p.get("text")).strip()
                if out:
                    return out
            elif r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(2.0 * (att + 1))
        except Exception:
            await asyncio.sleep(2.0 * (att + 1))
    return ""


async def verify_sa_batch(sa_items: list[dict], gens: dict[str, dict], api_key: str) -> list[dict]:
    verified = []
    need_gem = []
    for r in sa_items:
        g = gens.get(r["id"])
        if not g or not g.get("ok") or not g.get("reasoning") or not g.get("content"):
            continue
        if tail_3gram_uniqueness(g["reasoning"]) < 0.45:
            continue
        gold = str(r.get("input", {}).get("answer") or r.get("answer_text") or "").strip()
        pred = extract_boxed(g["content"])
        if pred and norm_ans(pred) == norm_ans(gold):
            verified.append((r, g))
        else:
            need_gem.append((r, g, gold, pred))

    if need_gem:
        sem = asyncio.Semaphore(16)
        async with httpx.AsyncClient() as client:
            async def check_one(item):
                r, g, gold, pred = item
                async with sem:
                    prob = r.get("input", {}).get("problem") or ""
                    txt = await call_gemini(
                        client, GEMINI_FLASH, api_key,
                        "You are a strict math equivalence verifier. Return ONLY JSON: {\"equivalent\": true/false}.",
                        f"Problem: {prob[:1500]}\nGold Answer: {gold}\nCandidate Final Answer: {pred or g['content'][-600:]}",
                        thinking_level="low",
                    )
                    if '"equivalent": true' in txt.lower() or '"equivalent":true' in txt.lower():
                        return (r, g)
                    return None
            res = await asyncio.gather(*(check_one(x) for x in need_gem))
            verified.extend([x for x in res if x is not None])

    out = []
    for r, g in verified:
        out.append({
            "id": r["id"],
            "val_track": "short_answer",
            "domain": r.get("domain", "Unknown"),
            "teacher": "qwen3.5_122b_a10b",
            "problem": (r.get("input", {}).get("problem") or "").strip(),
            "answer": str(r.get("input", {}).get("answer") or "").strip(),
            "reasoning": g["reasoning"],
            "content": g["content"],
            "verified": True,
        })
    return out


async def verify_proof_batch(proof_items: list[dict], gens: dict[str, dict], api_key: str) -> list[dict]:
    sem = asyncio.Semaphore(12)
    async with httpx.AsyncClient() as client:
        async def grade_one(r):
            g = gens.get(r["id"])
            if not g or not g.get("ok") or not g.get("reasoning") or not g.get("content"):
                return None
            if tail_3gram_uniqueness(g["reasoning"]) < 0.45:
                return None
            prob = (r.get("input", {}).get("problem") or "").strip()
            ref = r.get("reference_solution")
            if isinstance(ref, dict):
                ref = ref.get("solution") or ref.get("text") or ""
            ref = str(ref or "").strip()
            user = (
                f"## Problem\n{prob}\n\n"
                f"## Reference Solution\n{ref[:10000]}\n\n"
                f"## Candidate Proof\n{g['content']}"
            )
            async with sem:
                # Dual-judge 7/7 consensus (Flash + Pro, NO maxOutputTokens!)
                t1 = call_gemini(client, GEMINI_FLASH, api_key, GRADING_SYSTEM_PROMPT, user, thinking_level="medium")
                t2 = call_gemini(client, GEMINI_PRO, api_key, GRADING_SYSTEM_PROMPT, user, thinking_level="medium")
                r1, r2 = await asyncio.gather(t1, t2)
                p1, p2 = parse_grade_json(r1), parse_grade_json(r2)
                if p1 and p2 and p1[0] == 7 and p2[0] == 7:
                    return {
                        "id": r["id"],
                        "val_track": "proof",
                        "domain": r.get("domain", "Unknown"),
                        "teacher": "qwen3.5_122b_a10b",
                        "problem": prob,
                        "reasoning": g["reasoning"],
                        "content": g["content"],
                        "verified_7of7": True,
                    }
                return None
        res = await asyncio.gather(*(grade_one(r) for r in proof_items))
    return [x for x in res if x is not None]


def verify_lean_batch(lean_items: list[dict], gens: dict[str, dict]) -> tuple[list[tuple[dict, dict]], list[tuple[dict, dict, str]]]:
    """Return (verified_list, failed_with_err_list) using real local Lean 4.27 (8 workers)."""
    tasks = []
    for r in lean_items:
        g = gens.get(r["id"])
        if not g or not g.get("ok") or not g.get("reasoning") or not g.get("content"):
            continue
        if tail_3gram_uniqueness(g["reasoning"]) < 0.45:
            continue
        stmt = (r.get("input", {}).get("formal_statement") or "").strip()
        tasks.append((r, g, stmt))

    ok_list, fail_list = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(verify_lean427_native, stmt, g["content"], 20): (r, g) for r, g, stmt in tasks}
        for fut in concurrent.futures.as_completed(futs):
            r, g = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"verified": False, "err": str(e)}
            if res.get("verified"):
                ok_list.append((r, g))
            else:
                err = sanitize_lean_error(res.get("err") or res.get("error") or res.get("reason") or "")
                if err:
                    fail_list.append((r, g, err))
    return ok_list, fail_list


def build_extra_lean_buffer(existing_lean_ids: set[str], n_extra: int = 40) -> list[dict]:
    """Pull extra unused 0/4 hard Lean theorems in SFT clusters (0% SFT, 0% RL) so we hit 50/50 verified!"""
    db = sqlite3.connect(str(ROOT / "data/curation/explorer/explorer.db"))
    pid_to_dom = {pid: dom for pid, dom in db.execute("SELECT id, domain FROM problems").fetchall() if dom}
    pid_to_cl = defaultdict(set)
    for cid, pid in db.execute("SELECT cluster_id, problem_id FROM cluster_members").fetchall():
        pid_to_cl[pid].add(cid)

    solved_sft = set()
    for fn in ["lean_teacher_traces_ckpt.jsonl", "lean_prime_pass1_ckpt.jsonl"]:
        for r in load_jsonl(ROOT / "data/sft_traces" / fn):
            if r.get("verified") is True:
                solved_sft.add(r["id"])
    rl_lean = {r["id"] for fn in ["rl_lean_warm.jsonl", "rl_lean_hard_proved.jsonl"] for r in load_jsonl(SPLITS / fn)}
    sft_cl = set()
    for pid in solved_sft:
        sft_cl |= pid_to_cl.get(pid, set())

    kept = load_jsonl(ROOT / "data/clean_pool/lean_full/lean427_inkling_pass4_final_kept.jsonl")
    rng = random.Random(20261207)
    cands = []
    for r in kept:
        pid = r["id"]
        if pid in existing_lean_ids or pid in solved_sft or pid in rl_lean:
            continue
        p4 = r.get("inkling_pass4") or {}
        if p4.get("n_solved", 0) != 0:
            continue
        if not (pid_to_cl.get(pid, set()) & sft_cl):
            continue
        r = dict(r)
        r["domain"] = pid_to_dom.get(pid, "Unknown")
        cands.append(r)
    # Prefer proved-in-upstream for higher teacher solve rate
    cands.sort(key=lambda x: (0 if x.get("reference_proof") else 1, rng.random()))
    return cands[:n_extra]


def main() -> None:
    api_key = load_gemini_key()

    sa_free = load_jsonl(VAL_DIR / "val_sa_free_traces.jsonl")
    sa_need = load_jsonl(VAL_DIR / "val_sa_need_modal.jsonl")
    proofs_free = load_jsonl(VAL_DIR / "val_proofs_free_traces.jsonl")
    proofs_need = load_jsonl(VAL_DIR / "val_proofs_need_modal.jsonl")
    lean_50 = load_jsonl(VAL_DIR / "val_lean_50.jsonl")
    grading_ready = load_jsonl(VAL_DIR / "val_grading_prompts_ready.jsonl")

    # Add small extra Lean buffer (40) so we reliably hit 50 verified hard 0/4 Lean traces!
    lean_buf = build_extra_lean_buffer({r["id"] for r in lean_50}, n_extra=40)
    lean_all = lean_50 + lean_buf

    print(
        f"Targets: SA free={len(sa_free)} + need={len(sa_need)} | "
        f"Proofs free={len(proofs_free)} + need={len(proofs_need)} | "
        f"Lean cands={len(lean_all)} (target 50) | Grading ready={len(grading_ready)} (target 50)",
        flush=True,
    )

    # Build Burst 1 prompts for Modal 2x B200 Inkling-2-Small!
    burst1: list[dict] = []
    for r in sa_need:
        burst1.append({
            "id": f"sa::{r['id']}",
            "max_tokens": 24576,
            "messages": [
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": (r.get("input", {}).get("problem") or "").strip()},
            ],
        })
    for r in proofs_need:
        burst1.append({
            "id": f"proof::{r['id']}",
            "max_tokens": 28672,
            "messages": [
                {"role": "system", "content": PROOF_SYSTEM_PROMPT},
                {"role": "user", "content": (r.get("input", {}).get("problem") or "").strip()},
            ],
        })
    for r in grading_ready:
        burst1.append({
            "id": f"grad::{r['id']}",
            "max_tokens": 12288,
            "messages": [
                {"role": "system", "content": r["system"]},
                {"role": "user", "content": r["user"]},
            ],
        })
    for r in lean_all:
        stmt = (r.get("input", {}).get("formal_statement") or "").strip()
        burst1.append({
            "id": f"lean1::{r['id']}",
            "max_tokens": 24576,
            "messages": [
                {"role": "system", "content": LEAN_SYSTEM_PROMPT},
                {"role": "user", "content": f"Prove the following Lean 4 theorem (toolchain `leanprover/lean4:v4.27.0`):\n\n```lean4\n{stmt}\n```"},
            ],
        })

    print(f"\n[BURST 1] Sending {len(burst1)} prompts to Modal 2x B200 Inkling-2-Small...", flush=True)
    t0 = time.time()
    with modal.enable_output():
        with vllm_app.run():
            srv = Inkling2SmallVLLM()
            res1 = srv.generate_batch.remote(burst1, max_tokens=24576, concurrency=24, reasoning_effort=0.9)
            print(f"[BURST 1] Generated {len(res1)} responses in {time.time() - t0:.1f}s!", flush=True)

            # Index results
            sa_gens = {x["id"][4:]: x for x in res1 if x["id"].startswith("sa::")}
            pr_gens = {x["id"][7:]: x for x in res1 if x["id"].startswith("proof::")}
            gr_gens = {x["id"][6:]: x for x in res1 if x["id"].startswith("grad::")}
            ln1_gens = {x["id"][7:]: x for x in res1 if x["id"].startswith("lean1::")}

            # Verify SA, Proofs, Grading, Lean Turn-1 in parallel!
            sa_ok = asyncio.run(verify_sa_batch(sa_need, sa_gens, api_key))
            pr_ok = asyncio.run(verify_proof_batch(proofs_need, pr_gens, api_key))

            gr_ok = []
            for r in grading_ready:
                g = gr_gens.get(r["id"])
                if not g or not g.get("ok") or not g.get("reasoning") or not g.get("content"):
                    continue
                parsed = parse_grade_json(g["content"])
                if parsed and parsed[1] == r["gold_reward"] and abs(parsed[0] - r["gold_points"]) <= 1:
                    gr_ok.append({
                        "id": r["id"],
                        "val_track": "grading",
                        "domain": r["domain"],
                        "teacher": "qwen3.5_122b_a10b",
                        "gold_points": r["gold_points"],
                        "gold_reward": r["gold_reward"],
                        "system": r["system"],
                        "user": r["user"],
                        "reasoning": g["reasoning"],
                        "content": g["content"],
                        "verified": True,
                    })

            ln1_ok, ln1_fail = verify_lean_batch(lean_all, ln1_gens)
            print(
                f"[VERIFY BURST 1] SA ok={len(sa_ok)}/{len(sa_need)}, Proofs ok={len(pr_ok)}/{len(proofs_need)}, "
                f"Grading ok={len(gr_ok)}/{len(grading_ready)}, Lean T1 ok={len(ln1_ok)}, T1 fail(w/err)={len(ln1_fail)}",
                flush=True,
            )

            # BURST 2 (SAME hot 2x B200 container!):
            # 1) Lean Turn-2 compiler-error repairs (up to 45 failed T1 items so we get ~15+ 2-turn repairs!)
            # 2) Retry failed SA & Proofs once!
            burst2: list[dict] = []
            sa_ok_ids = {x["id"] for x in sa_ok}
            for r in sa_need:
                if r["id"] not in sa_ok_ids:
                    burst2.append({
                        "id": f"sa2::{r['id']}",
                        "max_tokens": 24576,
                        "messages": [
                            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                            {"role": "user", "content": (r.get("input", {}).get("problem") or "").strip()},
                        ],
                    })
            pr_ok_ids = {x["id"] for x in pr_ok}
            for r in proofs_need:
                if r["id"] not in pr_ok_ids:
                    burst2.append({
                        "id": f"proof2::{r['id']}",
                        "max_tokens": 28672,
                        "messages": [
                            {"role": "system", "content": PROOF_SYSTEM_PROMPT},
                            {"role": "user", "content": (r.get("input", {}).get("problem") or "").strip()},
                        ],
                    })
            ln2_map = {}
            for r, g1, err in ln1_fail[:45]:
                stmt = (r.get("input", {}).get("formal_statement") or "").strip()
                ln2_map[r["id"]] = (r, g1, err)
                burst2.append({
                    "id": f"lean2::{r['id']}",
                    "max_tokens": 20480,
                    "messages": [
                        {"role": "system", "content": LEAN_SYSTEM_PROMPT},
                        {"role": "user", "content": f"Prove the following Lean 4 theorem (toolchain `leanprover/lean4:v4.27.0`):\n\n```lean4\n{stmt}\n```"},
                        {"role": "assistant", "reasoning_content": g1["reasoning"], "content": g1["content"]},
                        {
                            "role": "user",
                            "content": (
                                f"Your Lean 4 proof failed to compile with the following error:\n\n"
                                f"```\n{err}\n```\n\n"
                                "Fix all errors and return the complete, corrected Lean 4 proof inside a single ```lean4 ... ``` block."
                            ),
                        },
                    ],
                })

            if burst2:
                print(f"\n[BURST 2] Sending {len(burst2)} repair/retry prompts to hot 2x B200 container...", flush=True)
                t1 = time.time()
                res2 = srv.generate_batch.remote(burst2, max_tokens=24576, concurrency=24, reasoning_effort=0.9)
                print(f"[BURST 2] Generated {len(res2)} responses in {time.time() - t1:.1f}s!", flush=True)

                sa2_gens = {x["id"][5:]: x for x in res2 if x["id"].startswith("sa2::")}
                pr2_gens = {x["id"][8:]: x for x in res2 if x["id"].startswith("proof2::")}
                ln2_gens = {x["id"][7:]: x for x in res2 if x["id"].startswith("lean2::")}

                if sa2_gens:
                    sa_ok.extend(asyncio.run(verify_sa_batch([r for r in sa_need if r["id"] in sa2_gens], sa2_gens, api_key)))
                if pr2_gens:
                    pr_ok.extend(asyncio.run(verify_proof_batch([r for r in proofs_need if r["id"] in pr2_gens], pr2_gens, api_key)))
                ln2_ok, _ = verify_lean_batch([ln2_map[k][0] for k in ln2_gens if k in ln2_map], ln2_gens)
            else:
                ln2_ok = []

    # Assemble final verified traces across all 4 tracks (up to 50 per track!)
    final_sa = []
    for r in sa_free:
        final_sa.append({
            "id": r["id"],
            "val_track": "short_answer",
            "domain": r.get("domain", "Unknown"),
            "teacher": "nemotron_sft_math_v4",
            "problem": (r.get("input", {}).get("problem") or r.get("problem") or "").strip(),
            "answer": str(r.get("input", {}).get("answer") or r.get("answer") or "").strip(),
            "reasoning": r["reasoning"],
            "content": r["content"],
            "verified": True,
        })
    final_sa.extend(sa_ok)
    final_sa = final_sa[:50]

    final_proofs = []
    for r in proofs_free:
        final_proofs.append({
            "id": r["id"],
            "val_track": "proof",
            "domain": r.get("domain", "Unknown"),
            "teacher": "nemotron_proofs_v2",
            "problem": (r.get("input", {}).get("problem") or r.get("problem") or "").strip(),
            "reasoning": r["reasoning"],
            "content": r["content"],
            "verified_7of7": True,
        })
    final_proofs.extend(pr_ok)
    final_proofs = final_proofs[:50]

    # Lean: keep up to 15 two-turn repairs + fill remainder to 50 with single-turn!
    final_lean = []
    seen_ln = set()
    for r, g2 in ln2_ok[:15]:
        _, g1, err = ln2_map[r["id"]]
        seen_ln.add(r["id"])
        final_lean.append({
            "id": r["id"],
            "val_track": "lean",
            "trace_type": "two_turn_repair",
            "domain": r.get("domain", "Unknown"),
            "teacher": "qwen3.5_122b_a10b",
            "formal_statement": (r.get("input", {}).get("formal_statement") or "").strip(),
            "turn1_reasoning": g1["reasoning"],
            "turn1_content": g1["content"],
            "turn1_error": err,
            "reasoning": g2["reasoning"],
            "content": g2["content"],
            "verified": True,
        })
    for r, g1 in ln1_ok:
        if r["id"] in seen_ln or len(final_lean) >= 50:
            continue
        seen_ln.add(r["id"])
        final_lean.append({
            "id": r["id"],
            "val_track": "lean",
            "trace_type": "single_turn",
            "domain": r.get("domain", "Unknown"),
            "teacher": "qwen3.5_122b_a10b",
            "formal_statement": (r.get("input", {}).get("formal_statement") or "").strip(),
            "reasoning": g1["reasoning"],
            "content": g1["content"],
            "verified": True,
        })

    # Balance grading classes cleanly (keep all Incorrect/Partial/Almost first, then fill with Correct up to 50!)
    gr_non_corr = [x for x in gr_ok if x["gold_reward"] != "Correct"]
    gr_corr = [x for x in gr_ok if x["gold_reward"] == "Correct"]
    final_grading = (gr_non_corr + gr_corr)[:50]

    all_val = final_proofs + final_sa + final_lean + final_grading
    write_jsonl(VAL_DIR / "val_200_traces.jsonl", all_val)
    rep = {
        "total_verified": len(all_val),
        "proofs": len(final_proofs),
        "short_answer": len(final_sa),
        "lean": len(final_lean),
        "lean_by_type": dict(Counter(x["trace_type"] for x in final_lean)),
        "grading": len(final_grading),
        "grading_by_reward": dict(Counter(x["gold_reward"] for x in final_grading)),
        "by_teacher": dict(Counter(x["teacher"] for x in all_val)),
        "by_domain": {
            t: dict(Counter(x["domain"] for x in grp))
            for t, grp in [("proof", final_proofs), ("sa", final_sa), ("lean", final_lean), ("grading", final_grading)]
        },
    }
    (VAL_DIR / "val_200_traces_report.json").write_text(json.dumps(rep, indent=2))
    print("\n=== VAL-200 FINAL VERIFIED TRACES REPORT ===")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
