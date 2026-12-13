#!/usr/bin/env python3
"""Stage 5 of Hard-First Diverse Geometry Proof Curation:
  5A. Generate reference-backed 7-point IMO Geometry rubrics for all 180 Stage-4 winners
      via Gemini 3.1 Pro (`gemini-3.1-pro-preview`, direct GEMINI_API_KEY + OpenRouter fallback).
  5B. IN PARALLEL: Distill full CoT + proof traces for all 180 winners via OpenRouter
      `deepseek/deepseek-v4-pro` (NOT 0813), storing exact SFT schema (`reasoning_content` + `content`),
      enforcing `finish_reason == "stop"`, non-empty proof, and anti-loop checks.
  5C. Run 4 independent binary verifications per finished proof via Gemini 3 Flash
      (`gemini-3-flash-preview`, thinking=medium, temp=0.7, direct + OpenRouter fallback),
      keeping ONLY unanimous 4/4 `correct == true` proofs -> `geom_gold_4of4_sft_ready.jsonl`.

Zero Gemini text ever enters SFT; Gemini is strictly used for rubric design and verification.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "geom_hard_first_curation"
STAGE4_IN = OUT_DIR / "stage4_hard_diverse_180.jsonl"
RUBRIC_CKPT = OUT_DIR / "stage5a_rubrics_180.jsonl"
TRACE_CKPT = OUT_DIR / "stage5b_v4pro_traces_180.jsonl"
VERIFY_CKPT = OUT_DIR / "stage5c_verify_4x.jsonl"
GOLD_OUT = OUT_DIR / "geom_gold_4of4_sft_ready.jsonl"
SUMMARY_OUT = OUT_DIR / "stage5_summary.json"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
PRO_MODEL = "gemini-3.1-pro-preview"
FLASH_MODEL = "gemini-3-flash-preview"
TEACHER_MODEL = "deepseek/deepseek-v4-pro"

# Exact SFT proof_sampled system prompt
SFT_PROOF_SYS = (
    "You are an expert International Mathematical Olympiad (IMO) mathematician. "
    "Write a complete, rigorous, self-contained mathematical proof. "
    "State every lemma, case split, and boundary condition explicitly. "
    "Do not skip steps or rely on hand-waving. "
    "If the problem asks to find all objects satisfying a condition, prove both that your candidates work and that no others exist."
)

RUBRIC_SYS = """You are an IMO Gold Medalist and Chief Geometry Coordinator.
Given an Olympiad Geometry PROBLEM and a Reference Solution, write a crisp, self-contained **7-Point IMO Milestone Rubric** and verification checklist:
1. Briefly verify the mathematical validity of the reference solution (note if any subtle configuration case or directed-angle assumption needs care).
2. Allocate exactly 7 whole integer points across the essential geometric milestones (remember: valid alternative proofs via synthetic, projective, inversion, harmonic bundles, complex numbers, barycentrics, or trig are all equally eligible for full credit).
3. Explicitly list critical geometry pitfalls to check: unproved collinearity/concyclicity, hidden configuration dependence (acute vs obtuse, internal vs external tangency, point ordering), unjustified angle-chasing leaps, division by zero in coordinate/trig setups, or circular reasoning.

Keep the rubric concise and structured under `## 7-Point IMO Geometry Rubric` and `## Critical Pitfalls to Verify`."""

FLASH_SYS = """You are a meticulous, objective IMO Geometry Proof Verifier performing strict binary proof verification.
You are given:
- [Problem Statement]
- [Reference Solution & 7-Point Milestone Rubric]
- [Candidate Final Proof] (the final proof emitted after reasoning)

Verify the Candidate Final Proof step by step:
1. Check whether every geometric claim, concyclicity, collinearity, similarity, angle chase, inversion/projective/coordinate/trigonometric step, and configuration case is mathematically valid and justified.
2. Valid alternative proof approaches (synthetic, analytic, complex, barycentric, trigonometric, projective) that rigorously prove the full statement deserve FULL CREDIT (`"correct": true`, `7` points) even if they differ completely from the reference solution.
3. Mark `"correct": false` if there is ANY fatal flaw: unjustified non-trivial geometric claim, false angle/orientation step, broken coordinate/algebra computation, circular reasoning, unproved configuration assumption that breaks in a valid case, or incomplete proof. Minor harmless notation typos that do not break mathematical rigor still count as `"correct": true`.

Return ONLY a valid JSON object inside ```json ... ``` with keys:
{
  "correct": true or false,
  "points": integer 0 to 7,
  "errors": ["concise list of any logical gaps or errors, empty if correct"],
  "brief_reason": "1-2 concise sentences justifying the binary verdict"
}"""


def load_env_key(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val and (ROOT / ".env").exists():
        for ln in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
            if ln.startswith(f"{name}="):
                val = ln.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not val:
        raise RuntimeError(f"Missing required env key: {name}")
    return val


def detect_loop(text: str) -> bool:
    if len(text) < 600:
        return False
    tail = text[-3000:]
    for step, thresh in ((40, 6), (24, 9), (80, 5)):
        if len(tail) < step * thresh:
            continue
        seen: dict[str, int] = {}
        stride = step // 2
        for i in range(0, len(tail) - step + 1, stride):
            sub = tail[i : i + step]
            if not sub.strip():
                continue
            c = seen.get(sub, 0) + 1
            if c >= thresh:
                return True
            seen[sub] = c
    return False


def parse_json_verdict(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    raw = m.group(1) if m else None
    if raw is None:
        m2 = re.search(r"\{.*\}", text, flags=re.S)
        raw = m2.group(0) if m2 else None
    if raw is None:
        return None
    try:
        obj = json.loads(raw, strict=False)
    except Exception:
        mc = re.search(r'"correct"\s*:\s*(true|false)', raw, re.I)
        mp = re.search(r'"points"\s*:\s*(\d+)', raw)
        if not mc:
            return None
        obj = {
            "correct": mc.group(1).lower() == "true",
            "points": int(mp.group(1)) if mp else (7 if mc.group(1).lower() == "true" else 0),
            "errors": [],
            "brief_reason": "",
        }
    if "correct" not in obj:
        return None
    corr = bool(obj["correct"])
    pts = obj.get("points")
    pts = int(round(float(pts))) if pts is not None else (7 if corr else 0)
    pts = max(0, min(7, pts))
    errs = obj.get("errors")
    if not isinstance(errs, list):
        errs = [str(errs)] if errs else []
    return {
        "correct": corr,
        "points": pts,
        "errors": [str(e)[:180] for e in errs[:5]],
        "brief_reason": str(obj.get("brief_reason") or "")[:260],
    }


async def call_gemini_or_fallback(
    client: httpx.AsyncClient,
    direct_sem: asyncio.Semaphore,
    or_sem: asyncio.Semaphore,
    gkey: str,
    or_key: str,
    model: str,
    sys_prompt: str,
    user_prompt: str,
    temperature: float,
    thinking_level: str,
    max_output_tokens: int,
    direct_state: dict[str, int],
) -> tuple[str, str, float, str]:
    """Returns (text, backend, cost_usd, error)."""
    # Try direct GEMINI_API_KEY first unless we've seen persistent daily quota exhaustion
    if direct_state.get("consec_429", 0) < 6:
        url = f"{GEMINI_API_BASE}/{model}:generateContent?key={gkey}"
        payload = {
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "thinkingConfig": {"thinkingLevel": thinking_level},
            },
        }
        for att in range(3):
            try:
                async with direct_sem:
                    resp = await client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    cands = data.get("candidates") or []
                    if cands:
                        parts = (cands[0].get("content") or {}).get("parts") or []
                        txt = next(
                            (p["text"] for p in reversed(parts) if "text" in p and not p.get("thought")),
                            parts[-1].get("text", "") if parts else "",
                        )
                        if txt.strip():
                            direct_state["consec_429"] = 0
                            return txt.strip(), "gemini_direct", 0.0, ""
                elif resp.status_code == 429:
                    direct_state["consec_429"] = direct_state.get("consec_429", 0) + 1
                    await asyncio.sleep(2.0 * (att + 1))
                    if direct_state["consec_429"] >= 4:
                        break
                else:
                    await asyncio.sleep(1.5 * (att + 1))
            except Exception:
                await asyncio.sleep(1.5 * (att + 1))

    # OpenRouter fallback
    or_model = f"google/{model}"
    headers = {"Authorization": f"Bearer {or_key}", "Content-Type": "application/json"}
    or_payload = {
        "model": or_model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_output_tokens,
        "reasoning": {"effort": thinking_level},
    }
    last_err = ""
    for att in range(6):
        try:
            async with or_sem:
                resp = await client.post(OPENROUTER_URL, json=or_payload, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                if "error" not in data:
                    ch = (data.get("choices") or [{}])[0]
                    txt = ((ch.get("message") or {}).get("content") or "").strip()
                    cost = float((data.get("usage") or {}).get("cost") or 0.0)
                    if txt:
                        return txt, f"openrouter_{model}", cost, ""
                    last_err = "empty_content"
                else:
                    last_err = str(data["error"])[:120]
            else:
                last_err = f"http_{resp.status_code}:{resp.text[:100]}"
            await asyncio.sleep(min(25.0, 2.0 * (1.7 ** att)))
        except Exception as e:
            last_err = f"exc:{type(e).__name__}:{str(e)[:80]}"
            await asyncio.sleep(min(25.0, 2.0 * (1.7 ** att)))
    return "", "failed", 0.0, last_err


async def run_5a_rubrics(
    client: httpx.AsyncClient,
    rows: list[dict[str, Any]],
    gkey: str,
    or_key: str,
) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if RUBRIC_CKPT.exists():
        for l in RUBRIC_CKPT.open(encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("rubric"):
                    done[r["id"]] = r

    todo = [r for r in rows if r["id"] not in done]
    print(f"[Stage 5A Rubrics] total={len(rows)} | cached={len(done)} | todo={len(todo)}", flush=True)
    if not todo:
        return done

    direct_sem = asyncio.Semaphore(8)
    or_sem = asyncio.Semaphore(16)
    write_lock = asyncio.Lock()
    dstate = {"consec_429": 0}
    t0 = time.time()
    prog = {"done": 0, "ok": 0, "cost": 0.0, "bk": Counter()}

    async def _one(row: dict[str, Any]) -> None:
        u = (
            f"## Olympiad Geometry Problem\n{row['input']}\n\n"
            f"## Reference Solution\n{row['reference_solution'][:7000]}\n\n"
            "Produce the concise 7-Point IMO Geometry Rubric and Critical Pitfalls checklist."
        )
        txt, bk, cost, err = await call_gemini_or_fallback(
            client, direct_sem, or_sem, gkey, or_key,
            PRO_MODEL, RUBRIC_SYS, u, temperature=0.2,
            thinking_level="medium", max_output_tokens=8192, direct_state=dstate,
        )
        rec = {"id": row["id"], "rubric": txt, "backend": bk, "cost_usd": cost, "error": err}
        async with write_lock:
            if txt:
                with RUBRIC_CKPT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[row["id"]] = rec
                prog["ok"] += 1
            prog["done"] += 1
            prog["cost"] += cost
            prog["bk"][bk] += 1
            if prog["done"] % 20 == 0 or prog["done"] == len(todo):
                print(
                    f"  [5A Rubrics] {prog['done']:3d}/{len(todo)} ok={prog['ok']} "
                    f"cost=${prog['cost']:.3f} bk={dict(prog['bk'])} ({(time.time()-t0)/60:.1f}m)",
                    flush=True,
                )

    await asyncio.gather(*(_one(r) for r in todo))
    return done


async def run_5b_distill(
    client: httpx.AsyncClient,
    rows: list[dict[str, Any]],
    or_key: str,
) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if TRACE_CKPT.exists():
        for l in TRACE_CKPT.open(encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("ok"):
                    done[r["id"]] = r

    todo = [r for r in rows if r["id"] not in done]
    print(f"[Stage 5B Distill {TEACHER_MODEL}] total={len(rows)} | cached={len(done)} | todo={len(todo)}", flush=True)
    if not todo:
        return done

    sem = asyncio.Semaphore(24)
    write_lock = asyncio.Lock()
    headers = {"Authorization": f"Bearer {or_key}", "Content-Type": "application/json"}
    t0 = time.time()
    prog = {"done": 0, "finished": 0, "trunc": 0, "loop": 0, "err": 0, "tok": 0, "cost": 0.0}

    async def _one(row: dict[str, Any]) -> None:
        payload = {
            "model": TEACHER_MODEL,
            "messages": [
                {"role": "system", "content": SFT_PROOF_SYS},
                {"role": "user", "content": row["input"]},
            ],
            "max_tokens": 52000,
            "temperature": 0.8,
            "top_p": 0.95,
            "seed": 77000 + (abs(hash(row["id"])) % 100000),
        }
        rec: dict[str, Any] = {"id": row["id"], "ok": False, "error": ""}
        t_start = time.time()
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
                        parts = content.split("</think>", 1)
                        reasoning = parts[0].replace("<think>", "").strip()
                        content = parts[1].strip()
                    fin = ch.get("finish_reason") or ""
                    usage = data.get("usage") or {}
                    ptok = int(usage.get("prompt_tokens") or 0)
                    ctok = int(usage.get("completion_tokens") or 0)
                    cost = float(usage.get("cost") or 0.0)
                    looped = detect_loop(reasoning) or detect_loop(content)
                    rec = {
                        "id": row["id"],
                        "ok": True,
                        "teacher": "deepseek_v4_pro",
                        "provider": data.get("provider") or "",
                        "finish_reason": fin,
                        "loop_detected": looped,
                        "reasoning_content": reasoning,
                        "content": content,
                        "prompt_tokens": ptok,
                        "completion_tokens": ctok,
                        "total_tokens": ptok + ctok,
                        "cost_usd": cost,
                        "wall_s": round(time.time() - t_start, 2),
                        "error": "",
                    }
                    break
                rec["error"] = f"http_{resp.status_code}:{resp.text[:120]}"
                await asyncio.sleep(min(35.0, 2.5 * (1.7 ** att)))
            except Exception as e:
                rec["error"] = f"exc:{type(e).__name__}:{str(e)[:100]}"
                await asyncio.sleep(min(35.0, 2.5 * (1.7 ** att)))

        async with write_lock:
            if rec["ok"]:
                with TRACE_CKPT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[row["id"]] = rec
                if rec["finish_reason"] == "stop" and rec["content"] and not rec["loop_detected"]:
                    prog["finished"] += 1
                elif rec["loop_detected"]:
                    prog["loop"] += 1
                else:
                    prog["trunc"] += 1
                prog["tok"] += rec["completion_tokens"]
                prog["cost"] += rec["cost_usd"]
            else:
                prog["err"] += 1
            prog["done"] += 1
            if prog["done"] % 15 == 0 or prog["done"] == len(todo):
                dt = max(1.0, time.time() - t0)
                print(
                    f"  [5B V4-Pro] {prog['done']:3d}/{len(todo)} | fin_clean={prog['finished']} "
                    f"trunc={prog['trunc']} loop={prog['loop']} err={prog['err']} "
                    f"| tok={prog['tok']/1e6:.2f}M ({prog['tok']/dt:.0f} tok/s) "
                    f"| cost=${prog['cost']:.3f} ({dt/60:.1f}m)",
                    flush=True,
                )

    await asyncio.gather(*(_one(r) for r in todo))
    return done


async def run_5c_verify_4x(
    client: httpx.AsyncClient,
    rows: list[dict[str, Any]],
    rubrics: dict[str, dict[str, Any]],
    traces: dict[str, dict[str, Any]],
    gkey: str,
    or_key: str,
) -> dict[str, list[dict[str, Any]]]:
    done_votes: dict[str, dict[int, dict[str, Any]]] = {}
    if VERIFY_CKPT.exists():
        for l in VERIFY_CKPT.open(encoding="utf-8"):
            if l.strip():
                v = json.loads(l)
                if v.get("parsed_ok"):
                    done_votes.setdefault(v["id"], {})[int(v["vote_idx"])] = v

    # Only verify finished, non-empty, non-looping traces
    eligible = []
    for r in rows:
        tr = traces.get(r["id"])
        if tr and tr.get("ok") and tr.get("finish_reason") == "stop" and tr.get("content") and not tr.get("loop_detected"):
            eligible.append(r)

    jobs: list[tuple[dict[str, Any], int]] = []
    for r in eligible:
        existing = done_votes.get(r["id"], {})
        for k in range(4):
            if k not in existing:
                jobs.append((r, k))

    print(
        f"[Stage 5C Verify 4x Flash] eligible_traces={len(eligible)}/{len(rows)} | "
        f"cached_votes={sum(len(v) for v in done_votes.values())} | todo_votes={len(jobs)}",
        flush=True,
    )
    if not jobs:
        return {rid: [vs[k] for k in sorted(vs)] for rid, vs in done_votes.items()}

    direct_sem = asyncio.Semaphore(12)
    or_sem = asyncio.Semaphore(24)
    write_lock = asyncio.Lock()
    dstate = {"consec_429": 0}
    t0 = time.time()
    prog = {"done": 0, "pass": 0, "fail": 0, "err": 0, "cost": 0.0, "bk": Counter()}

    async def _one(row: dict[str, Any], vote_idx: int) -> None:
        rid = row["id"]
        rub = (rubrics.get(rid) or {}).get("rubric") or ""
        cand = traces[rid]["content"]
        u = (
            f"## [Problem Statement]\n{row['input']}\n\n"
            f"## [Reference Solution]\n{row['reference_solution'][:5500]}\n\n"
            f"## [7-Point Milestone Rubric]\n{rub[:5000]}\n\n"
            f"## [Candidate Final Proof]\n{cand[:18000]}\n\n"
            "Verify this candidate proof strictly step-by-step and return ONLY JSON inside ```json ... ```."
        )
        parsed = None
        bk_used, total_cost, last_err = "", 0.0, ""
        for att in range(3):
            txt, bk, cost, err = await call_gemini_or_fallback(
                client, direct_sem, or_sem, gkey, or_key,
                FLASH_MODEL, FLASH_SYS, u, temperature=0.7,
                thinking_level="medium", max_output_tokens=8192, direct_state=dstate,
            )
            bk_used = bk
            total_cost += cost
            last_err = err
            parsed = parse_json_verdict(txt)
            if parsed is not None:
                break
            last_err = f"parse_fail:{txt[:80]}"

        rec = {
            "id": rid,
            "vote_idx": vote_idx,
            "parsed_ok": parsed is not None,
            "correct": bool(parsed["correct"]) if parsed else False,
            "points": int(parsed["points"]) if parsed else 0,
            "errors": parsed["errors"] if parsed else [last_err],
            "brief_reason": parsed["brief_reason"] if parsed else last_err,
            "backend": bk_used,
            "cost_usd": total_cost,
        }
        async with write_lock:
            if rec["parsed_ok"]:
                with VERIFY_CKPT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_votes.setdefault(rid, {})[vote_idx] = rec
                if rec["correct"]:
                    prog["pass"] += 1
                else:
                    prog["fail"] += 1
            else:
                prog["err"] += 1
            prog["done"] += 1
            prog["cost"] += total_cost
            prog["bk"][bk_used] += 1
            if prog["done"] % 40 == 0 or prog["done"] == len(jobs):
                print(
                    f"  [5C Flash 4x] {prog['done']:3d}/{len(jobs)} | pass={prog['pass']} fail={prog['fail']} err={prog['err']} "
                    f"| cost=${prog['cost']:.3f} bk={dict(prog['bk'])} ({(time.time()-t0)/60:.1f}m)",
                    flush=True,
                )

    await asyncio.gather(*(_one(r, k) for r, k in jobs))
    return {rid: [vs[k] for k in sorted(vs)] for rid, vs in done_votes.items()}


async def main() -> None:
    or_key = load_env_key("OPENROUTER_API_KEY")
    gkey = load_env_key("GEMINI_API_KEY")
    rows = [json.loads(l) for l in STAGE4_IN.open(encoding="utf-8") if l.strip()]

    t_all = time.time()
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0)) as client:
        # Run Stage 5A (Gemini 3.1 Pro rubrics) & Stage 5B (DeepSeek V4 Pro distillation) IN PARALLEL!
        rubrics, traces = await asyncio.gather(
            run_5a_rubrics(client, rows, gkey, or_key),
            run_5b_distill(client, rows, or_key),
        )
        # Stage 5C: 4x Gemini 3 Flash binary verification
        votes_by_id = await run_5c_verify_4x(client, rows, rubrics, traces, gkey, or_key)

    # Assemble final unanimous 4/4 gold SFT-ready Geometry proofs
    vote_hist = Counter()
    gold_rows = []
    covered_clusters: set[str] = set()
    for r in rows:
        rid = r["id"]
        tr = traces.get(rid)
        vs = votes_by_id.get(rid, [])
        if not tr or not tr.get("ok") or tr.get("finish_reason") != "stop" or not tr.get("content") or tr.get("loop_detected"):
            vote_hist["not_finished_or_loop"] += 1
            continue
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
                "teacher": "deepseek_v4_pro",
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

    with GOLD_OUT.open("w", encoding="utf-8") as f:
        for gr in gold_rows:
            f.write(json.dumps(gr, ensure_ascii=False) + "\n")

    cost_5a = sum(float(x.get("cost_usd", 0.0)) for x in rubrics.values())
    cost_5b = sum(float(x.get("cost_usd", 0.0)) for x in traces.values())
    cost_5c = sum(float(v.get("cost_usd", 0.0)) for vs in votes_by_id.values() for v in vs)
    comp_toks = [gr["num_assistant_tokens"] for gr in gold_rows]
    summary = {
        "input_n": len(rows),
        "rubrics_ok": len(rubrics),
        "traces_ok": len(traces),
        "traces_finished_clean": sum(1 for t in traces.values() if t.get("finish_reason") == "stop" and t.get("content") and not t.get("loop_detected")),
        "vote_histogram": dict(vote_hist),
        "gold_4of4_count": len(gold_rows),
        "gold_unique_l3_clusters": len(covered_clusters),
        "gold_mean_asst_tokens": round(sum(comp_toks) / max(1, len(comp_toks)), 1),
        "gold_max_asst_tokens": max(comp_toks) if comp_toks else 0,
        "cost_5a_rubrics_usd": round(cost_5a, 4),
        "cost_5b_v4pro_usd": round(cost_5b, 4),
        "cost_5c_flash4x_usd": round(cost_5c, 4),
        "total_stage5_cost_usd": round(cost_5a + cost_5b + cost_5c, 4),
        "wall_minutes": round((time.time() - t_all) / 60.0, 2),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ STAGE 5 FINAL SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
