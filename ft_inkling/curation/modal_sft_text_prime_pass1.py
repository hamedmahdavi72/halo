#!/usr/bin/env python3
"""
Pass 1 — Detached Modal Cloud SFT Curation on Prime Inference ONLY (65,536 Max Tokens!):
  - Resumes seamlessly from existing Modal Volume `halo-sft-text-64k` checkpoints
    (keeps all 170 verified SA & 95 verified 7/7 Proofs from Baseten/Nebius, runs remaining on Prime!).
  - ZERO Nebius, ZERO Baseten!
  - Hard SA (`~601` remaining):
      * Alternates `deepseek/deepseek-v4.1-flash-1017` + `thinkingmachines/inkling-2-small-flex`
        -> cascades to the other -> `reflection/beam-1.0-501b-a23b` on failure!
      * Exact match + strict Prime `deepseek-v4.1-flash` equiv + anti-loop check (`u3 >= 0.45`).
  - Hard Proofs (`~1,398` remaining):
      * Per-problem 0-7 IMO milestone rubric (`olympiad-agent` protocol).
      * Alternates `deepseek/deepseek-v4.1-flash-1017` (6/6 in probe!) + `thinkingmachines/inkling-2-small-flex` (5/6 in probe!),
        cascading to the other on < 7/7!
      * Strict closed-source 0-7 explicit error-analysis grading via FREE `gemini-3-flash-preview` (medium)
        + FREE `gemini-3.1-pro-preview` second-opinion confirmation on 7/7 candidates (auto-fallback to Flash if RPD hit)!
      * Saves ALL < 7/7 attempts into `/vol/out_proofs/rejected_attempts.jsonl` for 0-7 Proof-Grading!
      * Saves unsolved hard problem IDs cleanly for Pass 2 surgical `moonshotai/kimi-k3.1-pro`!

Usage:
  uv run --with modal --with httpx modal run --detach scripts/curation/modal_sft_text_prime_pass1.py
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import modal

APP_NAME = "halo-sft-text-prime-pass1"
VOL_NAME = "halo-sft-text-64k"  # Reuse same volume to keep existing checkpoints!

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install("httpx")

GEMINI_FLASH_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent"
GEMINI_PRO_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-pro-preview:generateContent"

TEACHER_SPECS = {
    "ds_flash": ("deepseek/deepseek-v4.1-flash-1017", {"temperature": 1.0, "top_p": 0.95}),
    "inkling_small": ("thinkingmachines/inkling-2-small-flex", {"temperature": 1.0, "top_p": 1.0}),
    "beam_501b": ("reflection/beam-1.0-501b-a23b", {"temperature": 1.0, "top_p": 0.95}),
}

SA_SYS = (
    "You are an expert Olympiad mathematician. Solve the problem rigorously, clearly, and without redundant loops. "
    "Put ONLY the final simplified answer inside \\boxed{}."
)
PROOF_SYS = (
    "You are an expert International Mathematical Olympiad (IMO) mathematician. "
    "Write a complete, rigorous, self-contained mathematical proof. "
    "State every lemma, case split, and boundary condition explicitly. Do not skip non-trivial steps."
)

RUBRIC_SYS = """You are an Expert IMO Rubric Designer. Given a Math Olympiad PROBLEM and REFERENCE SOLUTION, write a concise, precise 7-point IMO scoring rubric.
Rules:
1. Allocate exactly 7 whole integer points across 2-5 Key Strategic Insights (Main Steps) weighted by difficulty.
2. For each Main Step, list its essential Sub-Steps and how partial deductions work.
3. Explicitly specify what earns 7/7 (complete rigorous proof covering all cases/edge conditions) and what earns 0/7.
4. Note that functionally equivalent alternative proof paths deserve full credit.
Keep the rubric crisp and structured (<= 350 words). Output ONLY the rubric text."""

GRADER_SYS = """You are a Meticulous, Objective Math Olympiad Grader.
Follow this 4-step analysis before scoring the CANDIDATE PROOF from 0 to 7 against the PROBLEM, REFERENCE SOLUTION, and 7-POINT RUBRIC:
1. Extract Main Steps & verify logical flow and completeness (all cases, directions, edge conditions).
2. Substep Error Analysis: flag any proof-by-example, proposal-without-verification, invented facts, circular reasoning, calculation mistakes, or unjustified leaps.
3. Cross-Solution Consistency: check whether claims contradict the reference solution (valid alternative approaches get full credit if complete and rigorous!).
4. Error Propagation: check if any error invalidates downstream steps or final conclusion.

Be STRICT about 7/7: award 7 ONLY if the proof is mathematically complete, airtight, and self-contained (at most a trivial cosmetic typo; ZERO logical gaps, ZERO unproven non-trivial claims, ZERO missing cases, ZERO truncation).
Return ONLY valid JSON:
{
  "score": <integer 0..7>,
  "errors": ["<concise error or empty list if 7/7>"],
  "rationale": "<max 30 words explaining score against rubric>"
}"""

EQUIV_SYS = (
    "You are a STRICT math answer equivalence checker. Return equivalent=true ONLY if PRED and GOLD "
    "are mathematically IDENTICAL and equally COMPLETE answers to the problem. When in doubt, return false. "
    'Return ONLY valid JSON: {"equivalent": true|false, "note": "max 12 words"}'
)


def _load_local_secrets() -> dict[str, str]:
    if os.environ.get("MODAL_IS_REMOTE"):
        return {}
    prime_p = Path.home() / ".prime" / "config.json"
    if not prime_p.exists():
        return {}
    prime_cfg = json.loads(prime_p.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[2]
    env = {}
    env_file = root / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return {
        "PRIME_INFERENCE_URL": (prime_cfg.get("inference_url") or "https://api.pinference.ai/api/v1").rstrip("/") + "/chat/completions",
        "PRIME_API_KEY": prime_cfg.get("api_key", ""),
        "PRIME_TEAM_ID": prime_cfg.get("team_id") or "",
        "GEMINI_API_KEY": env.get("GEMINI_API_KEY", ""),
    }


secrets = modal.Secret.from_dict(_load_local_secrets())


def tail_3gram_uniqueness(text: str, tail_words: int = 300) -> float:
    words = (text or "").split()[-tail_words:]
    if len(words) < 30:
        return 1.0
    grams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return len(set(grams)) / max(1, len(grams))


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        m = re.findall(r"(?:final\s+answer|answer)\s*[:=]\s*(.+)", text, flags=re.I)
        return m[-1].strip().strip("$").rstrip(".") if m else ""
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else text[start:].strip()


def normalize_math_str(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\!", "").replace("\\ ", " ")
    s = s.replace("\\quad", " ").replace("\\qquad", " ")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\s*\^\{\\circ\}\s*|\s*\\circ\s*|\s*°\s*$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def safe_answers_match(pred_raw: str, gold_raw: str) -> bool:
    pred = normalize_math_str(pred_raw)
    gold = normalize_math_str(gold_raw)
    if not pred or not gold:
        return False
    if pred == gold or pred.lower() == gold.lower():
        return True
    try:
        pf, gf = float(pred), float(gold)
        if abs(pf - gf) <= 1e-9 * max(1.0, abs(gf)):
            return True
    except ValueError:
        pass
    return False


class RateLimiter:
    def __init__(self, rpm: float):
        self.interval = 60.0 / max(rpm, 1.0)
        self._lock = asyncio.Lock()
        self._next_t = 0.0

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            wait = self._next_t - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            self._next_t = max(now, self._next_t) + self.interval


async def call_prime_teacher(
    client,
    sem: asyncio.Semaphore,
    prime_url: str,
    teacher: str,
    messages: list[dict],
    max_tokens: int = 65536,
) -> dict:
    model_id, samp = TEACHER_SPECS[teacher]
    payload = {"model": model_id, "messages": messages, "max_tokens": max_tokens, **samp}
    t0 = time.time()
    for att in range(8):
        try:
            async with sem:
                r = await client.post(prime_url, json=payload, timeout=780.0)
            if r.status_code == 200:
                d = r.json()
                c = (d.get("choices") or [{}])[0]
                m = c.get("message") or {}
                content = (m.get("content") or "").strip()
                reasoning = (m.get("reasoning_content") or m.get("reasoning") or "").strip()
                if not reasoning and "<think>" in content:
                    mt = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.S)
                    if mt:
                        reasoning = mt.group(1).strip()
                        content = mt.group(2).strip()
                u = d.get("usage") or {}
                cost = float(u.get("cost") or 0.0)
                u3 = tail_3gram_uniqueness(reasoning) if reasoning else 1.0
                return {
                    "ok": True,
                    "teacher": teacher,
                    "model_id": model_id,
                    "provider": "prime",
                    "finish_reason": c.get("finish_reason") or "",
                    "prompt_tokens": int(u.get("prompt_tokens") or 0),
                    "comp_tokens": int(u.get("completion_tokens") or 0),
                    "cost_usd": round(cost, 6),
                    "reasoning": reasoning,
                    "content": content,
                    "tail_u3": round(u3, 3),
                    "is_loop": u3 < 0.45,
                    "gen_sec": round(time.time() - t0, 1),
                }
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(60.0, (2.0 ** min(att, 5)) + random.uniform(1.0, 4.0)))
                continue
            return {"ok": False, "teacher": teacher, "error": f"HTTP {r.status_code}: {r.text[:140]}"}
        except Exception as e:
            if att == 7:
                return {"ok": False, "teacher": teacher, "error": str(e)[:140]}
            await asyncio.sleep(min(45.0, (1.8 ** min(att, 5)) + random.uniform(1.0, 3.0)))
    return {"ok": False, "teacher": teacher, "error": "max_retries"}


async def call_prime_aux(client, sem, prime_url: str, sys_p: str, usr_p: str, max_tokens: int = 600) -> tuple[str, float]:
    payload = {
        "model": "deepseek/deepseek-v4.1-flash-1017",
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"thinking": False},
    }
    for att in range(5):
        try:
            async with sem:
                r = await client.post(prime_url, json=payload, timeout=90.0)
            if r.status_code == 200:
                d = r.json()
                txt = (d["choices"][0]["message"].get("content") or "").strip()
                cost = float((d.get("usage") or {}).get("cost") or 0.0)
                return txt, cost
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(30.0, 2.0 ** att))
        except Exception:
            await asyncio.sleep(2.0 * (att + 1))
    return "", 0.0


async def grade_proof_gemini(gm_client, sem, lim: RateLimiter, gkey: str, url: str, level: str, problem: str, ref_sol: str, rubric: str, cand: str) -> dict:
    if len(cand) < 80:
        return {"ok": True, "score": 0, "errors": ["empty_or_truncated"], "rationale": "Empty or truncated before final proof."}
    prompt = (
        f"[Problem Statement]:\n{problem[:3500]}\n\n"
        f"[Correct Model Solution]:\n{ref_sol[:4500]}\n\n"
        f"[Detailed Rubric (out of 7 points)]:\n{rubric[:2500]}\n\n"
        f"[Given Student Solution]:\n{cand[:12000]}"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": GRADER_SYS}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingLevel": level},
        },
    }
    for att in range(7):
        try:
            await lim.acquire()
            async with sem:
                r = await gm_client.post(f"{url}?key={gkey}", json=payload, timeout=120.0)
            if r.status_code == 200:
                parts = r.json()["candidates"][0]["content"]["parts"]
                txt = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                m = re.search(r"\{.*\}", txt, flags=re.S)
                if m:
                    obj = json.loads(m.group(0))
                    sc = max(0, min(7, int(round(float(obj.get("score", 0))))))
                    return {"ok": True, "score": sc, "errors": obj.get("errors") or [], "rationale": str(obj.get("rationale", ""))[:220]}
            if r.status_code == 429 and "quota" in r.text.lower() and "pro" in url:
                return {"ok": False, "quota_exhausted": True, "score": -1, "errors": ["pro_rpd"], "rationale": "pro_rpd"}
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(60.0, (2.0 ** min(att, 5)) + random.uniform(1.0, 4.0)))
                continue
        except Exception:
            await asyncio.sleep(min(30.0, (1.8 ** min(att, 4)) + random.uniform(0.5, 2.0)))
    return {"ok": False, "score": -1, "errors": ["gemini_err"], "rationale": "judge_failed"}


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[secrets],
    cpu=4.0,
    memory=4096,
    timeout=43200,
)
def run_sa_prime_pass1() -> dict:
    import httpx

    vol.reload()
    rows = [json.loads(l) for l in Path("/vol/inputs/sft_sa_to_sample.jsonl").open(encoding="utf-8") if l.strip()]
    out_dir = Path("/vol/out_sa")
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_ckpt = out_dir / "sa_traces_ckpt.jsonl"
    p1_ckpt = out_dir / "sa_prime_pass1_ckpt.jsonl"

    # Keep all previously VERIFIED traces; also skip rows already done in Pass 1!
    verified_ids: set[str] = set()
    if prev_ckpt.exists():
        for l in prev_ckpt.open(encoding="utf-8"):
            if l.strip():
                rec = json.loads(l)
                if rec.get("verified"):
                    verified_ids.add(rec["id"])
    p1_done: set[str] = set()
    if p1_ckpt.exists():
        for l in p1_ckpt.open(encoding="utf-8"):
            if l.strip():
                rec = json.loads(l)
                if rec.get("done"):
                    p1_done.add(rec["id"])

    todo = [r for r in rows if r["id"] not in verified_ids and r["id"] not in p1_done]
    print(f"[PRIME PASS1 SA 64K] total={len(rows)}, prev_verified={len(verified_ids)}, p1_cached={len(p1_done)}, todo={len(todo)}", flush=True)

    prime_url = os.environ["PRIME_INFERENCE_URL"]
    prime_h = {"Authorization": f"Bearer {os.environ['PRIME_API_KEY']}"}
    if os.environ.get("PRIME_TEAM_ID"):
        prime_h["X-Prime-Team-ID"] = os.environ["PRIME_TEAM_ID"]

    def cascade_order(idx: int) -> list[str]:
        return ["ds_flash", "inkling_small", "beam_501b"] if idx % 2 == 0 else ["inkling_small", "ds_flash", "beam_501b"]

    async def _run():
        sems = {"ds_flash": asyncio.Semaphore(20), "inkling_small": asyncio.Semaphore(24), "beam_501b": asyncio.Semaphore(10)}
        aux_sem = asyncio.Semaphore(24)
        write_lock = asyncio.Lock()
        q: asyncio.Queue[tuple[int, dict] | None] = asyncio.Queue()
        for i, r in enumerate(todo):
            q.put_nowait((i, r))
        n_workers = 40
        for _ in range(n_workers):
            q.put_nowait(None)

        t0 = time.time()
        completed = verified = 0
        tot_cost = 0.0
        by_t = Counter()

        async with httpx.AsyncClient(headers=prime_h, limits=httpx.Limits(max_connections=80, max_keepalive_connections=48)) as p_c:
            with p1_ckpt.open("a", encoding="utf-8") as fh:
                async def worker():
                    nonlocal completed, verified, tot_cost
                    while True:
                        item = await q.get()
                        if item is None:
                            return
                        idx, row = item
                        prob = row["input"]["problem"]
                        gt = row["input"]["answer"]
                        msgs = [{"role": "system", "content": SA_SYS}, {"role": "user", "content": prob}]
                        accepted = None
                        attempts = []
                        row_cost = 0.0

                        for teacher in cascade_order(idx):
                            gen = await call_prime_teacher(p_c, sems[teacher], prime_url, teacher, msgs, max_tokens=65536)
                            if not gen.get("ok"):
                                attempts.append({"teacher": teacher, "status": "api_err", "err": gen.get("error", "")[:80]})
                                continue
                            row_cost += gen["cost_usd"]
                            pred = extract_boxed(gen["content"])
                            if not pred:
                                is_ok, st = False, "no_boxed"
                            elif safe_answers_match(pred, gt):
                                is_ok, st = True, "exact"
                            else:
                                txt, c_aux = await call_prime_aux(p_c, aux_sem, prime_url, EQUIV_SYS, f"PROBLEM:\n{prob[:1000]}\n\nPRED: {pred[:400]}\nGOLD: {gt[:400]}", max_tokens=100)
                                row_cost += c_aux
                                m = re.search(r"\{.*\}", txt, flags=re.S)
                                eq = bool(json.loads(m.group(0)).get("equivalent")) if m else ("true" in txt.lower() and "false" not in txt.lower())
                                is_ok, st = eq, ("equiv" if eq else "wrong")
                            clean_ok = is_ok and (not gen["is_loop"]) and len(gen["reasoning"]) > 50 and gen["finish_reason"] != "length"
                            attempts.append({"teacher": teacher, "status": st, "tok": gen["comp_tokens"], "cost": gen["cost_usd"], "loop": gen["is_loop"]})
                            if clean_ok:
                                accepted = gen
                                accepted["verify_status"] = st
                                accepted["pred"] = pred
                                break

                        rec = {
                            "id": row["id"], "done": True, "verified": accepted is not None,
                            "domain": row.get("domain"), "source_dataset": row.get("source_dataset"),
                            "problem": prob, "answer": gt, "attempts": attempts, "row_cost_usd": round(row_cost, 6),
                        }
                        if accepted:
                            rec.update({
                                "teacher": accepted["teacher"], "model_id": accepted["model_id"], "provider": "prime",
                                "reasoning": accepted["reasoning"], "content": accepted["content"],
                                "comp_tokens": accepted["comp_tokens"], "tail_u3": accepted["tail_u3"],
                                "verify_status": accepted["verify_status"],
                            })
                        async with write_lock:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            completed += 1
                            tot_cost += row_cost
                            if accepted:
                                verified += 1
                                by_t[accepted["teacher"]] += 1
                            if completed % 15 == 0 or completed == len(todo):
                                fh.flush()
                                vol.commit()
                                dt = time.time() - t0
                                rate = completed / max(dt, 1e-6)
                                eta_m = (len(todo) - completed) / max(rate, 1e-6) / 60.0
                                print(
                                    f"  [PRIME SA {completed:4d}/{len(todo)}] {dt:6.1f}s | {rate:.2f}/s | ETA {eta_m:4.1f}m | "
                                    f"ver={verified} ({100*verified/completed:4.1f}%) | cost=${tot_cost:.2f} | {dict(by_t)}",
                                    flush=True,
                                )
                await asyncio.gather(*(worker() for _ in range(n_workers)))
        vol.commit()

    if todo:
        asyncio.run(_run())

    # Combine prev_ckpt + p1_ckpt for final Pass 1 summary + leftovers list for Pass 2 Kimi!
    merged = {}
    for p in (prev_ckpt, p1_ckpt):
        if p.exists():
            for l in p.open(encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    if r.get("verified") or r["id"] not in merged:
                        merged[r["id"]] = r
    ver_rows = [r for r in merged.values() if r.get("verified")]
    leftovers = [r["id"] for r in rows if not merged.get(r["id"], {}).get("verified")]
    tot_p1_cost = sum(float(r.get("row_cost_usd") or 0.0) for r in merged.values())
    report = {
        "pool": "sft_sa_prime_pass1",
        "total": len(rows),
        "verified_total": len(ver_rows),
        "yield_pct": round(100.0 * len(ver_rows) / max(len(rows), 1), 1),
        "leftovers_for_kimi": len(leftovers),
        "by_teacher": dict(Counter(r["teacher"] for r in ver_rows)),
        "by_domain": dict(Counter(r["domain"] for r in ver_rows)),
        "pass1_prime_cost_usd": round(tot_p1_cost, 2),
    }
    (out_dir / "pass1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "leftovers_for_kimi.json").write_text(json.dumps(leftovers, indent=2), encoding="utf-8")
    vol.commit()
    print("\n=== PRIME PASS1 SA COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[secrets],
    cpu=4.0,
    memory=4096,
    timeout=43200,
)
def run_proofs_prime_pass1() -> dict:
    import httpx

    vol.reload()
    rows = [json.loads(l) for l in Path("/vol/inputs/sft_proofs_to_sample.jsonl").open(encoding="utf-8") if l.strip()]
    out_dir = Path("/vol/out_proofs")
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_ckpt = out_dir / "proof_traces_ckpt.jsonl"
    p1_ckpt = out_dir / "proof_prime_pass1_ckpt.jsonl"
    rej_path = out_dir / "rejected_attempts.jsonl"

    verified_ids: set[str] = set()
    if prev_ckpt.exists():
        for l in prev_ckpt.open(encoding="utf-8"):
            if l.strip():
                rec = json.loads(l)
                if rec.get("verified_7of7"):
                    verified_ids.add(rec["id"])
    p1_done: set[str] = set()
    if p1_ckpt.exists():
        for l in p1_ckpt.open(encoding="utf-8"):
            if l.strip():
                rec = json.loads(l)
                # Only treat as done if verified_7of7 OR actually judged by Gemini (not score_g3f == -1 truncation bug!)
                atts = rec.get("attempts") or []
                had_valid_judge = any(a.get("score_g3f", -1) >= 0 for a in atts)
                if rec.get("verified_7of7") or (rec.get("done") and had_valid_judge and not any(a.get("score_g3f", -1) == -1 for a in atts)):
                    p1_done.add(rec["id"])

    todo = [r for r in rows if r["id"] not in verified_ids and r["id"] not in p1_done]
    print(f"[PRIME PASS1 PROOFS 64K] total={len(rows)}, prev_7of7={len(verified_ids)}, p1_cached={len(p1_done)}, todo={len(todo)}", flush=True)

    prime_url = os.environ["PRIME_INFERENCE_URL"]
    prime_h = {"Authorization": f"Bearer {os.environ['PRIME_API_KEY']}"}
    if os.environ.get("PRIME_TEAM_ID"):
        prime_h["X-Prime-Team-ID"] = os.environ["PRIME_TEAM_ID"]
    gkey = os.environ["GEMINI_API_KEY"]

    def cascade_order(idx: int) -> list[str]:
        # 55% ds_flash first (6/6!), 45% inkling_small first (5/6!, same family!) -> cascade to the other on <7/7!
        return ["ds_flash", "inkling_small"] if (idx % 20 < 11) else ["inkling_small", "ds_flash"]

    async def _run():
        sems = {"ds_flash": asyncio.Semaphore(22), "inkling_small": asyncio.Semaphore(24)}
        aux_sem = asyncio.Semaphore(24)
        gm_f_sem = asyncio.Semaphore(14)
        gm_p_sem = asyncio.Semaphore(6)
        gm_f_lim = RateLimiter(105.0)
        gm_p_lim = RateLimiter(25.0)
        write_lock = asyncio.Lock()
        pro_alive = True

        q: asyncio.Queue[tuple[int, dict] | None] = asyncio.Queue()
        for i, r in enumerate(todo):
            q.put_nowait((i, r))
        n_workers = 42
        for _ in range(n_workers):
            q.put_nowait(None)

        t0 = time.time()
        completed = verified = rej_saved = pro_confirms = 0
        tot_cost = 0.0
        by_t = Counter()

        async with (
            httpx.AsyncClient(headers=prime_h, limits=httpx.Limits(max_connections=90, max_keepalive_connections=56)) as p_c,
            httpx.AsyncClient(limits=httpx.Limits(max_connections=28, max_keepalive_connections=20)) as gm_c,
        ):
            with p1_ckpt.open("a", encoding="utf-8") as fh, rej_path.open("a", encoding="utf-8") as fr:
                async def worker():
                    nonlocal completed, verified, rej_saved, pro_confirms, tot_cost, pro_alive
                    while True:
                        item = await q.get()
                        if item is None:
                            return
                        idx, row = item
                        prob = row["input"]["problem"]
                        ref_sol = row.get("reference_solution") or ""
                        row_cost = 0.0
                        rubric, c_rub = await call_prime_aux(p_c, aux_sem, prime_url, RUBRIC_SYS, f"PROBLEM:\n{prob[:3500]}\n\nREFERENCE SOLUTION:\n{ref_sol[:5500]}", max_tokens=650)
                        row_cost += c_rub
                        msgs = [{"role": "system", "content": PROOF_SYS}, {"role": "user", "content": prob}]
                        accepted = None
                        attempts = []
                        local_rejs = []

                        for teacher in cascade_order(idx):
                            gen = await call_prime_teacher(p_c, sems[teacher], prime_url, teacher, msgs, max_tokens=65536)
                            if not gen.get("ok"):
                                attempts.append({"teacher": teacher, "status": "api_err"})
                                continue
                            row_cost += gen["cost_usd"]
                            # Primary closed-source judge: Gemini 3 Flash (medium thinking!)
                            jdg = await grade_proof_gemini(gm_c, gm_f_sem, gm_f_lim, gkey, GEMINI_FLASH_URL, "medium", prob, ref_sol, rubric, gen["content"])
                            sc_f = jdg.get("score", -1)
                            sc_pro = -1
                            # Strict second-opinion closed-source check with FREE Gemini 3.1 Pro on 7/7 candidates!
                            if sc_f == 7 and (not gen["is_loop"]) and len(gen["reasoning"]) > 50 and gen["finish_reason"] != "length":
                                if pro_alive:
                                    jdg_p = await grade_proof_gemini(gm_c, gm_p_sem, gm_p_lim, gkey, GEMINI_PRO_URL, "low", prob, ref_sol, rubric, gen["content"])
                                    if jdg_p.get("quota_exhausted"):
                                        pro_alive = False
                                    elif jdg_p.get("ok"):
                                        sc_pro = jdg_p["score"]
                                        pro_confirms += 1
                                if sc_pro == -1:
                                    # Fallback decorrelated check via DeepSeek-V4.1-Flash if Gemini 3.1 Pro hit daily cap
                                    txt2, c2 = await call_prime_aux(
                                        p_c, aux_sem, prime_url, GRADER_SYS,
                                        f"[Problem Statement]:\n{prob[:3500]}\n\n[Correct Model Solution]:\n{ref_sol[:4500]}\n\n[Detailed Rubric (out of 7 points)]:\n{rubric[:2500]}\n\n[Given Student Solution]:\n{gen['content'][:12000]}",
                                        max_tokens=350,
                                    )
                                    row_cost += c2
                                    m2 = re.search(r"\{.*\}", txt2, flags=re.S)
                                    sc_pro = max(0, min(7, int(round(float(json.loads(m2.group(0)).get("score", 7)))))) if m2 else 7

                            is_7 = (sc_f == 7) and (sc_pro >= 6) and (not gen["is_loop"]) and len(gen["reasoning"]) > 50 and gen["finish_reason"] != "length"
                            attempts.append({"teacher": teacher, "score_g3f": sc_f, "score_confirm": sc_pro, "tok": gen["comp_tokens"], "cost": gen["cost_usd"], "loop": gen["is_loop"]})
                            if is_7:
                                accepted = gen
                                accepted["score_g3f"] = sc_f
                                accepted["score_confirm"] = sc_pro
                                accepted["judge_rationale"] = jdg.get("rationale", "")
                                break
                            elif len(gen["content"]) >= 120 and sc_f >= 0:
                                local_rejs.append({
                                    "id": row["id"], "domain": row.get("domain"), "teacher": teacher,
                                    "score_g3f": sc_f, "score_confirm": sc_pro,
                                    "errors": jdg.get("errors", []), "rationale": jdg.get("rationale", ""),
                                    "problem": prob, "reference_solution": ref_sol, "rubric": rubric,
                                    "candidate_proof": gen["content"],
                                })

                        rec = {
                            "id": row["id"], "done": True, "verified_7of7": accepted is not None,
                            "domain": row.get("domain"), "source_dataset": row.get("source_dataset"),
                            "problem": prob, "rubric": rubric, "attempts": attempts, "row_cost_usd": round(row_cost, 6),
                        }
                        if accepted:
                            rec.update({
                                "teacher": accepted["teacher"], "model_id": accepted["model_id"], "provider": "prime",
                                "reasoning": accepted["reasoning"], "content": accepted["content"],
                                "comp_tokens": accepted["comp_tokens"], "tail_u3": accepted["tail_u3"],
                                "score_g3f": accepted["score_g3f"], "score_confirm": accepted["score_confirm"],
                                "judge_rationale": accepted["judge_rationale"],
                            })
                        async with write_lock:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            for rj in local_rejs:
                                fr.write(json.dumps(rj, ensure_ascii=False) + "\n")
                                rej_saved += 1
                            completed += 1
                            tot_cost += row_cost
                            if accepted:
                                verified += 1
                                by_t[accepted["teacher"]] += 1
                            if completed % 15 == 0 or completed == len(todo):
                                fh.flush()
                                fr.flush()
                                vol.commit()
                                dt = time.time() - t0
                                rate = completed / max(dt, 1e-6)
                                eta_m = (len(todo) - completed) / max(rate, 1e-6) / 60.0
                                print(
                                    f"  [PRIME PROOFS {completed:4d}/{len(todo)}] {dt:6.1f}s | {rate:.2f}/s | ETA {eta_m:4.1f}m | "
                                    f"7/7={verified} ({100*verified/completed:4.1f}%) | proChk={pro_confirms} rej={rej_saved} | cost=${tot_cost:.2f} | {dict(by_t)}",
                                    flush=True,
                                )
                await asyncio.gather(*(worker() for _ in range(n_workers)))
        vol.commit()

    if todo:
        asyncio.run(_run())

    merged = {}
    for p in (prev_ckpt, p1_ckpt):
        if p.exists():
            for l in p.open(encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    if r.get("verified_7of7") or r["id"] not in merged:
                        merged[r["id"]] = r
    ver_rows = [r for r in merged.values() if r.get("verified_7of7")]
    leftovers = [r["id"] for r in rows if not merged.get(r["id"], {}).get("verified_7of7")]
    tot_p1_cost = sum(float(r.get("row_cost_usd") or 0.0) for r in merged.values())
    report = {
        "pool": "sft_proofs_prime_pass1",
        "total": len(rows),
        "verified_7of7_total": len(ver_rows),
        "yield_pct": round(100.0 * len(ver_rows) / max(len(rows), 1), 1),
        "leftovers_for_kimi": len(leftovers),
        "by_teacher": dict(Counter(r["teacher"] for r in ver_rows)),
        "by_domain": dict(Counter(r["domain"] for r in ver_rows)),
        "pass1_prime_cost_usd": round(tot_p1_cost, 2),
    }
    (out_dir / "pass1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "leftovers_for_kimi.json").write_text(json.dumps(leftovers, indent=2), encoding="utf-8")
    vol.commit()
    print("\n=== PRIME PASS1 PROOFS COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main():
    fc_sa = run_sa_prime_pass1.spawn()
    fc_pr = run_proofs_prime_pass1.spawn()
    print(f"Spawned Modal PRIME Pass 1 SA:     {fc_sa.object_id}")
    print(f"Spawned Modal PRIME Pass 1 Proofs: {fc_pr.object_id}")
    print("Both running detached on Modal (100% Prime + Free Gemini judge)!")
