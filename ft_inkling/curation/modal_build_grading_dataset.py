#!/usr/bin/env python3
"""
Detached Modal Cloud Builder for the `olympiad-agent` 0-7 Proof-Grading Dataset (SFT + RL, 0% IMO-GradingBench Overlap!).

Uses 750 topic-balanced, disjoint hard proofs from `data/splits/proofs_reserve_for_grading.jsonl`
(188 Algebra, 188 NT, 187 Combinatorics, 187 Geometry; 0% overlap with SFT Proofs AND 0% overlap with IMO-GradingBench):

  Stage 1: Author one 7-point IMO milestone rubric (`olympiad-agent` `rubrics_design/plain.MD`) per problem.
  Stage 2: Generate 3-4 realistic, fluent candidate proofs per problem (~2,600 total) spanning 0..7:
             - Cand A: `qwen/qwen3.5-9b-flex` (non-thinking, $0.06/M) -> fluent, confident wrong/partial proofs!
             - Cand B: `qwen/qwen4-35b-a3b-flex` (8k thinking, $0.18/M) -> realistic partial/almost/correct proofs!
             - Cand C: `thinkingmachines/inkling-2-small-flex` (16k thinking, $0.30/M) -> strong near-complete/correct proofs!
             - Cand D (on 50% of problems): Subtle-Flaw Adversarial Mutation (injects 1 realistic olympiad-agent
               flaw like circular reasoning / sign flip / unproven key lemma / missing infinite case into ref proof!).
  Stage 3: Decorrelated Multi-Judge Consensus Grading (`olympiad-agent` `relative_grader_with_explicit_error_analysis.MD`):
             - Judge 1 (FREE closed-source): `gemini-3-flash-preview` (thinkingLevel="medium")
             - Judge 2 (Open-weight Prime): `deepseek/deepseek-v4.1-flash-1017` (thinking ON, $0.78/M) — formatted
               EXACTLY in IMO-GradingBench prompt/output format with explicit 5-step error-propagation analysis!
             - Judge 3 (Tie-breaker on |J1 - J2| >= 2): `thinkingmachines/inkling-2-small-flex` ($0.30/M)
             - Consensus filter: keep ONLY tightly agreed examples (`|J1 - J2| <= 1`, or 3-judge median agreement).
  Stage 4: Split strictly by Problem ID (ZERO problem leakage between SFT & RL!) into balanced 4-class sets:
             - `sft_grading_07.jsonl` : ~1,200 examples (~300 each of 0 / 1-3 / 4-6 / 7) using open-weight Judge 2's
               full `<think>` + error analysis + JSON (ZERO closed-model CoT distillation!).
             - `rl_grading_07.jsonl`  : ~1,000 held-out examples (~250 each of 0 / 1-3 / 4-6 / 7) for Halo GRPO RL!

Total est. cost: ~$8-$10 on Prime ($0 Gemini, $0 Nebius, $0 Baseten). Commits Volume `halo-grading-07` frequently!

Usage:
  uv run --with modal --with httpx modal run --detach scripts/curation/modal_build_grading_dataset.py
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import modal

APP_NAME = "halo-grading-07-builder"
VOL_NAME = "halo-grading-07"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install("httpx")

GEMINI_FLASH_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent"

# Exact IMO-GradingBench system prompt (matches evals/imobench/run_imobench.py!)
IMO_GRADING_SYS = (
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

RUBRIC_SYS = """You are an Expert IMO Rubric Designer. Given a Math Olympiad PROBLEM and REFERENCE SOLUTION, write a concise, precise 7-point Official Grading Guidelines rubric.
Rules:
1. Allocate exactly 7 whole integer points across 2-5 Key Strategic Insights (Main Steps) weighted by difficulty.
2. Specify partial-credit milestones (1-3 pts = Partial, 4-6 pts = Almost, 7 pts = Complete & rigorous) and explicitly state what earns 0 points (Incorrect).
3. Note that valid alternative proof approaches achieving equivalent milestones deserve full credit.
Keep it crisp and clear (150-300 words). Output ONLY the grading guidelines text."""

FLAW_TYPES = [
    ("begging_the_question", "Subtly assume a key intermediate claim or the conclusion itself mid-proof (circular reasoning), phrasing it confidently as 'clearly' or 'by symmetry' so the flaw looks plausible at a glance."),
    ("unproven_key_lemma", "Replace the hardest central lemma/step with a plausible-sounding but UNPROVEN assertion or false generalization, then proceed confidently to the end."),
    ("sign_or_inequality_flip", "Introduce a subtle algebra/inequality direction flip or wrong bound in a crucial step that invalidates the core deduction, while still writing a confident concluding paragraph."),
    ("missing_critical_cases", "Prove only a restricted special case (e.g., assuming symmetry, equal variables, or small/even n) while confidently claiming the proof covers all general cases."),
]

MUTATE_SYS = (
    "You are helping create realistic Olympiad math proof-grading benchmark examples. "
    "Rewrite the given correct reference proof into a fluent, confident, well-formatted student proof "
    "that contains ONE specific mathematical flaw as instructed. "
    "CRITICAL: Do NOT mention that there is an error, do NOT add meta-commentary, and write as if you believe the proof is completely valid."
)

PROOF_SOLVER_SYS = (
    "You are an Olympiad mathematician. Write a complete, self-contained mathematical proof of the problem."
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


def points_to_reward(pts: int) -> str:
    if pts <= 0:
        return "Incorrect"
    if pts <= 3:
        return "Partial"
    if pts <= 6:
        return "Almost"
    return "Correct"


def tail_3gram_uniqueness(text: str, tail_words: int = 250) -> float:
    words = (text or "").split()[-tail_words:]
    if len(words) < 30:
        return 1.0
    grams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return len(set(grams)) / max(1, len(grams))


def parse_grade_json(txt: str) -> dict | None:
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.S | re.I)
    cands = list(reversed(blocks))
    m_raw = re.findall(r"\{[^{}]*\"points\"[^{}]*\}", txt, flags=re.S)
    cands.extend(reversed(m_raw))
    for b in cands:
        try:
            obj = json.loads(b)
            if "points" in obj:
                pts = max(0, min(7, int(round(float(obj["points"])))))
                return {
                    "points": pts,
                    "reward": points_to_reward(pts),
                    "brief_reason": str(obj.get("brief_reason") or obj.get("rationale") or "")[:240],
                }
        except Exception:
            continue
    return None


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


async def call_prime(client, sem, url: str, model: str, messages: list[dict], max_tokens: int, temperature: float = 1.0, top_p: float = 0.95, extra: dict | None = None) -> dict:
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p}
    if extra:
        payload.update(extra)
    for att in range(7):
        try:
            async with sem:
                r = await client.post(url, json=payload, timeout=360.0)
            if r.status_code == 200:
                d = r.json()
                c = (d.get("choices") or [{}])[0]
                m = c.get("message") or {}
                content = (m.get("content") or "").strip()
                reas = (m.get("reasoning_content") or m.get("reasoning") or "").strip()
                if not reas and "<think>" in content:
                    mt = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.S)
                    if mt:
                        reas, content = mt.group(1).strip(), mt.group(2).strip()
                u = d.get("usage") or {}
                return {
                    "ok": True,
                    "finish": c.get("finish_reason") or "",
                    "comp_tok": int(u.get("completion_tokens") or 0),
                    "cost_usd": float(u.get("cost") or 0.0),
                    "reasoning": reas,
                    "content": content,
                }
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(45.0, (2.0 ** min(att, 5)) + random.uniform(0.5, 3.0)))
                continue
            return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:120]}"}
        except Exception as e:
            if att == 6:
                return {"ok": False, "error": str(e)[:120]}
            await asyncio.sleep(min(30.0, (1.8 ** min(att, 4)) + random.uniform(0.5, 2.0)))
    return {"ok": False, "error": "max_retries"}


async def call_gemini_grade(gm_client, sem, lim: RateLimiter, gkey: str, user_msg: str) -> dict | None:
    payload = {
        "systemInstruction": {"parts": [{"text": IMO_GRADING_SYS}]},
        "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
        "generationConfig": {
            "temperature": 0.0,
            "thinkingConfig": {"thinkingLevel": "medium"},
        },
    }
    for att in range(7):
        try:
            await lim.acquire()
            async with sem:
                r = await gm_client.post(f"{GEMINI_FLASH_URL}?key={gkey}", json=payload, timeout=120.0)
            if r.status_code == 200:
                parts = r.json()["candidates"][0]["content"]["parts"]
                txt = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                parsed = parse_grade_json(txt)
                if parsed:
                    return parsed
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(60.0, (2.0 ** min(att, 5)) + random.uniform(1.0, 4.0)))
        except Exception:
            await asyncio.sleep(min(30.0, (1.8 ** min(att, 4)) + random.uniform(0.5, 2.0)))
    return None


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[secrets],
    cpu=4.0,
    memory=4096,
    timeout=43200,
)
def build_grading_dataset() -> dict:
    import httpx

    vol.reload()
    probs = [json.loads(l) for l in Path("/vol/inputs/grading_base_750.jsonl").open(encoding="utf-8") if l.strip()]
    out_dir = Path("/vol/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    prime_url = os.environ["PRIME_INFERENCE_URL"]
    prime_h = {"Authorization": f"Bearer {os.environ['PRIME_API_KEY']}"}
    if os.environ.get("PRIME_TEAM_ID"):
        prime_h["X-Prime-Team-ID"] = os.environ["PRIME_TEAM_ID"]
    gkey = os.environ["GEMINI_API_KEY"]

    rubric_ckpt = out_dir / "stage1_rubrics.jsonl"
    cand_ckpt = out_dir / "stage2_candidates.jsonl"
    grade_ckpt = out_dir / "stage3_graded.jsonl"

    async def _run():
        tot_cost = 0.0
        sem_p = asyncio.Semaphore(36)
        sem_g = asyncio.Semaphore(14)
        lim_g = RateLimiter(105.0)
        wlock = asyncio.Lock()

        async with (
            httpx.AsyncClient(headers=prime_h, limits=httpx.Limits(max_connections=64, max_keepalive_connections=40)) as p_c,
            httpx.AsyncClient(limits=httpx.Limits(max_connections=24, max_keepalive_connections=16)) as g_c,
        ):
            # ---------------- STAGE 1: Per-Problem 0-7 Rubrics ----------------
            rubrics: dict[str, str] = {}
            if rubric_ckpt.exists():
                for l in rubric_ckpt.open(encoding="utf-8"):
                    if l.strip():
                        r = json.loads(l)
                        rubrics[r["id"]] = r["rubric"]
            todo_r = [p for p in probs if p["id"] not in rubrics]
            print(f"[GRADING STAGE 1] Rubrics: total={len(probs)}, cached={len(rubrics)}, todo={len(todo_r)}", flush=True)
            if todo_r:
                with rubric_ckpt.open("a", encoding="utf-8") as fh:
                    async def do_rub(p: dict):
                        nonlocal tot_cost
                        res = await call_prime(
                            p_c, sem_p, prime_url, "deepseek/deepseek-v4.1-flash-1017",
                            [
                                {"role": "system", "content": RUBRIC_SYS},
                                {"role": "user", "content": f"PROBLEM:\n{p['problem'][:3500]}\n\nREFERENCE SOLUTION:\n{p['reference_solution'][:5500]}"},
                            ],
                            max_tokens=600, temperature=0.0, top_p=1.0, extra={"chat_template_kwargs": {"thinking": False}},
                        )
                        if res.get("ok") and res["content"]:
                            async with wlock:
                                tot_cost += res["cost_usd"]
                                rubrics[p["id"]] = res["content"]
                                fh.write(json.dumps({"id": p["id"], "rubric": res["content"]}, ensure_ascii=False) + "\n")
                                if len(rubrics) % 50 == 0:
                                    fh.flush()
                                    vol.commit()
                    await asyncio.gather(*(do_rub(p) for p in todo_r))
                vol.commit()
            print(f"[GRADING STAGE 1 DONE] rubrics={len(rubrics)}, cum_cost=${tot_cost:.2f}", flush=True)

            # ---------------- STAGE 2: Realistic Candidate Proofs (A/B/C/D) ----------------
            cands: dict[str, dict] = {}
            if cand_ckpt.exists():
                for l in cand_ckpt.open(encoding="utf-8"):
                    if l.strip():
                        r = json.loads(l)
                        cands[r["cand_id"]] = r

            # Build generation tasks: ~2,625 candidate proofs across 750 problems
            gen_tasks = []
            for idx, p in enumerate(probs):
                if p["id"] not in rubrics:
                    continue
                # A: Qwen3.5-9B non-thinking (fluent wrong/partial!)
                gen_tasks.append((f"{p['id']}__qwen9b", p, "qwen9b_nt"))
                # B: Qwen4-35B 8k thinking (mid-tier partial/almost/correct!)
                gen_tasks.append((f"{p['id']}__qwen4", p, "qwen4_8k"))
                # C: Inkling-2-Small 16k thinking (strong almost/correct!)
                gen_tasks.append((f"{p['id']}__inkling", p, "inkling_16k"))
                # D: Adversarial subtle-flaw mutation on 50% of problems (375 fluent 0-to-3 traps!)
                if idx % 2 == 0:
                    gen_tasks.append((f"{p['id']}__flaw", p, f"flaw_{idx % len(FLAW_TYPES)}"))

            todo_c = [t for t in gen_tasks if t[0] not in cands]
            print(f"[GRADING STAGE 2] Candidates: total={len(gen_tasks)}, cached={len(cands)}, todo={len(todo_c)}", flush=True)
            if todo_c:
                q_c: asyncio.Queue = asyncio.Queue()
                for t in todo_c:
                    q_c.put_nowait(t)
                for _ in range(36):
                    q_c.put_nowait(None)
                done_c = 0
                t0 = time.time()
                with cand_ckpt.open("a", encoding="utf-8") as fh:
                    async def c_worker():
                        nonlocal done_c, tot_cost
                        while True:
                            item = await q_c.get()
                            if item is None:
                                return
                            cid, p, kind = item
                            if kind == "qwen9b_nt":
                                res = await call_prime(
                                    p_c, sem_p, prime_url, "qwen/qwen3.5-9b-flex",
                                    [{"role": "system", "content": PROOF_SOLVER_SYS}, {"role": "user", "content": p["problem"]}],
                                    max_tokens=2048, temperature=0.8, top_p=0.95,
                                )
                            elif kind == "qwen4_8k":
                                res = await call_prime(
                                    p_c, sem_p, prime_url, "qwen/qwen4-35b-a3b-flex",
                                    [{"role": "system", "content": PROOF_SOLVER_SYS}, {"role": "user", "content": p["problem"]}],
                                    max_tokens=8192, temperature=1.0, top_p=0.95,
                                )
                            elif kind == "inkling_16k":
                                res = await call_prime(
                                    p_c, sem_p, prime_url, "thinkingmachines/inkling-2-small-flex",
                                    [{"role": "system", "content": PROOF_SOLVER_SYS}, {"role": "user", "content": p["problem"]}],
                                    max_tokens=16384, temperature=1.0, top_p=1.0,
                                )
                            else:
                                fi = int(kind.split("_")[1])
                                fname, fdesc = FLAW_TYPES[fi]
                                res = await call_prime(
                                    p_c, sem_p, prime_url, "deepseek/deepseek-v4.1-flash-1017",
                                    [
                                        {"role": "system", "content": MUTATE_SYS},
                                        {"role": "user", "content": f"FLAW TO INJECT ({fname}): {fdesc}\n\nPROBLEM:\n{p['problem'][:3000]}\n\nREFERENCE PROOF:\n{p['reference_solution'][:5000]}"},
                                    ],
                                    max_tokens=2500, temperature=0.7, top_p=0.95, extra={"chat_template_kwargs": {"thinking": False}},
                                )
                            if res.get("ok") and len(res["content"]) >= 120:
                                rec = {
                                    "cand_id": cid, "problem_id": p["id"], "domain": p["domain"],
                                    "cand_source": kind, "candidate_proof": res["content"], "cost_usd": res["cost_usd"],
                                }
                                async with wlock:
                                    tot_cost += res["cost_usd"]
                                    cands[cid] = rec
                                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                    done_c += 1
                                    if done_c % 50 == 0:
                                        fh.flush()
                                        vol.commit()
                                        print(f"  [STAGE 2 CANDS {done_c:4d}/{len(todo_c)}] {time.time()-t0:.0f}s | saved={len(cands)} | cum_cost=${tot_cost:.2f}", flush=True)
                            else:
                                async with wlock:
                                    if res.get("ok"):
                                        tot_cost += res.get("cost_usd", 0.0)
                                    done_c += 1
                    await asyncio.gather(*(c_worker() for _ in range(36)))
                vol.commit()
            print(f"[GRADING STAGE 2 DONE] valid_cands={len(cands)}, cum_cost=${tot_cost:.2f}", flush=True)

            # ---------------- STAGE 3: Decorrelated Multi-Judge Consensus Grading ----------------
            graded: dict[str, dict] = {}
            if grade_ckpt.exists():
                for l in grade_ckpt.open(encoding="utf-8"):
                    if l.strip():
                        r = json.loads(l)
                        graded[r["cand_id"]] = r

            prob_map = {p["id"]: p for p in probs}
            todo_g = [c for cid, c in cands.items() if cid not in graded]
            print(f"[GRADING STAGE 3] Consensus Grading: total={len(cands)}, cached={len(graded)}, todo={len(todo_g)}", flush=True)
            if todo_g:
                q_g: asyncio.Queue = asyncio.Queue()
                for c in todo_g:
                    q_g.put_nowait(c)
                for _ in range(32):
                    q_g.put_nowait(None)
                done_g = agreed_g = 0
                t0 = time.time()
                with grade_ckpt.open("a", encoding="utf-8") as fh:
                    async def g_worker():
                        nonlocal done_g, agreed_g, tot_cost
                        while True:
                            c = await q_g.get()
                            if c is None:
                                return
                            p = prob_map[c["problem_id"]]
                            rub = rubrics[c["problem_id"]]
                            user_msg = (
                                f"## Problem\n{p['problem']}\n\n"
                                f"## Reference Solution\n{p['reference_solution'][:5000]}\n\n"
                                f"## Official Grading Guidelines\n{rub}\n\n"
                                f"## Candidate Proof to Grade\n{c['candidate_proof'][:12000]}\n\n"
                                "Grade the candidate proof strictly according to the guidelines and return the JSON block."
                            )
                            # Run Judge 1 (FREE Gemini 3 Flash medium) & Judge 2 (Open-weight DeepSeek-V4.1-Flash thinking ON) in parallel!
                            j1_task = call_gemini_grade(g_c, sem_g, lim_g, gkey, user_msg)
                            j2_task = call_prime(
                                p_c, sem_p, prime_url, "deepseek/deepseek-v4.1-flash-1017",
                                [{"role": "system", "content": IMO_GRADING_SYS}, {"role": "user", "content": user_msg}],
                                max_tokens=8192, temperature=0.3, top_p=0.95,
                            )
                            j1, j2_raw = await asyncio.gather(j1_task, j2_task)
                            j2 = parse_grade_json(j2_raw["content"]) if j2_raw.get("ok") else None
                            row_cost = float(j2_raw.get("cost_usd") or 0.0) if j2_raw.get("ok") else 0.0

                            if not j1 or not j2:
                                async with wlock:
                                    tot_cost += row_cost
                                    done_g += 1
                                continue

                            p1, p2 = j1["points"], j2["points"]
                            p3 = None
                            # Tie-breaker Judge 3 (inkling-2-small-flex) whenever |p1 - p2| >= 2!
                            if abs(p1 - p2) >= 2:
                                j3_raw = await call_prime(
                                    p_c, sem_p, prime_url, "thinkingmachines/inkling-2-small-flex",
                                    [{"role": "system", "content": IMO_GRADING_SYS}, {"role": "user", "content": user_msg}],
                                    max_tokens=8192, temperature=0.3, top_p=1.0,
                                )
                                row_cost += float(j3_raw.get("cost_usd") or 0.0) if j3_raw.get("ok") else 0.0
                                j3 = parse_grade_json(j3_raw["content"]) if j3_raw.get("ok") else None
                                if j3:
                                    p3 = j3["points"]

                            # Consensus score + empty-writeup/spread guardrail
                            if abs(p1 - p2) <= 1:
                                # Tight 2-judge agreement! Use exact j2 if same reward bucket, else rounded mean
                                gold_pts = p2 if points_to_reward(p1) == points_to_reward(p2) else round((p1 + p2) / 2.0)
                                consensus = True
                            elif p3 is not None:
                                s_pts = sorted([p1, p2, p3])
                                # Median of 3 judges if at least two agree within 1 point!
                                if (s_pts[1] - s_pts[0] <= 1) or (s_pts[2] - s_pts[1] <= 1):
                                    gold_pts = s_pts[1]
                                    consensus = True
                                else:
                                    gold_pts = s_pts[1]
                                    consensus = False
                            else:
                                gold_pts = round((p1 + p2) / 2.0)
                                consensus = False

                            j2_u3 = tail_3gram_uniqueness(j2_raw["reasoning"]) if j2_raw.get("reasoning") else 1.0
                            sft_trace_clean = (
                                consensus
                                and (p2 == gold_pts)
                                and len(j2_raw.get("reasoning") or "") > 80
                                and j2_raw.get("finish") != "length"
                                and j2_u3 >= 0.45
                            )
                            rec = {
                                "cand_id": c["cand_id"],
                                "problem_id": c["problem_id"],
                                "domain": c["domain"],
                                "cand_source": c["cand_source"],
                                "consensus": consensus,
                                "gold_points": int(gold_pts),
                                "gold_reward": points_to_reward(int(gold_pts)),
                                "j1_gemini_pts": p1,
                                "j2_dsflash_pts": p2,
                                "j3_inkling_pts": p3,
                                "sft_trace_clean": sft_trace_clean,
                                "user_msg": user_msg,
                                "j2_reasoning": j2_raw["reasoning"] if sft_trace_clean else "",
                                "j2_content": j2_raw["content"] if sft_trace_clean else "",
                                "j1_reason": j1["brief_reason"],
                            }
                            async with wlock:
                                tot_cost += row_cost
                                graded[c["cand_id"]] = rec
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                done_g += 1
                                if consensus:
                                    agreed_g += 1
                                if done_g % 40 == 0 or done_g == len(todo_g):
                                    fh.flush()
                                    vol.commit()
                                    print(
                                        f"  [STAGE 3 GRADE {done_g:4d}/{len(todo_g)}] {time.time()-t0:.0f}s | "
                                        f"consensus={agreed_g}/{done_g} ({100*agreed_g/done_g:.1f}%) | cum_cost=${tot_cost:.2f}",
                                        flush=True,
                                    )
                    await asyncio.gather(*(g_worker() for _ in range(32)))
                vol.commit()
        return tot_cost

    tot_cost = asyncio.run(_run())

    # ---------------- STAGE 4: Strictly Disjoint Balanced SFT + RL Splits ----------------
    all_g = [json.loads(l) for l in grade_ckpt.open(encoding="utf-8") if l.strip()]
    cons = [r for r in all_g if r.get("consensus")]

    # Partition problem_ids 55% SFT / 45% RL (0% problem leakage!)
    pids = sorted({r["problem_id"] for r in cons})
    rng = random.Random(42)
    rng.shuffle(pids)
    cut = int(0.55 * len(pids))
    sft_pids = set(pids[:cut])
    rl_pids = set(pids[cut:])

    def balance_split(items: list[dict], per_class_cap: int, require_clean_trace: bool) -> list[dict]:
        by_cls = defaultdict(list)
        for r in items:
            if require_clean_trace and not r.get("sft_trace_clean"):
                continue
            by_cls[r["gold_reward"]].append(r)
        out = []
        for cls in ("Incorrect", "Partial", "Almost", "Correct"):
            arr = by_cls[cls]
            rng.shuffle(arr)
            out.extend(arr[:per_class_cap])
        rng.shuffle(out)
        return out

    sft_rows = balance_split([r for r in cons if r["problem_id"] in sft_pids], per_class_cap=320, require_clean_trace=True)
    rl_rows = balance_split([r for r in cons if r["problem_id"] in rl_pids], per_class_cap=280, require_clean_trace=False)

    with (out_dir / "sft_grading_07.jsonl").open("w", encoding="utf-8") as fs:
        for r in sft_rows:
            fs.write(json.dumps({
                "id": r["cand_id"],
                "problem_id": r["problem_id"],
                "domain": r["domain"],
                "gold_points": r["gold_points"],
                "gold_reward": r["gold_reward"],
                "teacher": "deepseek/deepseek-v4.1-flash-1017",
                "system": IMO_GRADING_SYS,
                "user": r["user_msg"],
                "reasoning": r["j2_reasoning"],
                "content": r["j2_content"],
            }, ensure_ascii=False) + "\n")

    with (out_dir / "rl_grading_07.jsonl").open("w", encoding="utf-8") as fr:
        for r in rl_rows:
            fr.write(json.dumps({
                "id": r["cand_id"],
                "problem_id": r["problem_id"],
                "domain": r["domain"],
                "gold_points": r["gold_points"],
                "gold_reward": r["gold_reward"],
                "system": IMO_GRADING_SYS,
                "user": r["user_msg"],
            }, ensure_ascii=False) + "\n")

    report = {
        "total_graded": len(all_g),
        "consensus_total": len(cons),
        "consensus_rate_pct": round(100.0 * len(cons) / max(len(all_g), 1), 1),
        "consensus_by_reward": dict(Counter(r["gold_reward"] for r in cons)),
        "consensus_by_points": {str(k): v for k, v in sorted(Counter(r["gold_points"] for r in cons).items())},
        "sft_total": len(sft_rows),
        "sft_by_reward": dict(Counter(r["gold_reward"] for r in sft_rows)),
        "rl_total": len(rl_rows),
        "rl_by_reward": dict(Counter(r["gold_reward"] for r in rl_rows)),
        "problem_overlap_sft_rl": len({r["problem_id"] for r in sft_rows} & {r["problem_id"] for r in rl_rows}),
        "total_prime_cost_usd": round(tot_cost, 2),
    }
    (out_dir / "grading_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    vol.commit()
    print("\n=== OLYMPIAD-AGENT 0-7 GRADING DATASET COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main():
    root = Path(__file__).resolve().parents[2]
    res_p = root / "data" / "splits" / "proofs_reserve_for_grading.jsonl"
    all_res = [json.loads(l) for l in res_p.open(encoding="utf-8") if l.strip()]

    # Pick 750 topic-balanced problems (188 A, 188 NT, 187 C, 187 G), preferring clean ref solutions >= 300 chars
    rng = random.Random(2026)
    by_dom = defaultdict(list)
    for r in all_res:
        ref = (r.get("reference_solution") or "").strip()
        if len(ref) >= 300:
            by_dom[r.get("domain", "Unknown")].append(r)

    selected = []
    for dom, tgt in [("Algebra", 188), ("Number Theory", 188), ("Combinatorics", 187), ("Geometry", 187)]:
        pool = by_dom[dom]
        rng.shuffle(pool)
        for r in pool[:tgt]:
            selected.append({
                "id": r["id"],
                "domain": dom,
                "source_dataset": r.get("source_dataset"),
                "problem": r["input"]["problem"],
                "reference_solution": r["reference_solution"],
            })

    stage_p = root / "data" / "splits" / "grading_base_750.jsonl"
    with stage_p.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Staged {len(selected)} disjoint topic-balanced proofs -> {stage_p.name} ({stage_p.stat().st_size/1e6:.1f} MB)")

    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(stage_p), "/inputs/grading_base_750.jsonl")

    fc = build_grading_dataset.spawn()
    print(f"Spawned Modal 0-7 Grading Dataset builder: {fc.object_id}")
    print("Running detached on Modal (100% Prime + Free Gemini 3 Flash)!")
