#!/usr/bin/env python3
"""OpenRouter IMO-grade combinatorics trace distillation & two-gate quality audit for combviz/inoi.

Targets the 292 confirmed hard survivors (142 text-only + 150 multimodal):
  - Text-only (142): deepseek/deepseek-v4-pro-0813 (or deepseek/deepseek-v4-pro)
  - Multimodal (150): deepseek/deepseek-v4.1-flash-1017 -> qwen/qwen3.5-397b-a17b cascade (or direct)
  - Preserves explicit Shared Context vs. Target Problem formatting for context-bearing ('---') items
  - Never leaks answer_value or reference solution to the teacher
  - Gate 1: Upgraded 3-way verifier (evals/inoi_verifier.py + gemini-3-flash-preview) + clean stop + anti-loop (u3 >= 0.45)
  - Gate 2: IMO 0-7 proof rigor audit via gemini-3-flash-preview against combviz/inoi's reference solution (keep 7/7)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

ROOT = Path("/Users/hamed/Projects/halo-competition")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.inoi_verifier import (
    INOIVerifier,
    format_inoi_prompt,
    has_standalone_divider,
    judge_routed_with_gemini,
    load_gemini_key,
)

RAW_DIR = ROOT / "results" / "inoi_pyramid_filter" / "raw_parquet"
OUT_DIR = ROOT / "results" / "inoi_distill_v4pro"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

IMO_COMB_SYSTEM_PROMPT = (
    "You are an International Mathematical Olympiad (IMO) gold medalist specializing in combinatorics, "
    "graph theory, discrete optimization, and algorithmic reasoning. Write a complete, self-contained, "
    "7/7 IMO-grade mathematical proof for the Target Problem.\n\n"
    "Requirements for a complete proof:\n"
    "1. Structure and clarity: State any helper lemmas, definitions, invariants, or bijections explicitly "
    "before using them, and organize the proof into clear logical sections.\n"
    "2. Both directions for extremal problems: Whenever the problem asks for a minimum or maximum, prove "
    "both halves rigorously—give an explicit, verified construction achieving the claimed value, and prove "
    "an airtight bound showing no better value is possible.\n"
    "3. No pattern-guessing or skipped steps: Never extrapolate from small cases (n = 1, 2, 3) without a "
    "general proof, never omit edge or boundary cases, and justify every non-trivial claim, induction step, "
    "case split, and parity/counting argument in full.\n"
    "4. Games and algorithms: For game-theoretic or strategy problems, specify the winning strategy completely "
    "for all legal opponent moves and prove termination/winning invariants.\n"
    "5. Final answer: Conclude with a brief final statement placing ONLY the final simplified answer to the "
    "Target Problem inside \\boxed{}."
)

IMO_PROOF_GRADER_SYS = (
    "You are a Meticulous, Objective International Mathematical Olympiad (IMO) Grader.\n"
    "Grade the CANDIDATE PROOF from 0 to 7 against the PROBLEM, OFFICIAL ANSWER, and REFERENCE SOLUTION.\n"
    "Follow this 4-step analysis:\n"
    "1. Verify main proof structure and completeness (all cases, directions, bounds, and explicit constructions).\n"
    "2. Substep Error Analysis: flag any proof-by-example, pattern-guessing without proof, unproven construction, "
    "missing bound/direction, invented facts, circular reasoning, arithmetic mistakes, or unjustified leaps.\n"
    "3. Cross-Solution Consistency: valid alternative proofs deserve full 7/7 credit if completely rigorous.\n"
    "4. Error Propagation: check whether any flaw invalidates downstream claims or the final conclusion.\n\n"
    "Be STRICT about 7/7: award 7 ONLY if the proof is mathematically complete, airtight, and self-contained "
    "(at most a trivial cosmetic typo; ZERO logical gaps, ZERO missing bound/construction half, ZERO truncation).\n"
    'Return ONLY valid JSON: {"score": <int 0..7>, "errors": ["<concise error or empty list>"], "rationale": "<max 35 words>"}'
)


def _load_env_key(name: str) -> str:
    v = os.environ.get(name, "").strip()
    if v:
        return v
    env_p = ROOT / ".env"
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _trigram_uniqueness(text: str) -> float:
    """Anti-loop metric (matches modal_sft_text_prime_pass1.py: require u3 >= 0.45)."""
    words = re.findall(r"\S+", text or "")
    if len(words) < 30:
        return 1.0
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return len(set(trigrams)) / max(len(trigrams), 1)


def _format_imo_user_prompt(problem: str) -> tuple[str, bool]:
    """Use explicit Shared Context / Target Problem layout for '---' items, with IMO proof instruction."""
    base, had_ctx = format_inoi_prompt(problem)
    old_tail_ctx = "Provide ONLY the final simplified answer to the Target Problem inside \\boxed{}."
    old_tail_plain = "Provide your final simplified answer inside \\boxed{}."
    new_tail_ctx = (
        "Solve the Target Problem completely with an IMO-grade rigorous proof, and place ONLY the final "
        "simplified answer to the Target Problem inside \\boxed{}."
    )
    new_tail_plain = (
        "Solve the problem completely with an IMO-grade rigorous proof, and place ONLY the final "
        "simplified answer inside \\boxed{}."
    )
    if had_ctx and base.endswith(old_tail_ctx):
        return base[: -len(old_tail_ctx)] + new_tail_ctx, True
    if base.endswith(old_tail_plain):
        return base[: -len(old_tail_plain)] + new_tail_plain, False
    return base + "\n\n" + new_tail_plain, had_ctx


def _encode_resized_png_b64(raw_bytes: bytes, max_side: int) -> str:
    from PIL import Image

    img = Image.open(io.BytesIO(raw_bytes))
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_confirmed_hard_292() -> list[dict[str, Any]]:
    """Assemble the exact 292 confirmed hard survivors (142 text + 150 multimodal)."""
    import pyarrow.parquet as pq

    text_kept = {x["id"]: x for x in (json.loads(l) for l in open(ROOT / "results/inoi_pyramid_filter/kept_hard_survivors.jsonl"))}
    mm_kept = {x["id"]: x for x in (json.loads(l) for l in open(ROOT / "results/inoi_pyramid_filter_mm/kept_hard_survivors_mm.jsonl"))}
    ctx_redo = {x["id"]: x for x in (json.loads(l) for l in open(ROOT / "results/inoi_context_redo_32k/redo_problem_summary.jsonl"))}
    nc_reverify = json.loads((ROOT / "results/inoi_context_redo_32k/non_context_reverify.json").read_text())

    excluded_nc = set(nc_reverify["flipped_now_4of4_drop"]) | {x["id"] for x in nc_reverify["flipped_need_rerun"]}

    selected: list[dict[str, Any]] = []
    for mod, src in (("text", text_kept), ("mm", mm_kept)):
        for pid, x in src.items():
            if has_standalone_divider(x["problem"]):
                cr = ctx_redo.get(pid)
                if not cr or cr["dropped_4of4"]:
                    continue
                bucket = f"ctx_32k_{cr['pass_count']}of4"
            else:
                if pid in excluded_nc:
                    continue
                bucket = f"nonctx_s2_{x.get('stage2_pass_streak', 0)}of4"
            user_prompt, had_ctx = _format_imo_user_prompt(x["problem"])
            selected.append(
                {
                    **x,
                    "modality": mod,
                    "had_context_split": had_ctx,
                    "difficulty_bucket": bucket,
                    "user_prompt": user_prompt,
                    "images_b64": [],
                }
            )

    # Attach resized base64 images for multimodal items
    mm_ids = {x["id"] for x in selected if x["modality"] == "mm"}
    if mm_ids:
        raw_imgs: dict[str, list[bytes]] = {}
        for split in ("train", "test"):
            tbl = pq.read_table(RAW_DIR / f"{split}.parquet", columns=["id", "images"])
            for row in tbl.to_pylist():
                pid = str(row["id"])
                if pid in mm_ids:
                    raw_imgs[pid] = [im["bytes"] for im in (row.get("images") or []) if isinstance(im, dict) and im.get("bytes")]
        for x in selected:
            if x["modality"] == "mm":
                raw_list = raw_imgs.get(x["id"]) or []
                max_side = 1280 if len(raw_list) == 1 else 1024
                x["images_b64"] = [_encode_resized_png_b64(b, max_side=max_side) for b in raw_list]

    return selected


def _extract_openrouter_reasoning(msg: dict[str, Any]) -> tuple[str, str]:
    """Extract (reasoning_text, source_field) from OpenRouter response message."""
    if msg.get("reasoning"):
        return str(msg["reasoning"]), "reasoning"
    if msg.get("reasoning_content"):
        return str(msg["reasoning_content"]), "reasoning_content"
    details = msg.get("reasoning_details")
    if isinstance(details, list) and details:
        parts = []
        for d in details:
            if isinstance(d, dict) and d.get("text"):
                parts.append(str(d["text"]))
        if parts:
            return "\n".join(parts), "reasoning_details"
    content = str(msg.get("content") or "")
    m = re.search(r"<think>(.*?)</think>", content, flags=re.S)
    if m:
        return m.group(1).strip(), "inline_think_tag"
    return "", "none"


async def call_openrouter_one(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    item: dict[str, Any],
    max_tokens: int = 49152,
    temperature: float = 1.0,
    top_p: float = 0.95,
    reasoning_effort: str | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    import random

    if item["modality"] == "mm" and item["images_b64"]:
        user_content: Any = [{"type": "text", "text": item["user_prompt"]}]
        for b64 in item["images_b64"]:
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    else:
        user_content = item["user_prompt"]

    reasoning_cfg: dict[str, Any] = {"enabled": True}
    if reasoning_effort:
        reasoning_cfg["effort"] = reasoning_effort

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": IMO_COMB_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "include_reasoning": True,
        "reasoning": reasoning_cfg,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://halo-competition.local",
        "X-Title": "Halo INOI IMO Combinatorics Distillation",
    }

    t0 = time.time()
    last_err = ""
    for att in range(8):
        try:
            reas_chunks: list[str] = []
            cont_chunks: list[str] = []
            r_field = "none"
            finish_reason = "stop"
            provider_model = model
            usage: dict[str, Any] = {}
            seen_delta_keys: set[str] = set()

            async with client.stream("POST", OPENROUTER_URL, headers=headers, json=payload) as resp:
                if resp.status_code in (402, 408, 429, 500, 502, 503, 504):
                    body = await resp.aread()
                    last_err = f"HTTP {resp.status_code}: {body.decode('utf-8', 'ignore')[:250]}"
                    base_wait = 10.0 if resp.status_code == 402 else 2.5
                    await asyncio.sleep(min(60.0, base_wait * (att + 1) + random.uniform(1.0, 4.0)))
                    continue
                if resp.status_code >= 400:
                    body = await resp.aread()
                    last_err = f"HTTP {resp.status_code}: {body.decode('utf-8', 'ignore')[:400]}"
                    # OpenRouter occasionally returns 400 from one bad upstream provider; retry to route to another
                    await asyncio.sleep(min(20.0, 2.0 * (att + 1) + random.uniform(0.5, 2.0)))
                    continue

                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except Exception:
                        continue
                    if chunk.get("error"):
                        raise RuntimeError(f"StreamError: {str(chunk['error'])[:250]}")
                    if chunk.get("model"):
                        provider_model = str(chunk["model"])
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = str(ch["finish_reason"])
                    delta = ch.get("delta") or {}
                    seen_delta_keys.update(delta.keys())
                    if delta.get("reasoning"):
                        reas_chunks.append(str(delta["reasoning"]))
                        r_field = "reasoning"
                    elif delta.get("reasoning_content"):
                        reas_chunks.append(str(delta["reasoning_content"]))
                        r_field = "reasoning_content"
                    elif isinstance(delta.get("reasoning_details"), list):
                        for d in delta["reasoning_details"]:
                            if isinstance(d, dict) and d.get("text"):
                                reas_chunks.append(str(d["text"]))
                                r_field = "reasoning_details"
                    if delta.get("content"):
                        cont_chunks.append(str(delta["content"]))

            reasoning = "".join(reas_chunks).strip()
            content = "".join(cont_chunks).strip()
            if not reasoning and not content:
                last_err = "empty_stream_response"
                await asyncio.sleep(min(20.0, 2.0 * (att + 1) + random.uniform(0.5, 2.0)))
                continue
            if not reasoning and "<think>" in content:
                m = re.search(r"<think>(.*?)</think>", content, flags=re.S)
                if m:
                    reasoning = m.group(1).strip()
                    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
                    r_field = "inline_think_tag"

            ptok = int(usage.get("prompt_tokens") or 0)
            ctok = int(usage.get("completion_tokens") or 0)
            rtok = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
            cost = usage.get("cost")
            dt = round(time.time() - t0, 2)
            if not quiet:
                print(
                    f"  [done] {model} | {item['id']} | fr={finish_reason} | {dt}s | "
                    f"comp={ctok} reas={rtok} | r_field={r_field} | cost=${cost}",
                    flush=True,
                )
            return {
                "id": item["id"],
                "modality": item["modality"],
                "difficulty_bucket": item["difficulty_bucket"],
                "teacher_model": model,
                "provider_model": provider_model,
                "reasoning_effort": reasoning_effort,
                "finish_reason": finish_reason,
                "msg_keys": sorted(seen_delta_keys),
                "reasoning_field": r_field,
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "reasoning_tokens": rtok,
                "cost_usd": float(cost) if cost is not None else None,
                "wall_s": dt,
                "u3_reasoning": round(_trigram_uniqueness(reasoning), 4),
                "u3_content": round(_trigram_uniqueness(content), 4),
                "reasoning": reasoning,
                "content": content,
                "error": None,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(min(30.0, 2.5 * (att + 1) + random.uniform(0.5, 2.5)))

    return {
        "id": item["id"],
        "modality": item["modality"],
        "difficulty_bucket": item["difficulty_bucket"],
        "teacher_model": model,
        "finish_reason": "error",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": None,
        "wall_s": round(time.time() - t0, 2),
        "reasoning": "",
        "content": "",
        "error": last_err[:400],
    }


async def grade_proof_imo7_gemini(
    client: httpx.AsyncClient,
    api_key: str,
    item: dict[str, Any],
    candidate_proof: str,
    model: str = "gemini-3-flash-preview",
) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    text_prompt = (
        f"{IMO_PROOF_GRADER_SYS}\n\n"
        f"=== PROBLEM ===\n{item['user_prompt']}\n\n"
        f"=== OFFICIAL FINAL ANSWER ===\n{item['gold_answer']}\n\n"
        f"=== OFFICIAL REFERENCE SOLUTION ===\n{item.get('solution') or '(none)'}\n\n"
        f"=== CANDIDATE PROOF TO GRADE ===\n{candidate_proof[:28000]}\n"
    )
    parts: list[dict[str, Any]] = [{"text": text_prompt}]
    for b64 in item.get("images_b64") or []:
        parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 1024},
        },
    }
    last = "rate_limited_429"
    for att in range(6):
        try:
            resp = await client.post(url, json=payload)
            if resp.status_code == 429:
                last = "HTTP 429"
                await asyncio.sleep(4.0 * (att + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            cand = (data.get("candidates") or [{}])[0]
            out_parts = (cand.get("content") or {}).get("parts") or []
            txt = "".join(str(p.get("text") or "") for p in out_parts if not p.get("thought")).strip()
            parsed = json.loads(txt)
            return {
                "score": int(parsed.get("score", 0)),
                "errors": list(parsed.get("errors") or []),
                "rationale": str(parsed.get("rationale") or "")[:300],
                "ok": True,
            }
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(3.0 * (att + 1))
    return {"score": 0, "errors": ["grader_error"], "rationale": last[:200], "ok": False}


async def run_smoke() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    or_key = _load_env_key("OPENROUTER_API_KEY")
    gem_key = load_gemini_key(ROOT)
    assert or_key, "OPENROUTER_API_KEY missing in .env"
    assert gem_key, "GEMINI_API_KEY missing in .env"

    pool = load_confirmed_hard_292()
    text_pool = [x for x in pool if x["modality"] == "text"]
    mm_pool = [x for x in pool if x["modality"] == "mm"]
    print(f"[Smoke] Confirmed hard pool: {len(pool)} (text={len(text_pool)}, mm={len(mm_pool)})", flush=True)

    # Pick 1 hard non-context text (second-round if available), 1 hard context text (0/4 at 32k), and 1 hard MM image problem
    t_nonctx = next((x for x in text_pool if not x["had_context_split"] and x["problem_type"] == "second-round"), text_pool[0])
    t_ctx = next((x for x in text_pool if x["had_context_split"] and "0of4" in x["difficulty_bucket"]), text_pool[1])
    mm_item = next((x for x in mm_pool if not x["had_context_split"] and len(x["images_b64"]) == 1), mm_pool[0])

    jobs = [
        ("text_nonctx_v4pro", "deepseek/deepseek-v4-pro", t_nonctx),
        ("text_ctx_v4pro", "deepseek/deepseek-v4-pro", t_ctx),
        ("mm_v41flash", "deepseek/deepseek-v4.1-flash-1017", mm_item),
        ("mm_qwen397b", "qwen/qwen3.5-397b-a17b", mm_item),
    ]
    print("[Smoke] Selected items:", [(tag, mdl, it["id"], it["difficulty_bucket"], it["gold_answer"]) for tag, mdl, it in jobs], flush=True)

    verifier = INOIVerifier()
    async with httpx.AsyncClient(timeout=httpx.Timeout(900.0, connect=30.0)) as client:
        res_list = await asyncio.gather(*(call_openrouter_one(client, or_key, mdl, it, max_tokens=49152) for _, mdl, it in jobs))

        # Gate 1: Answer verification + anti-loop
        routed = []
        for (tag, mdl, it), r in zip(jobs, res_list):
            r["smoke_tag"] = tag
            r["gold_answer"] = it["gold_answer"]
            verdict, reason, pred = verifier.route(r["content"], it["gold_answer"])
            r["pred"] = pred
            r["det_verdict"] = verdict
            r["det_reason"] = reason
            if verdict == "DEFINITELY_RIGHT":
                r["answer_passed"] = True
                r["answer_reason"] = reason
            elif verdict == "DEFINITELY_WRONG":
                r["answer_passed"] = False
                r["answer_reason"] = reason
            else:
                r["uid"] = tag
                routed.append({"uid": tag, "id": it["id"], "problem": it["user_prompt"], "gold": it["gold_answer"], "pred": pred})

        if routed:
            jmap = await judge_routed_with_gemini(routed, OUT_DIR / ".gemini_smoke_cache.jsonl", gem_key, concurrency=4)
            for r in res_list:
                if r["det_verdict"] == "ROUTE_TO_LLM_JUDGE":
                    j = jmap[r["uid"]]
                    r["answer_passed"] = bool(j.get("equivalent", False))
                    r["answer_reason"] = "gemini_equiv" if r["answer_passed"] else "gemini_mismatch"

        # Gate 2: IMO 0-7 Proof Rigor Audit on all completed responses
        grade_coros = [
            grade_proof_imo7_gemini(client, gem_key, it, r["content"]) if r["content"] else asyncio.sleep(0, result={"score": 0, "errors": ["empty"], "rationale": "empty", "ok": False})
            for (_, _, it), r in zip(jobs, res_list)
        ]
        grades = await asyncio.gather(*grade_coros)

    smoke_out = []
    for (tag, mdl, it), r, g in zip(jobs, res_list, grades):
        r["imo_grade"] = g
        r["accepted_sft"] = bool(
            r["error"] is None
            and r["finish_reason"] == "stop"
            and r["answer_passed"]
            and r["u3_reasoning"] >= 0.45
            and r["u3_content"] >= 0.45
            and len(r["reasoning"]) >= 200
            and g.get("score", 0) == 7
        )
        smoke_out.append(r)
        print(
            f"\n[{tag}] model={r['teacher_model']} | id={it['id']} ({it['difficulty_bucket']})\n"
            f"  status={r['finish_reason']} err={r['error']} | wall={r['wall_s']}s | cost=${r['cost_usd']}\n"
            f"  tokens: prompt={r['prompt_tokens']} comp={r['completion_tokens']} reas={r['reasoning_tokens']}\n"
            f"  reasoning_field={r.get('reasoning_field')} msg_keys={r.get('msg_keys')} | reas_chars={len(r['reasoning'])} content_chars={len(r['content'])}\n"
            f"  u3: reas={r.get('u3_reasoning')} content={r.get('u3_content')}\n"
            f"  Gate1 Answer: passed={r['answer_passed']} ({r['answer_reason']}) | gold={it['gold_answer']!r} pred={r['pred']!r}\n"
            f"  Gate2 IMO 0-7: score={g['score']}/7 | errors={g['errors']} | rationale={g['rationale']}\n"
            f"  ACCEPTED_FOR_SFT={r['accepted_sft']}",
            flush=True,
        )

    with open(OUT_DIR / "smoke_test_results.jsonl", "w", encoding="utf-8") as f:
        for r in smoke_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved smoke results to {OUT_DIR / 'smoke_test_results.jsonl'}", flush=True)


async def run_pass1(
    model: str = "deepseek/deepseek-v4.1-flash-1017",
    reasoning_effort: str = "high",
    max_tokens: int = 32768,
    concurrency: int = 128,
    grade_concurrency: int = 5,
) -> None:
    t_all0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    or_key = _load_env_key("OPENROUTER_API_KEY")
    gem_key = load_gemini_key(ROOT)
    assert or_key, "OPENROUTER_API_KEY missing in .env"
    assert gem_key, "GEMINI_API_KEY missing in .env"

    pool = load_confirmed_hard_292()
    item_by_id = {x["id"]: x for x in pool}
    text_cnt = sum(1 for x in pool if x["modality"] == "text")
    mm_cnt = sum(1 for x in pool if x["modality"] == "mm")
    print(
        f"[Pass1] Loaded {len(pool)} confirmed hard problems (text={text_cnt}, mm={mm_cnt}) | "
        f"model={model}, effort={reasoning_effort}, max_tokens={max_tokens}, concurrency={concurrency}",
        flush=True,
    )

    raw_path = OUT_DIR / "pass1_v41flash_raw.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("error") is None and rec.get("id") in item_by_id:
                    cached[rec["id"]] = rec
            except Exception:
                pass

    todo = [x for x in pool if x["id"] not in cached]
    print(f"[Pass1] Resuming: {len(cached)}/{len(pool)} cached, {len(todo)} todo", flush=True)

    # ── Generation Phase (128 parallel SSE streams) ────────────────────────────
    t_gen0 = time.time()
    done_cnt = len(cached)
    fr_counts: Counter[str] = Counter(r.get("finish_reason", "stop") for r in cached.values())
    tot_tok = sum(int(r.get("completion_tokens") or 0) for r in cached.values())
    tot_cost = sum(float(r.get("cost_usd") or 0.0) for r in cached.values())

    if todo and concurrency > 0:
        sem = asyncio.Semaphore(concurrency)
        wlock = asyncio.Lock()
        limits = httpx.Limits(
            max_connections=max(256, concurrency * 2),
            max_keepalive_connections=max(128, concurrency),
        )

        err_samples_logged = 0

        async def _worker(client: httpx.AsyncClient, idx: int, it: dict[str, Any]) -> None:
            nonlocal done_cnt, tot_tok, tot_cost, err_samples_logged
            if idx < concurrency:
                await asyncio.sleep(0.15 * idx)
            async with sem:
                rec = await call_openrouter_one(
                    client,
                    or_key,
                    model,
                    it,
                    max_tokens=max_tokens,
                    temperature=1.0,
                    top_p=0.95,
                    reasoning_effort=reasoning_effort,
                    quiet=True,
                )
            async with wlock:
                cached[it["id"]] = rec
                if rec.get("error") is None:
                    with open(raw_path, "a", encoding="utf-8") as rf:
                        rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                elif err_samples_logged < 8:
                    err_samples_logged += 1
                    print(f"  [Pass1 ERR sample #{err_samples_logged}] {it['id']} ({it['modality']}): {rec['error']}", flush=True)
                done_cnt += 1
                fr_counts[rec.get("finish_reason") or "error"] += 1
                tot_tok += int(rec.get("completion_tokens") or 0)
                tot_cost += float(rec.get("cost_usd") or 0.0)
                if done_cnt % 15 == 0 or done_cnt == len(pool):
                    dt = max(time.time() - t_gen0, 0.1)
                    print(
                        f"[Pass1 Gen] {done_cnt}/{len(pool)} done in {dt:.1f}s | "
                        f"tok={tot_tok:,} ({tot_tok / dt:.0f} tok/s) | cost=${tot_cost:.3f} | fr={dict(fr_counts)}",
                        flush=True,
                    )

        timeout_cfg = httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=60.0)
        async with httpx.AsyncClient(timeout=timeout_cfg, limits=limits) as client:
            await asyncio.gather(*(_worker(client, i, it) for i, it in enumerate(todo)))

    gen_wall_s = time.time() - t_gen0
    all_recs = [
        cached.get(it["id"])
        or {
            "id": it["id"],
            "modality": it["modality"],
            "difficulty_bucket": it["difficulty_bucket"],
            "teacher_model": model,
            "finish_reason": "error",
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cost_usd": 0.0,
            "reasoning": "",
            "content": "",
            "error": "not_run_yet_credits_exhausted",
        }
        for it in pool
    ]
    print(
        f"[Pass1 Gen DONE] {len(all_recs)} problems in {gen_wall_s:.1f}s | "
        f"tok={tot_tok:,} | cost=${tot_cost:.3f} | fr={dict(fr_counts)}",
        flush=True,
    )

    # ── Gate 1: Answer Verification + Clean Stop + Anti-Loop ──────────────────
    verifier = INOIVerifier()
    routed: list[dict[str, Any]] = []
    for r in all_recs:
        it = item_by_id[r["id"]]
        r["gold_answer"] = it["gold_answer"]
        if r.get("error") is not None or r.get("finish_reason") != "stop" or not r.get("content"):
            r["pred"] = ""
            r["det_verdict"] = "DEFINITELY_WRONG"
            r["det_reason"] = "api_error" if r.get("error") else ("truncated_32k" if r.get("finish_reason") == "length" else "empty_content")
            r["answer_passed"] = False
            r["answer_reason"] = r["det_reason"]
            continue
        verdict, reason, pred = verifier.route(r["content"], it["gold_answer"])
        r["pred"] = pred
        r["det_verdict"] = verdict
        r["det_reason"] = reason
        if verdict == "DEFINITELY_RIGHT":
            r["answer_passed"] = True
            r["answer_reason"] = reason
        elif verdict == "DEFINITELY_WRONG":
            r["answer_passed"] = False
            r["answer_reason"] = reason
        else:
            uid = f"p1_{r['id']}"
            r["uid"] = uid
            routed.append({"uid": uid, "id": r["id"], "problem": it["user_prompt"], "gold": it["gold_answer"], "pred": pred})

    print(
        f"[Pass1 Gate1] Deterministic: {sum(1 for r in all_recs if r['det_verdict']=='DEFINITELY_RIGHT')} right, "
        f"{sum(1 for r in all_recs if r['det_verdict']=='DEFINITELY_WRONG')} wrong/trunc, "
        f"{len(routed)} routed to gemini-3-flash-preview...",
        flush=True,
    )
    if routed:
        jmap = await judge_routed_with_gemini(
            routed,
            cache_path=OUT_DIR / ".gemini_pass1_equiv_cache.jsonl",
            api_key=gem_key,
            model="gemini-3-flash-preview",
            concurrency=grade_concurrency,
        )
        for r in all_recs:
            if r["det_verdict"] == "ROUTE_TO_LLM_JUDGE":
                j = jmap[r["uid"]]
                r["answer_passed"] = bool(j.get("equivalent", False))
                r["answer_reason"] = "gemini_equiv" if r["answer_passed"] else "gemini_mismatch"
                r["equiv_judge_reason"] = j.get("reason", "")

    # Check anti-loop & reasoning presence for Gate 1 candidates
    gate1_passed: list[dict[str, Any]] = []
    for r in all_recs:
        has_reas = len(r.get("reasoning") or "") >= 200
        no_loop = (r.get("u3_reasoning", 0.0) >= 0.45) and (r.get("u3_content", 0.0) >= 0.45)
        r["gate1_passed"] = bool(r["answer_passed"] and r["finish_reason"] == "stop" and has_reas and no_loop)
        if r["gate1_passed"]:
            gate1_passed.append(r)

    g1_text = sum(1 for r in gate1_passed if r["modality"] == "text")
    g1_mm = sum(1 for r in gate1_passed if r["modality"] == "mm")
    print(
        f"[Pass1 Gate1 DONE] {len(gate1_passed)}/{len(all_recs)} passed Gate 1 "
        f"(text={g1_text}/{text_cnt}, mm={g1_mm}/{mm_cnt}) -> sending to Gate 2 IMO 0-7 proof grading...",
        flush=True,
    )

    # ── Gate 2: IMO 0-7 Proof Rigor Audit (ONLY on Gate 1 passing traces!) ────
    grade_cache_path = OUT_DIR / "pass1_imo_grades_cache.jsonl"
    grade_cache: dict[str, dict[str, Any]] = {}
    if grade_cache_path.exists():
        for line in grade_cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                g = json.loads(line)
                if g.get("ok"):
                    grade_cache[g["id"]] = g
            except Exception:
                pass

    to_grade = [r for r in gate1_passed if r["id"] not in grade_cache]
    print(f"[Pass1 Gate2] {len(gate1_passed) - len(to_grade)} cached, {len(to_grade)} to grade (conc={grade_concurrency})...", flush=True)

    if to_grade:
        g_sem = asyncio.Semaphore(grade_concurrency)
        g_lock = asyncio.Lock()
        g_done = 0

        async def _gworker(client: httpx.AsyncClient, r: dict[str, Any]) -> None:
            nonlocal g_done
            it = item_by_id[r["id"]]
            async with g_sem:
                g = await grade_proof_imo7_gemini(client, gem_key, it, r["content"])
            g_rec = {"id": r["id"], **g}
            async with g_lock:
                grade_cache[r["id"]] = g_rec
                if g_rec.get("ok"):
                    with open(grade_cache_path, "a", encoding="utf-8") as gf:
                        gf.write(json.dumps(g_rec, ensure_ascii=False) + "\n")
                g_done += 1
                if g_done % 20 == 0 or g_done == len(to_grade):
                    print(f"[Pass1 Gate2] Graded {g_done}/{len(to_grade)}...", flush=True)

        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=20.0)) as gclient:
            await asyncio.gather(*(_gworker(gclient, r) for r in to_grade))

    # ── Save Clean Partitioned Outputs ────────────────────────────────────────
    accepted_7of7: list[dict[str, Any]] = []
    rejected_lt7: list[dict[str, Any]] = []
    pass2_queue: list[dict[str, Any]] = []
    imo_score_dist: Counter[int] = Counter()
    fail_reasons: Counter[str] = Counter()

    for r in all_recs:
        it = item_by_id[r["id"]]
        if r["gate1_passed"]:
            g = grade_cache.get(r["id"], {"score": 0, "errors": ["missing_grade"], "rationale": "", "ok": False})
            r["imo_grade"] = g
            sc = int(g.get("score", 0))
            imo_score_dist[sc] += 1
            if sc == 7:
                r["accepted_sft"] = True
                accepted_7of7.append({**r, "problem": it["problem"], "user_prompt": it["user_prompt"], "problem_type": it["problem_type"], "exam_round": it["exam_round"]})
            else:
                r["accepted_sft"] = False
                fail_reasons[f"imo_score_{sc}of7"] += 1
                rejected_lt7.append({**r, "problem": it["problem"], "user_prompt": it["user_prompt"], "problem_type": it["problem_type"], "exam_round": it["exam_round"]})
                pass2_queue.append(
                    {
                        "id": it["id"],
                        "modality": it["modality"],
                        "problem_type": it["problem_type"],
                        "exam_round": it["exam_round"],
                        "difficulty_bucket": it["difficulty_bucket"],
                        "gold_answer": it["gold_answer"],
                        "pass1_fail_reason": f"imo_score_{sc}of7",
                        "pass1_imo_errors": g.get("errors", []),
                        "pass1_completion_tokens": r.get("completion_tokens", 0),
                    }
                )
        else:
            r["imo_grade"] = None
            r["accepted_sft"] = False
            frsn = r.get("answer_reason") or "gate1_fail"
            if r.get("answer_passed") and not (r.get("u3_reasoning", 0.0) >= 0.45 and r.get("u3_content", 0.0) >= 0.45):
                frsn = "repetition_loop"
            fail_reasons[frsn] += 1
            pass2_queue.append(
                {
                    "id": it["id"],
                    "modality": it["modality"],
                    "problem_type": it["problem_type"],
                    "exam_round": it["exam_round"],
                    "difficulty_bucket": it["difficulty_bucket"],
                    "gold_answer": it["gold_answer"],
                    "pass1_fail_reason": frsn,
                    "pass1_pred": r.get("pred", ""),
                    "pass1_completion_tokens": r.get("completion_tokens", 0),
                }
            )

    with open(OUT_DIR / "pass1_accepted_7of7.jsonl", "w", encoding="utf-8") as f:
        for x in accepted_7of7:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "pass1_rejected_lt7.jsonl", "w", encoding="utf-8") as f:
        for x in rejected_lt7:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "pass2_queue.jsonl", "w", encoding="utf-8") as f:
        for x in pass2_queue:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    summary = {
        "teacher_model": model,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "total_input": len(pool),
        "input_by_modality": {"text": text_cnt, "mm": mm_cnt},
        "gen_wall_s": round(gen_wall_s, 2),
        "total_wall_s": round(time.time() - t_all0, 2),
        "total_completion_tokens": tot_tok,
        "total_cost_usd": round(tot_cost, 4),
        "finish_reasons": dict(fr_counts),
        "gate1_passed": len(gate1_passed),
        "gate1_by_modality": {"text": g1_text, "mm": g1_mm},
        "imo_score_dist": dict(sorted(imo_score_dist.items())),
        "accepted_7of7": len(accepted_7of7),
        "accepted_by_modality": {
            "text": sum(1 for x in accepted_7of7 if x["modality"] == "text"),
            "mm": sum(1 for x in accepted_7of7 if x["modality"] == "mm"),
        },
        "rejected_lt7": len(rejected_lt7),
        "pass2_queue_total": len(pass2_queue),
        "pass2_queue_by_modality": {
            "text": sum(1 for x in pass2_queue if x["modality"] == "text"),
            "mm": sum(1 for x in pass2_queue if x["modality"] == "mm"),
        },
        "fail_reasons": dict(fail_reasons.most_common()),
    }
    (OUT_DIR / "pass1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== PASS 1 COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)


async def run_pass2(
    text_model: str = "deepseek/deepseek-v4-pro",
    text_effort: str = "high",
    mm_trunc_model: str = "deepseek/deepseek-v4.1-flash-1017",
    mm_wrong_model: str = "qwen/qwen3.5-397b-a17b",
    max_tokens: int = 56000,
    concurrency: int = 24,
    grade_concurrency: int = 5,
) -> None:
    """Pass 2 escalation on all unsolved / truncated / <7/7 items from Pass 1."""
    t_all0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    or_key = _load_env_key("OPENROUTER_API_KEY")
    gem_key = load_gemini_key(ROOT)
    assert or_key, "OPENROUTER_API_KEY missing in .env"
    assert gem_key, "GEMINI_API_KEY missing in .env"

    pool = load_confirmed_hard_292()
    item_by_id = {x["id"]: x for x in pool}

    p1_acc_path = OUT_DIR / "pass1_accepted_7of7.jsonl"
    p1_accepted = [json.loads(l) for l in open(p1_acc_path)] if p1_acc_path.exists() else []
    p1_acc_ids = {x["id"] for x in p1_accepted}

    q_path = OUT_DIR / "pass2_queue.jsonl"
    queue_rows = [json.loads(l) for l in open(q_path)] if q_path.exists() else []
    queue_rows = [q for q in queue_rows if q["id"] not in p1_acc_ids and q["id"] in item_by_id]

    # Route each queued item to its Pass 2 teacher
    plan: list[tuple[dict[str, Any], str, str | None]] = []
    for q in queue_rows:
        it = item_by_id[q["id"]]
        if it["modality"] == "text":
            plan.append((it, text_model, text_effort))
        else:
            if q.get("pass1_fail_reason") == "truncated_32k":
                plan.append((it, mm_trunc_model, "high"))
            else:
                plan.append((it, mm_wrong_model, None))

    route_counts = Counter((it["modality"], mdl) for it, mdl, _ in plan)
    print(
        f"[Pass2] Queue={len(plan)} items | routes={dict(route_counts)} | max_tokens={max_tokens}, conc={concurrency}",
        flush=True,
    )

    raw_path = OUT_DIR / "pass2_raw.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("error") is None and rec.get("id") in item_by_id:
                    cached[rec["id"]] = rec
            except Exception:
                pass

    todo = [(it, mdl, eff) for it, mdl, eff in plan if it["id"] not in cached]
    print(f"[Pass2] Resuming: {len(plan) - len(todo)}/{len(plan)} cached, {len(todo)} todo", flush=True)

    t_gen0 = time.time()
    done_cnt = len(plan) - len(todo)
    fr_counts: Counter[str] = Counter(cached[it["id"]].get("finish_reason", "stop") for it, _, _ in plan if it["id"] in cached)
    tot_tok = sum(int(cached[it["id"]].get("completion_tokens") or 0) for it, _, _ in plan if it["id"] in cached)
    tot_cost = sum(float(cached[it["id"]].get("cost_usd") or 0.0) for it, _, _ in plan if it["id"] in cached)

    if todo:
        sem = asyncio.Semaphore(concurrency)
        wlock = asyncio.Lock()
        limits = httpx.Limits(max_connections=max(128, concurrency * 2), max_keepalive_connections=max(64, concurrency))
        err_logged = 0

        async def _worker(client: httpx.AsyncClient, idx: int, it: dict[str, Any], mdl: str, eff: str | None) -> None:
            nonlocal done_cnt, tot_tok, tot_cost, err_logged
            if idx < concurrency:
                await asyncio.sleep(0.2 * idx)
            async with sem:
                rec = await call_openrouter_one(
                    client,
                    or_key,
                    mdl,
                    it,
                    max_tokens=max_tokens,
                    temperature=1.0,
                    top_p=0.95,
                    reasoning_effort=eff,
                    quiet=True,
                )
            async with wlock:
                cached[it["id"]] = rec
                if rec.get("error") is None:
                    with open(raw_path, "a", encoding="utf-8") as rf:
                        rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                elif err_logged < 8:
                    err_logged += 1
                    print(f"  [Pass2 ERR #{err_logged}] {it['id']} ({mdl}): {rec['error']}", flush=True)
                done_cnt += 1
                fr_counts[rec.get("finish_reason") or "error"] += 1
                tot_tok += int(rec.get("completion_tokens") or 0)
                tot_cost += float(rec.get("cost_usd") or 0.0)
                if done_cnt % 10 == 0 or done_cnt == len(plan):
                    dt = max(time.time() - t_gen0, 0.1)
                    print(
                        f"[Pass2 Gen] {done_cnt}/{len(plan)} done in {dt:.1f}s | "
                        f"tok={tot_tok:,} ({tot_tok / dt:.0f} tok/s) | cost=${tot_cost:.3f} | fr={dict(fr_counts)}",
                        flush=True,
                    )

        timeout_cfg = httpx.Timeout(connect=30.0, read=180.0, write=60.0, pool=60.0)
        async with httpx.AsyncClient(timeout=timeout_cfg, limits=limits) as client:
            await asyncio.gather(*(_worker(client, i, it, mdl, eff) for i, (it, mdl, eff) in enumerate(todo)))

    gen_wall_s = time.time() - t_gen0
    all_recs = [cached[it["id"]] for it, _, _ in plan if it["id"] in cached]

    # Gate 1: Answer verification + anti-loop
    verifier = INOIVerifier()
    routed: list[dict[str, Any]] = []
    for r in all_recs:
        it = item_by_id[r["id"]]
        r["gold_answer"] = it["gold_answer"]
        if r.get("error") is not None or r.get("finish_reason") != "stop" or not r.get("content"):
            r["pred"] = ""
            r["det_verdict"] = "DEFINITELY_WRONG"
            r["det_reason"] = "api_error" if r.get("error") else ("truncated_56k" if r.get("finish_reason") == "length" else "empty_content")
            r["answer_passed"] = False
            r["answer_reason"] = r["det_reason"]
            continue
        verdict, reason, pred = verifier.route(r["content"], it["gold_answer"])
        r["pred"] = pred
        r["det_verdict"] = verdict
        r["det_reason"] = reason
        if verdict == "DEFINITELY_RIGHT":
            r["answer_passed"] = True
            r["answer_reason"] = reason
        elif verdict == "DEFINITELY_WRONG":
            r["answer_passed"] = False
            r["answer_reason"] = reason
        else:
            uid = f"p2_{r['id']}"
            r["uid"] = uid
            routed.append({"uid": uid, "id": r["id"], "problem": it["user_prompt"], "gold": it["gold_answer"], "pred": pred})

    if routed:
        jmap = await judge_routed_with_gemini(
            routed,
            cache_path=OUT_DIR / ".gemini_pass2_equiv_cache.jsonl",
            api_key=gem_key,
            model="gemini-3-flash-preview",
            concurrency=grade_concurrency,
        )
        for r in all_recs:
            if r["det_verdict"] == "ROUTE_TO_LLM_JUDGE":
                j = jmap[r["uid"]]
                r["answer_passed"] = bool(j.get("equivalent", False))
                r["answer_reason"] = "gemini_equiv" if r["answer_passed"] else "gemini_mismatch"
                r["equiv_judge_reason"] = j.get("reason", "")

    gate1_passed: list[dict[str, Any]] = []
    for r in all_recs:
        has_reas = len(r.get("reasoning") or "") >= 200
        no_loop = (r.get("u3_reasoning", 0.0) >= 0.45) and (r.get("u3_content", 0.0) >= 0.45)
        r["gate1_passed"] = bool(r["answer_passed"] and r["finish_reason"] == "stop" and has_reas and no_loop)
        if r["gate1_passed"]:
            gate1_passed.append(r)

    print(f"[Pass2 Gate1 DONE] {len(gate1_passed)}/{len(all_recs)} passed Gate 1 -> Gate 2 IMO 0-7 grading...", flush=True)

    # Gate 2: IMO 0-7 Proof Rigor Audit
    grade_cache_path = OUT_DIR / "pass2_imo_grades_cache.jsonl"
    grade_cache: dict[str, dict[str, Any]] = {}
    if grade_cache_path.exists():
        for line in grade_cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                g = json.loads(line)
                if g.get("ok"):
                    grade_cache[g["id"]] = g
            except Exception:
                pass

    to_grade = [r for r in gate1_passed if r["id"] not in grade_cache]
    if to_grade:
        g_sem = asyncio.Semaphore(grade_concurrency)
        g_lock = asyncio.Lock()
        g_done = 0

        async def _gworker(client: httpx.AsyncClient, r: dict[str, Any]) -> None:
            nonlocal g_done
            it = item_by_id[r["id"]]
            async with g_sem:
                g = await grade_proof_imo7_gemini(client, gem_key, it, r["content"])
            g_rec = {"id": r["id"], **g}
            async with g_lock:
                grade_cache[r["id"]] = g_rec
                if g_rec.get("ok"):
                    with open(grade_cache_path, "a", encoding="utf-8") as gf:
                        gf.write(json.dumps(g_rec, ensure_ascii=False) + "\n")
                g_done += 1
                if g_done % 15 == 0 or g_done == len(to_grade):
                    print(f"[Pass2 Gate2] Graded {g_done}/{len(to_grade)}...", flush=True)

        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=20.0)) as gclient:
            await asyncio.gather(*(_gworker(gclient, r) for r in to_grade))

    p2_accepted: list[dict[str, Any]] = []
    p2_rejected: list[dict[str, Any]] = []
    still_unsolved: list[dict[str, Any]] = []
    imo_dist: Counter[int] = Counter()
    fail_reasons: Counter[str] = Counter()
    acc_by_teacher: Counter[str] = Counter()

    for r in all_recs:
        it = item_by_id[r["id"]]
        if r["gate1_passed"]:
            g = grade_cache.get(r["id"], {"score": 0, "errors": ["missing_grade"], "rationale": "", "ok": False})
            r["imo_grade"] = g
            sc = int(g.get("score", 0))
            imo_dist[sc] += 1
            if sc == 7:
                r["accepted_sft"] = True
                acc_by_teacher[r["teacher_model"]] += 1
                p2_accepted.append({**r, "problem": it["problem"], "user_prompt": it["user_prompt"], "problem_type": it["problem_type"], "exam_round": it["exam_round"]})
            else:
                r["accepted_sft"] = False
                fail_reasons[f"imo_score_{sc}of7"] += 1
                p2_rejected.append({**r, "problem": it["problem"], "user_prompt": it["user_prompt"], "problem_type": it["problem_type"], "exam_round": it["exam_round"]})
                still_unsolved.append({"id": it["id"], "modality": it["modality"], "teacher": r["teacher_model"], "reason": f"imo_score_{sc}of7", "gold_answer": it["gold_answer"]})
        else:
            r["imo_grade"] = None
            r["accepted_sft"] = False
            frsn = r.get("answer_reason") or "gate1_fail"
            fail_reasons[frsn] += 1
            still_unsolved.append({"id": it["id"], "modality": it["modality"], "teacher": r["teacher_model"], "reason": frsn, "gold_answer": it["gold_answer"]})

    with open(OUT_DIR / "pass2_accepted_7of7.jsonl", "w", encoding="utf-8") as f:
        for x in p2_accepted:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "pass2_rejected_lt7.jsonl", "w", encoding="utf-8") as f:
        for x in p2_rejected:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "still_unsolved.jsonl", "w", encoding="utf-8") as f:
        for x in still_unsolved:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    # Merge Pass 1 + Pass 2 accepted 7/7 proofs into final master file
    combined_acc = list(p1_accepted) + list(p2_accepted)
    with open(OUT_DIR / "inoi_final_accepted_7of7.jsonl", "w", encoding="utf-8") as f:
        for x in combined_acc:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    summary = {
        "pass2_input": len(plan),
        "routes": {f"{m}__{t}": c for (m, t), c in route_counts.items()},
        "max_tokens": max_tokens,
        "gen_wall_s": round(gen_wall_s, 2),
        "total_wall_s": round(time.time() - t_all0, 2),
        "total_completion_tokens": tot_tok,
        "pass2_cost_usd": round(tot_cost, 4),
        "finish_reasons": dict(fr_counts),
        "gate1_passed": len(gate1_passed),
        "imo_score_dist": dict(sorted(imo_dist.items())),
        "pass2_accepted_7of7": len(p2_accepted),
        "pass2_accepted_by_teacher": dict(acc_by_teacher),
        "still_unsolved_count": len(still_unsolved),
        "fail_reasons": dict(fail_reasons.most_common()),
        "combined_total_accepted_7of7": len(combined_acc),
        "combined_by_modality": {
            "text": sum(1 for x in combined_acc if x["modality"] == "text"),
            "mm": sum(1 for x in combined_acc if x["modality"] == "mm"),
        },
    }
    (OUT_DIR / "pass2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== PASS 2 COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)


async def run_pass3_kimi(
    model: str = "moonshotai/kimi-k3.1-pro",
    reasoning_effort: str = "high",
    max_tokens: int = 56000,
    concurrency: int = 16,
    grade_concurrency: int = 5,
) -> None:
    """Pass 3 surgical frontier boss pass: send all remaining clean unsolved problems to Kimi K3.1 Pro."""
    t_all0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    or_key = _load_env_key("OPENROUTER_API_KEY")
    gem_key = load_gemini_key(ROOT)
    assert or_key, "OPENROUTER_API_KEY missing in .env"
    assert gem_key, "GEMINI_API_KEY missing in .env"

    pool = load_confirmed_hard_292()
    item_by_id = {x["id"]: x for x in pool}

    p1_acc = [json.loads(l) for l in open(OUT_DIR / "pass1_accepted_7of7.jsonl")] if (OUT_DIR / "pass1_accepted_7of7.jsonl").exists() else []
    p2_acc = [json.loads(l) for l in open(OUT_DIR / "pass2_accepted_7of7.jsonl")] if (OUT_DIR / "pass2_accepted_7of7.jsonl").exists() else []
    already_acc = {x["id"] for x in p1_acc} | {x["id"] for x in p2_acc}

    unsolved_rows = [json.loads(l) for l in open(OUT_DIR / "still_unsolved.jsonl")] if (OUT_DIR / "still_unsolved.jsonl").exists() else []
    targets = [item_by_id[u["id"]] for u in unsolved_rows if u["id"] in item_by_id and u["id"] not in already_acc]

    t_cnt = sum(1 for x in targets if x["modality"] == "text")
    m_cnt = sum(1 for x in targets if x["modality"] == "mm")
    print(
        f"[Pass3 Kimi] Loaded {len(targets)} unsolved targets (text={t_cnt}, mm={m_cnt}) | "
        f"model={model}, effort={reasoning_effort}, max_tokens={max_tokens}, conc={concurrency}",
        flush=True,
    )

    raw_path = OUT_DIR / "pass3_kimi_raw.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("error") is None and rec.get("id") in item_by_id:
                    cached[rec["id"]] = rec
            except Exception:
                pass

    todo = [it for it in targets if it["id"] not in cached]
    print(f"[Pass3 Kimi] Resuming: {len(targets) - len(todo)}/{len(targets)} cached, {len(todo)} todo", flush=True)

    t_gen0 = time.time()
    done_cnt = len(targets) - len(todo)
    fr_counts: Counter[str] = Counter(cached[it["id"]].get("finish_reason", "stop") for it in targets if it["id"] in cached)
    tot_tok = sum(int(cached[it["id"]].get("completion_tokens") or 0) for it in targets if it["id"] in cached)
    tot_cost = sum(float(cached[it["id"]].get("cost_usd") or 0.0) for it in targets if it["id"] in cached)

    if todo:
        sem = asyncio.Semaphore(concurrency)
        wlock = asyncio.Lock()
        limits = httpx.Limits(max_connections=max(64, concurrency * 2), max_keepalive_connections=max(32, concurrency))
        err_logged = 0

        async def _worker(client: httpx.AsyncClient, idx: int, it: dict[str, Any]) -> None:
            nonlocal done_cnt, tot_tok, tot_cost, err_logged
            if idx < concurrency:
                await asyncio.sleep(0.25 * idx)
            async with sem:
                rec = await call_openrouter_one(
                    client,
                    or_key,
                    model,
                    it,
                    max_tokens=max_tokens,
                    temperature=1.0,
                    top_p=0.95,
                    reasoning_effort=reasoning_effort,
                    quiet=True,
                )
            async with wlock:
                cached[it["id"]] = rec
                if rec.get("error") is None:
                    with open(raw_path, "a", encoding="utf-8") as rf:
                        rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                elif err_logged < 8:
                    err_logged += 1
                    print(f"  [Pass3 ERR #{err_logged}] {it['id']} ({it['modality']}): {rec['error']}", flush=True)
                done_cnt += 1
                fr_counts[rec.get("finish_reason") or "error"] += 1
                tot_tok += int(rec.get("completion_tokens") or 0)
                tot_cost += float(rec.get("cost_usd") or 0.0)
                if done_cnt % 6 == 0 or done_cnt == len(targets):
                    dt = max(time.time() - t_gen0, 0.1)
                    print(
                        f"[Pass3 Gen] {done_cnt}/{len(targets)} done in {dt:.1f}s | "
                        f"tok={tot_tok:,} ({tot_tok / dt:.0f} tok/s) | cost=${tot_cost:.3f} | fr={dict(fr_counts)}",
                        flush=True,
                    )

        timeout_cfg = httpx.Timeout(connect=30.0, read=240.0, write=60.0, pool=60.0)
        async with httpx.AsyncClient(timeout=timeout_cfg, limits=limits) as client:
            await asyncio.gather(*(_worker(client, i, it) for i, it in enumerate(todo)))

    gen_wall_s = time.time() - t_gen0
    all_recs = [cached[it["id"]] for it in targets if it["id"] in cached]

    # Gate 1: Answer verification + anti-loop
    verifier = INOIVerifier()
    routed: list[dict[str, Any]] = []
    for r in all_recs:
        it = item_by_id[r["id"]]
        r["gold_answer"] = it["gold_answer"]
        if r.get("error") is not None or r.get("finish_reason") != "stop" or not r.get("content"):
            r["pred"] = ""
            r["det_verdict"] = "DEFINITELY_WRONG"
            r["det_reason"] = "api_error" if r.get("error") else ("truncated_56k" if r.get("finish_reason") == "length" else "empty_content")
            r["answer_passed"] = False
            r["answer_reason"] = r["det_reason"]
            continue
        verdict, reason, pred = verifier.route(r["content"], it["gold_answer"])
        r["pred"] = pred
        r["det_verdict"] = verdict
        r["det_reason"] = reason
        if verdict == "DEFINITELY_RIGHT":
            r["answer_passed"] = True
            r["answer_reason"] = reason
        elif verdict == "DEFINITELY_WRONG":
            r["answer_passed"] = False
            r["answer_reason"] = reason
        else:
            uid = f"p3_{r['id']}"
            r["uid"] = uid
            routed.append({"uid": uid, "id": r["id"], "problem": it["user_prompt"], "gold": it["gold_answer"], "pred": pred})

    if routed:
        jmap = await judge_routed_with_gemini(
            routed,
            cache_path=OUT_DIR / ".gemini_pass3_equiv_cache.jsonl",
            api_key=gem_key,
            model="gemini-3-flash-preview",
            concurrency=grade_concurrency,
        )
        for r in all_recs:
            if r["det_verdict"] == "ROUTE_TO_LLM_JUDGE":
                j = jmap[r["uid"]]
                r["answer_passed"] = bool(j.get("equivalent", False))
                r["answer_reason"] = "gemini_equiv" if r["answer_passed"] else "gemini_mismatch"
                r["equiv_judge_reason"] = j.get("reason", "")

    gate1_passed: list[dict[str, Any]] = []
    for r in all_recs:
        has_reas = len(r.get("reasoning") or "") >= 200
        no_loop = (r.get("u3_reasoning", 0.0) >= 0.45) and (r.get("u3_content", 0.0) >= 0.45)
        r["gate1_passed"] = bool(r["answer_passed"] and r["finish_reason"] == "stop" and has_reas and no_loop)
        if r["gate1_passed"]:
            gate1_passed.append(r)

    print(
        f"[Pass3 Gate1 DONE] {len(gate1_passed)}/{len(all_recs)} passed Gate 1 "
        f"(text={sum(1 for r in gate1_passed if r['modality']=='text')}/{t_cnt}, "
        f"mm={sum(1 for r in gate1_passed if r['modality']=='mm')}/{m_cnt}) -> Gate 2 IMO 0-7 grading...",
        flush=True,
    )

    # Gate 2: IMO 0-7 Proof Rigor Audit
    grade_cache_path = OUT_DIR / "pass3_imo_grades_cache.jsonl"
    grade_cache: dict[str, dict[str, Any]] = {}
    if grade_cache_path.exists():
        for line in grade_cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                g = json.loads(line)
                if g.get("ok"):
                    grade_cache[g["id"]] = g
            except Exception:
                pass

    to_grade = [r for r in gate1_passed if r["id"] not in grade_cache]
    if to_grade:
        g_sem = asyncio.Semaphore(grade_concurrency)
        g_lock = asyncio.Lock()
        g_done = 0

        async def _gworker(client: httpx.AsyncClient, r: dict[str, Any]) -> None:
            nonlocal g_done
            it = item_by_id[r["id"]]
            async with g_sem:
                g = await grade_proof_imo7_gemini(client, gem_key, it, r["content"])
            g_rec = {"id": r["id"], **g}
            async with g_lock:
                grade_cache[r["id"]] = g_rec
                if g_rec.get("ok"):
                    with open(grade_cache_path, "a", encoding="utf-8") as gf:
                        gf.write(json.dumps(g_rec, ensure_ascii=False) + "\n")
                g_done += 1
                if g_done % 10 == 0 or g_done == len(to_grade):
                    print(f"[Pass3 Gate2] Graded {g_done}/{len(to_grade)}...", flush=True)

        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=20.0)) as gclient:
            await asyncio.gather(*(_gworker(gclient, r) for r in to_grade))

    p3_accepted: list[dict[str, Any]] = []
    p3_rejected: list[dict[str, Any]] = []
    final_unsolved: list[dict[str, Any]] = []
    imo_dist: Counter[int] = Counter()
    fail_reasons: Counter[str] = Counter()

    for r in all_recs:
        it = item_by_id[r["id"]]
        if r["gate1_passed"]:
            g = grade_cache.get(r["id"], {"score": 0, "errors": ["missing_grade"], "rationale": "", "ok": False})
            r["imo_grade"] = g
            sc = int(g.get("score", 0))
            imo_dist[sc] += 1
            if sc == 7:
                r["accepted_sft"] = True
                p3_accepted.append({**r, "problem": it["problem"], "user_prompt": it["user_prompt"], "problem_type": it["problem_type"], "exam_round": it["exam_round"]})
            else:
                r["accepted_sft"] = False
                fail_reasons[f"imo_score_{sc}of7"] += 1
                p3_rejected.append({**r, "problem": it["problem"], "user_prompt": it["user_prompt"], "problem_type": it["problem_type"], "exam_round": it["exam_round"]})
                final_unsolved.append({"id": it["id"], "modality": it["modality"], "teacher": model, "reason": f"imo_score_{sc}of7", "gold_answer": it["gold_answer"]})
        else:
            r["imo_grade"] = None
            r["accepted_sft"] = False
            frsn = r.get("answer_reason") or "gate1_fail"
            fail_reasons[frsn] += 1
            final_unsolved.append({"id": it["id"], "modality": it["modality"], "teacher": model, "reason": frsn, "gold_answer": it["gold_answer"], "pred": r.get("pred", "")})

    with open(OUT_DIR / "pass3_kimi_accepted_7of7.jsonl", "w", encoding="utf-8") as f:
        for x in p3_accepted:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "pass3_kimi_rejected_lt7.jsonl", "w", encoding="utf-8") as f:
        for x in p3_rejected:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "still_unsolved_after_kimi.jsonl", "w", encoding="utf-8") as f:
        for x in final_unsolved:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    # Merge Pass 1 + Pass 2 + Pass 3 into master accepted 7/7 file
    combined = list(p1_acc) + list(p2_acc) + list(p3_accepted)
    with open(OUT_DIR / "inoi_final_accepted_7of7.jsonl", "w", encoding="utf-8") as f:
        for x in combined:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    summary = {
        "teacher_model": model,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "pass3_input": len(targets),
        "input_by_modality": {"text": t_cnt, "mm": m_cnt},
        "gen_wall_s": round(gen_wall_s, 2),
        "total_wall_s": round(time.time() - t_all0, 2),
        "total_completion_tokens": tot_tok,
        "pass3_cost_usd": round(tot_cost, 4),
        "finish_reasons": dict(fr_counts),
        "gate1_passed": len(gate1_passed),
        "imo_score_dist": dict(sorted(imo_dist.items())),
        "pass3_accepted_7of7": len(p3_accepted),
        "pass3_accepted_by_modality": {
            "text": sum(1 for x in p3_accepted if x["modality"] == "text"),
            "mm": sum(1 for x in p3_accepted if x["modality"] == "mm"),
        },
        "final_unsolved_count": len(final_unsolved),
        "fail_reasons": dict(fail_reasons.most_common()),
        "combined_total_accepted_7of7": len(combined),
        "combined_by_modality": {
            "text": sum(1 for x in combined if x["modality"] == "text"),
            "mm": sum(1 for x in combined if x["modality"] == "mm"),
        },
    }
    (OUT_DIR / "pass3_kimi_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== PASS 3 KIMI COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 3-problem / 4-call OpenRouter smoke test")
    ap.add_argument("--pass1", action="store_true", help="Run Pass 1 (v4.1-flash-1017, high effort, 32k) on all 292")
    ap.add_argument("--pass2", action="store_true", help="Run Pass 2 escalation on remaining unsolved/truncated items")
    ap.add_argument("--pass3-kimi", action="store_true", help="Run Pass 3 Kimi K3.1 Pro on remaining 66 unsolved items")
    ap.add_argument("--grade-only", action="store_true", help="Skip OpenRouter generation and run Gate 1 + Gate 2 on cached Pass 1 rows")
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--effort", type=str, default="high")
    ap.add_argument("--model", type=str, default="deepseek/deepseek-v4.1-flash-1017")
    args = ap.parse_args()
    if args.smoke:
        asyncio.run(run_smoke())
    elif args.pass1 or args.grade_only:
        asyncio.run(
            run_pass1(
                model=args.model,
                reasoning_effort=args.effort,
                max_tokens=args.max_tokens,
                concurrency=0 if args.grade_only else args.concurrency,
            )
        )
    elif args.pass2:
        asyncio.run(
            run_pass2(
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
            )
        )
    elif args.pass3_kimi:
        asyncio.run(
            run_pass3_kimi(
                model=args.model if args.model != "deepseek/deepseek-v4.1-flash-1017" else "moonshotai/kimi-k3.1-pro",
                reasoning_effort=args.effort,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
            )
        )
    else:
        raise SystemExit("Pass --smoke, --pass1, --pass2, --pass3-kimi, or --grade-only")


if __name__ == "__main__":
    main()
