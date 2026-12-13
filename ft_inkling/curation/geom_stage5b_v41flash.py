#!/usr/bin/env python3
"""Stage 5B (Pass 1): Distill all 180 confirmed-hard Stage-4 Geometry proofs using
`deepseek/deepseek-v4.1-flash-1017` on OpenRouter ($0.045/M in, $0.250/M out; ~$2.85 total).

Stores exact SFT schema (`reasoning_content` + `content`), enforces `finish_reason == "stop"`,
non-empty proof, and anti-loop checks. Fully resumable checkpoint.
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
    OPENROUTER_URL,
    OUT_DIR,
    SFT_PROOF_SYS,
    STAGE4_IN,
    detect_loop,
    load_env_key,
)

MODEL = "deepseek/deepseek-v4.1-flash-1017"
OUT_CKPT = OUT_DIR / "stage5b_v41flash_traces_180.jsonl"


async def main() -> None:
    or_key = load_env_key("OPENROUTER_API_KEY")
    rows = [json.loads(l) for l in STAGE4_IN.open(encoding="utf-8") if l.strip()]

    done: dict[str, dict[str, Any]] = {}
    if OUT_CKPT.exists():
        for l in OUT_CKPT.open(encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("ok"):
                    done[r["id"]] = r

    todo = [r for r in rows if r["id"] not in done]
    print(f"[Stage 5B {MODEL}] total={len(rows)} | cached={len(done)} | todo={len(todo)}", flush=True)
    if not todo:
        return

    sem = asyncio.Semaphore(32)
    write_lock = asyncio.Lock()
    headers = {"Authorization": f"Bearer {or_key}", "Content-Type": "application/json"}
    t0 = time.time()
    prog = {"done": 0, "fin": 0, "trunc": 0, "loop": 0, "err": 0, "tok": 0, "cost": 0.0, "prov": Counter()}

    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0)) as client:
        async def _one(row: dict[str, Any]) -> None:
            payload = {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": SFT_PROOF_SYS},
                    {"role": "user", "content": row["input"]},
                ],
                "max_tokens": 54000,
                "temperature": 0.8,
                "top_p": 0.95,
                "seed": 91000 + (abs(hash(row["id"])) % 100000),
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
                            "teacher": "ds_flash",
                            "model": MODEL,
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
                    rec["error"] = f"http_{resp.status_code}:{resp.text[:120]}"
                    await asyncio.sleep(min(30.0, 2.0 * (1.7 ** att)))
                except Exception as e:
                    rec["error"] = f"exc:{type(e).__name__}:{str(e)[:100]}"
                    await asyncio.sleep(min(30.0, 2.0 * (1.7 ** att)))

            async with write_lock:
                if rec["ok"]:
                    with OUT_CKPT.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done[row["id"]] = rec
                    if rec["finish_reason"] == "stop" and rec["content"] and not rec["loop_detected"]:
                        prog["fin"] += 1
                    elif rec["loop_detected"]:
                        prog["loop"] += 1
                    else:
                        prog["trunc"] += 1
                    prog["tok"] += rec["completion_tokens"]
                    prog["cost"] += rec["cost_usd"]
                    if rec["provider"]:
                        prog["prov"][rec["provider"]] += 1
                else:
                    prog["err"] += 1
                prog["done"] += 1
                if prog["done"] % 20 == 0 or prog["done"] == len(todo):
                    dt = max(1.0, time.time() - t0)
                    print(
                        f"  [5B V4.1-Flash] {prog['done']:3d}/{len(todo)} | fin_clean={prog['fin']} ({100*prog['fin']/prog['done']:.1f}%) "
                        f"trunc={prog['trunc']} loop={prog['loop']} err={prog['err']} "
                        f"| tok={prog['tok']/1e6:.2f}M ({prog['tok']/dt:.0f} tok/s) "
                        f"| cost=${prog['cost']:.3f} | {dt/60:.1f}m",
                        flush=True,
                    )

        await asyncio.gather(*(_one(r) for r in todo))

    all_trs = list(done.values())
    fin_clean = sum(1 for t in all_trs if t.get("finish_reason") == "stop" and t.get("content") and not t.get("loop_detected"))
    tot_cost = sum(float(t.get("cost_usd", 0.0)) for t in all_trs)
    print(f"\nDONE Stage 5B: {len(all_trs)}/{len(rows)} traces | fin_clean={fin_clean} ({100*fin_clean/len(rows):.1f}%) | total_cost=${tot_cost:.3f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
