#!/usr/bin/env python3
"""
Calibrated L3 Main-Idea / Technique Combination Extractor (Text + Lean 4.27).

Extracts 2-4 variable-agnostic, reusable L3 mathematical techniques (fine enough to cluster
problems solved by the same specific trick into ~10-problem groups, while avoiding both
too-coarse L1 labels like "AM-GM / Pigeonhole" and over-specific L4 constants like "998" / "10/89").

For Lean 4.27 theorems without reference proofs, also flags subtle formalization defects
(quantifier mis-scoping, missing domain/sign hypotheses, Nat subtraction truncation).

Usage:
  uv run --with httpx python3 -u scripts/curation/extract_l3_ideas.py --target pilot
  uv run --with httpx python3 -u scripts/curation/extract_l3_ideas.py --target text_proofs
  uv run --with httpx python3 -u scripts/curation/extract_l3_ideas.py --target lean
  uv run --with httpx python3 -u scripts/curation/extract_l3_ideas.py --target text_sa
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

TEXT_L3_SYS = """You are an IMO gold medalist decomposing Olympiad math problems and their solutions into fine-grained, reusable "L3 Main Ideas" for technique-based clustering.

STRICT GRANULARITY RULES (L3 = specific reusable mechanism):
1. NEVER emit generic L1 labels alone (BANNED as standalone ideas: "AM-GM", "Cauchy-Schwarz", "Pigeonhole Principle", "induction", "casework", "modular arithmetic", "graph theory", "complex numbers", "generating functions", "counting", "triangle geometry"). Every idea MUST specify the exact structural move, object transformation, or pairing mechanism!
2. NEVER bake in problem-specific numbers, years, or arbitrary variable names from the statement (NO "998", "11235", "10/89", "2024", "Q_3" unless referring to a universal mathematical structure). Phrase every idea so two different Olympiad problems using the exact same mathematical trick produce nearly identical idea strings.
3. Extract 2 to 4 atomic L3 ideas (each 10 to 24 words), ordered from the single most decisive crux (`ideas[0]` = `primary_crux`) to supporting structural moves.

CALIBRATED L3 GOLD EXAMPLES (match this exact granularity!):
- Algebra (P(x)^2 - 1 = P(x^2+1) of degree 998):
  * "coefficient-parity elimination reducing a polynomial functional equation to an even polynomial R(x^2)"
  * "shifting a polynomial by a fixed point of the outer map so roots propagate under the inner map"
  * "odd-degree real-root guarantee combined with a strictly growing real orbit forcing infinitely many roots"
- Number Theory (min (10^k-1)/gcd(N, 10^k-1) where N contains substring 11235):
  * "bijection between repeating-decimal substrings of N/(b^k-1) and denominators coprime to base via Euler's theorem"
  * "evaluating a rational generating function at reciprocal base to construct a small-denominator decimal containing a target digit block"
  * "shifting a decimal substring to a prefix via fractional parts and bounding denominator size using distinct-fraction separation |p/q - r/s| >= 1/(qs)"
- Combinatorics (cube vertex 2-coloring where monochromatic neighborhood forces vertex color):
  * "bipartitioning a symmetric regular graph into two independent halves so neighborhood constraints act purely across the cut"
  * "conditioning on the color-count histogram of one bipartite half to decouple constraints on the other half"
  * "counting valid assignments on the second half via exclusion of monochromatic-neighborhood blockers"
- Geometry (triangle orthocenter circle reflected onto circumcircle + complex unit circle):
  * "reflecting a point on the orthocenter circle across a triangle side so it lands on the main circumcircle"
  * "carrying auxiliary triangle centers through a line reflection so the target configuration shares the unit circumcircle"
  * "unit-circle complex coordinate evaluation combining orthocenter sum, line reflection formula, and angle-bisector arc relations"

Return ONLY valid JSON:
{
  "domain": "Algebra" | "Number Theory" | "Combinatorics" | "Geometry",
  "primary_crux": "string (exact match to ideas[0])",
  "ideas": ["idea 1", "idea 2", ...]
}"""

LEAN_L3_SYS = """You are an IMO gold medalist and Lean 4 / Mathlib expert decomposing a Lean 4.27 theorem (with its informal problem and optional proof/solution) into fine-grained, reusable "L3 Main Ideas" for technique-based clustering.

STRICT GRANULARITY RULES (L3 = specific reusable mechanism):
1. NEVER emit generic L1 labels alone (BANNED standalone: "AM-GM", "Cauchy-Schwarz", "Pigeonhole", "induction", "casework", "algebraic manipulation", "simp/ring/linarith"). Every idea MUST specify the exact mathematical structural move, transformation, or proof mechanism!
2. NEVER bake in problem-specific numbers/constants (`1000`, `2024`, `998`) or arbitrary variable names from the statement. Write concise variable-agnostic noun phrases (10-24 words), matching this exact style:
   - "angular pigeonhole on rays from a common interior point forcing two centers to subtend a small angle"
   - "shifting the operation xy+x+y by adding one to convert it into plain multiplication of shifted elements"
   - "expressing a constant common-neighbor condition as a matrix equation A^2 = kJ + diagonal degree matrix"
   - "factoring integer polynomial difference P(a)-P(b) by (a-b) and combining with product constraint via (x+y)^2 = (x-y)^2 + 4xy"
3. Extract 2 to 4 atomic L3 mathematical ideas (each 10 to 24 words), with `ideas[0]` = `primary_crux`.
4. Also list 1 to 3 concise Mathlib/Lean machinery tags actually relevant to proving this statement (e.g., "Polynomial.roots", "Finset.sum_induction", "ZMod / Nat.Prime", "Filter.Tendsto / HasDerivAt", "Real.sqrt / sq_nonneg", "EuclideanGeometry").
5. If NO verified Lean proof is provided, also carefully check the formal Lean 4.27 statement for subtle mathematical bugs (quantifier mis-scoping like `∀ x, P x ∨ Q x` vs `(∀ x, P x) ∨ (∀ x, Q x)`, missing non-negativity/domain hypothesis, Nat subtraction truncation, or false statement). Set `formalization_suspect: true` ONLY if you spot a concrete mathematical flaw/counterexample.

Return ONLY valid JSON:
{
  "domain": "Algebra" | "Number Theory" | "Combinatorics" | "Geometry",
  "primary_crux": "string (exact match to ideas[0])",
  "ideas": ["idea 1", "idea 2", ...],
  "mathlib_machinery": ["tag1", "tag2"],
  "formalization_suspect": false,
  "suspect_reason": ""
}"""


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def build_user_msg(row: dict, mode: str) -> str:
    if mode == "text":
        prob = (row["input"].get("problem") or "").strip()[:3000]
        ans = (row["input"].get("answer") or "").strip()
        sol = (row.get("reference_solution") or "").strip()[:4500]
        msg = f"PROBLEM:\n{prob}\n"
        if ans:
            msg += f"\nFINAL ANSWER: {ans}\n"
        if sol:
            msg += f"\nREFERENCE SOLUTION:\n{sol}\n"
        return msg

    # Lean mode
    nl = (row["input"].get("nl_problem") or "").strip()[:2200]
    formal = (row["input"].get("formal_statement") or "").strip()[:2500]
    ref_lean = (row.get("reference_proof") or "").strip()[:3000]
    matched_text = ((row.get("matched_text_ref") or {}).get("reference_solution") or "").strip()[:2500]
    msg = f"INFORMAL PROBLEM:\n{nl}\n\nFORMAL LEAN 4.27 STATEMENT:\n```lean\n{formal}\n```\n"
    if ref_lean:
        msg += f"\nREFERENCE LEAN PROOF (exists):\n```lean\n{ref_lean}\n```\n"
    elif matched_text:
        msg += f"\nMATCHED INFORMAL SOLUTION (no Lean proof yet):\n{matched_text}\n"
    else:
        msg += "\n(No reference proof provided — infer the exact mathematical L3 proof ideas and check for subtle formalization bugs.)\n"
    return msg


async def extract_one(client: httpx.AsyncClient, sem: asyncio.Semaphore, row: dict, mode: str) -> dict:
    sys_prompt = TEXT_L3_SYS if mode == "text" else LEAN_L3_SYS
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": build_user_msg(row, mode)},
        ],
        "max_tokens": 512,
        "temperature": 0.0,
        "chat_template_kwargs": {"thinking": False},
    }
    for att in range(5):
        try:
            async with sem:
                r = await client.post(NEBIUS_URL, json=payload, timeout=90.0)
            if r.status_code == 200:
                txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
                m = re.search(r"\{.*\}", txt, flags=re.S)
                if m:
                    obj = json.loads(m.group(0))
                    ideas = [str(x).strip() for x in (obj.get("ideas") or []) if str(x).strip()]
                    if not ideas and obj.get("primary_crux"):
                        ideas = [str(obj["primary_crux"]).strip()]
                    if not ideas:
                        continue
                    dom = str(obj.get("domain", "Algebra")).strip()
                    if dom not in ("Algebra", "Number Theory", "Combinatorics", "Geometry"):
                        low = dom.lower()
                        if "number" in low:
                            dom = "Number Theory"
                        elif "comb" in low or "graph" in low or "prob" in low:
                            dom = "Combinatorics"
                        elif "geom" in low:
                            dom = "Geometry"
                        else:
                            dom = "Algebra"
                    rec = {
                        "id": row["id"],
                        "source_dataset": row.get("source_dataset"),
                        "mode": mode,
                        "ok": True,
                        "domain": dom,
                        "primary_crux": ideas[0],
                        "ideas": ideas[:4],
                    }
                    if mode == "lean":
                        rec["mathlib_machinery"] = [str(x).strip() for x in (obj.get("mathlib_machinery") or []) if str(x).strip()][:4]
                        has_ref_lean = bool((row.get("reference_proof") or "").strip())
                        rec["has_ref_lean"] = has_ref_lean
                        rec["formalization_suspect"] = bool(obj.get("formalization_suspect", False)) and (not has_ref_lean)
                        rec["suspect_reason"] = str(obj.get("suspect_reason") or "")[:240]
                    return rec
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(25.0, (1.8 ** att) + random.uniform(0.2, 1.0)))
                continue
        except Exception:
            await asyncio.sleep(min(15.0, (1.6 ** att) + random.uniform(0.2, 0.8)))
    return {"id": row["id"], "source_dataset": row.get("source_dataset"), "mode": mode, "ok": False}


async def run_batch(
    rows: list[dict],
    mode: str,
    ckpt_path: Path,
    api_key: str,
    concurrency: int = 40,
) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if ckpt_path.exists():
        for l in ckpt_path.open(encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            rec = json.loads(l)
            if rec.get("ok"):
                done[rec["id"]] = rec

    todo = [r for r in rows if r["id"] not in done]
    print(f"[L3 Extract mode={mode}] total={len(rows)}, cached={len(done)}, todo={len(todo)}, conc={concurrency}")
    if not todo:
        return done

    headers = {"Authorization": f"Bearer {api_key}"}
    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    q: asyncio.Queue[dict | None] = asyncio.Queue()
    for r in todo:
        q.put_nowait(r)
    for _ in range(concurrency):
        q.put_nowait(None)

    t0 = time.time()
    completed = 0
    err = 0
    dom_c: Counter = Counter()

    async with httpx.AsyncClient(headers=headers, limits=httpx.Limits(max_connections=concurrency + 12)) as client:
        with ckpt_path.open("a", encoding="utf-8") as fh:
            async def worker():
                nonlocal completed, err
                while True:
                    r = await q.get()
                    if r is None:
                        return
                    rec = await extract_one(client, sem, r, mode=mode)
                    async with write_lock:
                        if rec.get("ok"):
                            done[r["id"]] = rec
                            dom_c[rec["domain"]] += 1
                        else:
                            err += 1
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        completed += 1
                        if completed % 100 == 0 or completed == len(todo):
                            fh.flush()
                            dt = time.time() - t0
                            rate = completed / max(dt, 1e-6)
                            eta_m = (len(todo) - completed) / max(rate, 1e-6) / 60.0
                            print(
                                f"  [L3 {mode:4s} {completed:5d}/{len(todo)}] {dt:6.1f}s | {rate:5.1f}/s | "
                                f"ETA {eta_m:4.1f}m | err={err} | doms={dict(dom_c)}"
                            )

            await asyncio.gather(*(worker() for _ in range(concurrency)))

    return done


def main():
    ap = argparse.ArgumentParser(description="Calibrated L3 Main-Idea Extractor")
    ap.add_argument("--target", choices=["pilot", "text_proofs", "lean", "text_sa"], default="pilot")
    ap.add_argument("--concurrency", type=int, default=40)
    args = ap.parse_args()

    env = load_env()
    api_key = env["NEBIUS_TOKEN_FACTORY"]
    out_dir = ROOT / "data" / "curation" / "l3_ideas"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.target == "pilot":
        proofs = [json.loads(l) for l in (ROOT / "data" / "clean_pool" / "text_full" / "text_proofs_with_refs.jsonl").open(encoding="utf-8") if l.strip()]
        sas = [json.loads(l) for l in (ROOT / "data" / "clean_pool" / "text_full" / "text_sa_s1_with_refs.jsonl").open(encoding="utf-8") if l.strip()]
        leans = [json.loads(l) for l in (ROOT / "data" / "clean_pool" / "lean_full" / "lean427_dedup_with_refs.jsonl").open(encoding="utf-8") if l.strip()]

        rng = random.Random(20261203)
        t_sample = rng.sample(proofs, 8) + rng.sample(sas, 4)
        l_proved = [r for r in leans if (r.get("reference_proof") or "").strip()]
        l_unproved = [r for r in leans if not (r.get("reference_proof") or "").strip()]
        l_sample = rng.sample(l_proved, 4) + rng.sample(l_unproved, 4)

        p_txt = out_dir / "pilot_text_l3.jsonl"
        p_lean = out_dir / "pilot_lean_l3.jsonl"
        p_txt.unlink(missing_ok=True)
        p_lean.unlink(missing_ok=True)

        t_done = asyncio.run(run_batch(t_sample, "text", p_txt, api_key, concurrency=16))
        l_done = asyncio.run(run_batch(l_sample, "lean", p_lean, api_key, concurrency=16))

        print("\n=== PILOT TEXT L3 SAMPLES (12) ===")
        for r in t_sample:
            res = t_done.get(r["id"], {})
            print(f"\n[{res.get('domain')}] {r['id']} ({r['input'].get('question_type')})")
            print(f"  PROB: {r['input']['problem'][:140].replace(chr(10), ' ')}...")
            for i, idea in enumerate(res.get("ideas", []), 1):
                print(f"    {i}. {idea}")

        print("\n=== PILOT LEAN L3 SAMPLES (8) ===")
        for r in l_sample:
            res = l_done.get(r["id"], {})
            tag = "PROVED" if res.get("has_ref_lean") else ("SUSPECT" if res.get("formalization_suspect") else "UNPROVED")
            print(f"\n[{res.get('domain')} | {tag}] {r['id']}")
            print(f"  NL: {r['input'].get('nl_problem', '')[:130].replace(chr(10), ' ')}...")
            for i, idea in enumerate(res.get("ideas", []), 1):
                print(f"    {i}. {idea}")
            print(f"  MATHLIB: {res.get('mathlib_machinery')}")
            if res.get("formalization_suspect"):
                print(f"  SUSPECT REASON: {res.get('suspect_reason')}")
        return

    if args.target == "text_proofs":
        rows = [json.loads(l) for l in (ROOT / "data" / "clean_pool" / "text_full" / "text_proofs_with_refs.jsonl").open(encoding="utf-8") if l.strip()]
        ckpt = out_dir / "text_proofs_l3.jsonl"
        asyncio.run(run_batch(rows, "text", ckpt, api_key, concurrency=args.concurrency))
    elif args.target == "lean":
        rows = [json.loads(l) for l in (ROOT / "data" / "clean_pool" / "lean_full" / "lean427_dedup_with_refs.jsonl").open(encoding="utf-8") if l.strip()]
        ckpt = out_dir / "lean427_l3.jsonl"
        asyncio.run(run_batch(rows, "lean", ckpt, api_key, concurrency=args.concurrency))
    elif args.target == "text_sa":
        # Prefer post-D6 verified-hard deduped SA if ready, else S1 survivors
        verified_p = ROOT / "data" / "clean_pool" / "text_full" / "text_sa_verified_hard_dedup.jsonl"
        in_p = verified_p if verified_p.exists() else (ROOT / "data" / "clean_pool" / "text_full" / "text_sa_s1_with_refs.jsonl")
        rows = [json.loads(l) for l in in_p.open(encoding="utf-8") if l.strip()]
        ckpt = out_dir / "text_sa_l3.jsonl"
        asyncio.run(run_batch(rows, "text", ckpt, api_key, concurrency=args.concurrency))


if __name__ == "__main__":
    main()
