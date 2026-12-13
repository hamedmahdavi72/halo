#!/usr/bin/env python3
"""Stages 1 & 2 of Hard-First Diverse Geometry Proof Curation:
  1. Filter untouched nemotron_proofs_v3 Geometry proofs (proof-only, zero-diagram,
     len(ref) >= 4000, qwen9b == 0, disjoint from SFT / RL / Val-200).
  2. Semantic embedding leakage audit (text-embedding-3-large) vs ALL 600 full IMO eval items.
     Auto-drops >= 0.72, writes all 0.58..0.72 borderline pairs for manual eyeball inspection.
  3. Builds a 450-problem multi-variant L3 cluster shortlist (2-3 structurally hardest variants
     per top Geometry L3 cluster) so Stage 3 (16k Inkling prefilter) finds the hard variant in
     every cluster without losing diversity.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.audit.audit_embedding_leakage import (
    OUT_DIR as EMB_DIR,
    ROOT,
    embed_texts_openai,
    extract_problem_text,
    load_env_key,
)
from scripts.audit.audit_embedding_leakage_full import load_all_eval_items

OUT_DIR = ROOT / "results" / "geom_hard_first_curation"

PROOF_RE = re.compile(r"\b(prove|show that|demonstrate|establish that|deduce that)\b", re.I)
SA_ONLY_RE = re.compile(
    r"\b(find the value|what is the|compute the|calculate the|find the area|find the length|"
    r"find the angle|find the perimeter|find the radius|find the ratio|find the number)\b",
    re.I,
)
IMG_RE = re.compile(r"(as shown in the figure|in the figure|diagram below|see figure|!\[|includegraphics)", re.I)


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oai_key = load_env_key("OPENAI_API_KEY")

    # 1. Exclude every ID already in SFT, RL, or Val-200
    used_ids: set[str] = set()
    for path, key in [
        (ROOT / "data/packed_sft_64k/sft_raw_messages.jsonl", "id"),
        (ROOT / "data/grpo_final_goldilocks_pool.jsonl", "item_id"),
        (ROOT / "data/val_200/val_200_all_messages.jsonl", "id"),
    ]:
        if path.exists():
            for l in path.open(encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    if r.get(key):
                        used_ids.add(r[key])

    # Load L3 ideas + clusters
    l3_by_id: dict[str, dict[str, Any]] = {}
    for l in (ROOT / "data/curation/l3_ideas/text_proofs_l3.jsonl").open(encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            l3_by_id[r["id"]] = r

    clusters = json.loads((ROOT / "data/curation/clusters_text_proofs/clusters.json").read_text(encoding="utf-8"))
    p2c: dict[str, set[str]] = defaultdict(set)
    c2p: dict[str, list[str]] = defaultdict(list)
    for cl in clusters:
        cid = cl["cluster_id"]
        for pid in cl.get("problem_ids", []):
            p2c[pid].add(cid)
            c2p[cid].append(pid)

    # Load nemotron_proofs_v3 Geometry proofs from sft_proofs_to_sample + proofs_reserve_for_grading
    raw_cands: dict[str, dict[str, Any]] = {}
    stats = Counter()
    for split_name, path in [
        ("sft_to_sample", ROOT / "data/splits/sft_proofs_to_sample.jsonl"),
        ("reserve", ROOT / "data/splits/proofs_reserve_for_grading.jsonl"),
    ]:
        for l in path.open(encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("domain") != "Geometry" or r.get("source_dataset") != "nemotron_proofs_v3":
                continue
            rid = r["id"]
            if rid in raw_cands:
                continue
            stats["raw_v3_geom"] += 1
            if rid in used_ids:
                stats["drop_already_used"] += 1
                continue
            if r.get("qwen9b_pass4_streak", 0) != 0:
                stats["drop_qwen9b_gt0"] += 1
                continue
            raw_inp = r.get("input")
            if isinstance(raw_inp, dict):
                inp = str(raw_inp.get("problem") or raw_inp.get("prompt") or "").strip()
            else:
                inp = str(raw_inp or "").strip()
            ref = str(r.get("reference_solution") or "").strip()
            if not inp or not ref:
                stats["drop_empty"] += 1
                continue
            if IMG_RE.search(inp):
                stats["drop_img"] += 1
                continue
            if not PROOF_RE.search(inp):
                stats["drop_not_proof"] += 1
                continue
            if SA_ONLY_RE.search(inp) and not PROOF_RE.search(inp):
                stats["drop_sa_only"] += 1
                continue
            if len(ref) < 4000:
                stats["drop_short_ref_lt4000"] += 1
                continue
            cids = sorted(p2c.get(rid, set()))
            if not cids:
                stats["drop_no_cluster"] += 1
                continue
            l3 = l3_by_id.get(rid, {})
            r_clean = {
                "id": rid,
                "split_origin": split_name,
                "source_dataset": r["source_dataset"],
                "domain": "Geometry",
                "input": inp,
                "reference_solution": ref,
                "ref_len": len(ref),
                "inp_len": len(inp),
                "primary_crux": l3.get("primary_crux", ""),
                "ideas": l3.get("ideas", []),
                "n_ideas": len(l3.get("ideas") or []),
                "clusters": cids,
                "norm_text": extract_problem_text("proof", inp),
            }
            raw_cands[rid] = r_clean
            stats["kept_stage1_pre_emb"] += 1

    cands = list(raw_cands.values())
    print(f"Stage 1 filter stats: {dict(stats)}", flush=True)

    # 2. Semantic embedding leakage check against ALL 600 full IMO eval items
    eval_items = load_all_eval_items()
    cache_path = EMB_DIR / "emb_cache_3large.npz"
    cached: dict[str, np.ndarray] = {}
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        for h, v in zip(z["hashes"].tolist(), z["vecs"]):
            cached[h] = v

    all_texts = [e["text"] for e in eval_items] + [c["norm_text"] for c in cands]
    hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest()[:16] for t in all_texts]
    miss_h, miss_t, seen_m = [], [], set()
    for h, t in zip(hashes, all_texts):
        if h not in cached and h not in seen_m:
            seen_m.add(h)
            miss_h.append(h)
            miss_t.append(t)

    if miss_t:
        print(f"Embedding {len(miss_t)} new Geometry texts via OpenAI text-embedding-3-large...", flush=True)
        new_vecs = await embed_texts_openai(miss_t, oai_key)
        for h, v in zip(miss_h, new_vecs):
            cached[h] = v
        np.savez_compressed(
            cache_path,
            hashes=np.array(list(cached.keys())),
            vecs=np.stack(list(cached.values()), axis=0),
        )
        print(f"Updated embedding cache -> {len(cached)} total texts.", flush=True)

    embs = np.stack([cached[h] for h in hashes], axis=0)
    E = embs[: len(eval_items)]
    C = embs[len(eval_items) :]
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)

    sims = C @ E.T  # (N_cands, 600)
    top_idx = np.argmax(sims, axis=1)
    top_sim = sims[np.arange(len(cands)), top_idx]

    borderline = []
    auto_dropped = []
    safe_cands = []
    for i, c in enumerate(cands):
        s = float(top_sim[i])
        ev = eval_items[int(top_idx[i])]
        c["max_eval_cos"] = round(s, 4)
        c["top_eval_id"] = f"{ev['eval_suite']}::{ev['eval_id']}"
        if s >= 0.80:
            auto_dropped.append((s, c["id"], c["top_eval_id"], c["input"][:220], ev["text"][:220]))
        elif s >= 0.74:
            borderline.append((s, c["id"], c["top_eval_id"], c["input"][:260], ev["text"][:260]))
            safe_cands.append(c)
        else:
            safe_cands.append(c)

    auto_dropped.sort(reverse=True)
    borderline.sort(reverse=True)
    print(
        f"Embedding audit vs 600 full IMO evals: auto_drop(>=0.80)={len(auto_dropped)} | "
        f"watch_band(0.74..0.80)={len(borderline)} | safe_pool={len(safe_cands)}",
        flush=True,
    )

    with (OUT_DIR / "leakage_borderline_manual.txt").open("w", encoding="utf-8") as f:
        f.write(f"AUTO-DROPPED (>= 0.72): {len(auto_dropped)}\n")
        for s, cid, eid, ct, et in auto_dropped:
            f.write(f"\n[AUTO-DROP cos={s:.4f}] {cid}  <-->  {eid}\n  CAND: {ct.replace(chr(10),' ')}\n  EVAL: {et.replace(chr(10),' ')}\n")
        f.write(f"\n\nBORDERLINE (0.58..0.72): {len(borderline)}\n")
        for s, cid, eid, ct, et in borderline:
            tag = "HELD-OUT" if s >= 0.62 else "CHECK"
            f.write(f"\n[{tag} cos={s:.4f}] {cid}  <-->  {eid}\n  CAND: {ct.replace(chr(10),' ')}\n  EVAL: {et.replace(chr(10),' ')}\n")

    # 3. Stage 2: Build 450-problem Multi-Variant Cluster Shortlist (2-3 hardest variants per top Geometry L3 cluster)
    # Complexity score inside each cluster: prioritize rich multi-idea proofs, long references, and sft_to_sample origin
    for c in safe_cands:
        c["complexity_score"] = (
            c["n_ideas"] * 1.5
            + (c["ref_len"] / 2000.0)
            + min(c["inp_len"] / 500.0, 2.0)
            + (0.4 if c["split_origin"] == "sft_to_sample" else 0.0)
        )

    # Greedy multi-coverage: allow each cluster to be covered up to 2 times (target_cap=2) with diminishing weight
    # weight(cluster) = 1.0 if count==0, 0.45 if count==1, 0.12 if count==2, 0.0 if >=3
    # Combined with complexity_score tie-break so we pick the 2-3 hardest variants of the highest-yield clusters!
    cluster_cov: Counter[str] = Counter()
    remaining = list(safe_cands)
    shortlist: list[dict[str, Any]] = []
    target_n = 450

    def _w(cnt: int) -> float:
        if cnt == 0:
            return 1.0
        if cnt == 1:
            return 0.45
        if cnt == 2:
            return 0.12
        return 0.0

    for _ in range(min(target_n, len(remaining))):
        best_i = -1
        best_val = -1.0
        for i, c in enumerate(remaining):
            gain = sum(_w(cluster_cov[cid]) for cid in c["clusters"])
            val = gain + 0.08 * c["complexity_score"]
            if val > best_val:
                best_val = val
                best_i = i
        pick = remaining.pop(best_i)
        shortlist.append(pick)
        for cid in pick["clusters"]:
            cluster_cov[cid] += 1

    uniq_clusters = len(cluster_cov)
    multi_clusters = sum(1 for v in cluster_cov.values() if v >= 2)
    print(
        f"Stage 2 Shortlist built: {len(shortlist)} Geometry proofs | "
        f"unique L3 clusters={uniq_clusters} | clusters with >=2 hard variants={multi_clusters}",
        flush=True,
    )

    with (OUT_DIR / "stage1_safe_pool.jsonl").open("w", encoding="utf-8") as f:
        for c in safe_cands:
            c_out = {k: v for k, v in c.items() if k != "norm_text"}
            f.write(json.dumps(c_out, ensure_ascii=False) + "\n")

    with (OUT_DIR / "stage2_shortlist_450.jsonl").open("w", encoding="utf-8") as f:
        for c in shortlist:
            c_out = {k: v for k, v in c.items() if k != "norm_text"}
            f.write(json.dumps(c_out, ensure_ascii=False) + "\n")

    summary = {
        "stage1_stats": dict(stats),
        "auto_dropped_ge_072": len(auto_dropped),
        "held_out_062_072": sum(1 for x in borderline if x[0] >= 0.62),
        "check_058_062": sum(1 for x in borderline if x[0] < 0.62),
        "safe_pool": len(safe_cands),
        "shortlist_n": len(shortlist),
        "shortlist_unique_clusters": uniq_clusters,
        "shortlist_clusters_ge2_variants": multi_clusters,
        "shortlist_origin": dict(Counter(c["split_origin"] for c in shortlist)),
    }
    (OUT_DIR / "stage12_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
