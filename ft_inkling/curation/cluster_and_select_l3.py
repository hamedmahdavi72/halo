#!/usr/bin/env python3
"""
Stage B + C + D: Atomic L3 Idea Embedding, Recursive ~10-Problem Technique Clustering,
Agentic Cluster Canonicalization, and Submodular Unique-Idea-Combination Selection
with Disjoint SFT / GRPO Splitting.

Usage:
  # Cluster & inspect ~10-problem L3 technique groups (with agentic naming + outlier check)
  uv run --with httpx --with numpy --with scikit-learn python3 -u scripts/curation/cluster_and_select_l3.py \
      --pool text_proofs --agentic --select-sft 2200 --select-grpo 0

  uv run --with httpx --with numpy --with scikit-learn python3 -u scripts/curation/cluster_and_select_l3.py \
      --pool lean --agentic --select-sft 2500 --select-grpo 1800

  uv run --with httpx --with numpy --with scikit-learn python3 -u scripts/curation/cluster_and_select_l3.py \
      --pool text_sa --agentic --select-sft 2200 --select-grpo 1800
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
EMBED_URL = "https://api.tokenfactory.nebius.com/v1/embeddings"
EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"
CHAT_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
JUDGE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

CANON_SYS = """You are an IMO gold medalist reviewing one candidate cluster of L3 mathematical technique descriptions that were grouped by embedding similarity.

Your job:
1. Give the cluster ONE crisp, specific, reusable canonical L3 technique name (6 to 18 words, variable-agnostic).
2. Identify any outlier indices (0-based) whose technique is genuinely DIFFERENT from the cluster's main technique (leave empty [] if all fit).
3. Set `is_trivial_or_degenerate: true` ONLY if the cluster represents elementary/routine school arithmetic, trivial zero-witness proofs, or degenerate boilerplate (NOT real contest/Olympiad math).

Return ONLY valid JSON:
{
  "canonical_name": "...",
  "outliers": [0, ...],
  "is_trivial_or_degenerate": false
}"""


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


async def fetch_embeddings(texts: list[str], api_key: str, batch_size: int = 96, concurrency: int = 14) -> np.ndarray:
    headers = {"Authorization": f"Bearer {api_key}"}
    sem = asyncio.Semaphore(concurrency)
    n = len(texts)
    batches = [(i, texts[i : i + batch_size]) for i in range(0, n, batch_size)]
    out: list[np.ndarray | None] = [None] * len(batches)
    t0 = time.time()
    done = 0

    async with httpx.AsyncClient(headers=headers, limits=httpx.Limits(max_connections=concurrency + 8)) as client:
        async def do_batch(bi: int, chunk: list[str]):
            nonlocal done
            clean = [(t[:600] if t and t.strip() else "empty") for t in chunk]
            payload = {"model": EMBED_MODEL, "input": clean}
            for att in range(6):
                try:
                    async with sem:
                        r = await client.post(EMBED_URL, json=payload, timeout=120.0)
                    if r.status_code == 200:
                        data = r.json()["data"]
                        data.sort(key=lambda x: x["index"])
                        arr = np.asarray([d["embedding"] for d in data], dtype=np.float32)
                        arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
                        out[bi] = arr.astype(np.float16)
                        done += len(chunk)
                        if (bi + 1) % 40 == 0 or done == n:
                            print(f"    [Embed L3 {done:6d}/{n}] {time.time()-t0:5.1f}s")
                        return
                    if r.status_code in (429, 500, 502, 503, 504):
                        await asyncio.sleep(min(25.0, 2.0 ** att))
                        continue
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:180]}")
                except Exception:
                    if att == 5:
                        raise
                    await asyncio.sleep(min(20.0, 1.8 ** att))

        await asyncio.gather(*(do_batch(bi, ch) for bi, (_, ch) in enumerate(batches)))

    return np.vstack([a for a in out if a is not None])


def recursive_spherical_cluster(
    embs_f32: np.ndarray,
    indices: np.ndarray,
    prob_ids: list[str],
    target_max_probs: int = 14,
    min_split_probs: int = 6,
    stop_cohesion: float = 0.89,
    seed: int = 42,
) -> list[np.ndarray]:
    """Recursively bisect normalized embeddings until each cluster holds ~8-14 unique problems."""
    uniq_probs = len({prob_ids[i] for i in indices})
    if uniq_probs <= target_max_probs or len(indices) <= min_split_probs:
        return [indices]

    sub = embs_f32[indices]
    centroid = sub.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 1e-9:
        cohesion = float((sub @ (centroid / norm)).mean())
        if cohesion >= stop_cohesion and uniq_probs <= target_max_probs * 2:
            return [indices]

    # Choose branching factor k so large blobs split fast without excessive recursion depth
    k = 2 if uniq_probs <= 60 else min(8, max(2, uniq_probs // 25))
    km = KMeans(n_clusters=k, n_init=3, max_iter=30, random_state=seed)
    labels = km.fit_predict(sub)

    leaves: list[np.ndarray] = []
    for c in range(k):
        child = indices[labels == c]
        if len(child) == 0:
            continue
        if len(child) == len(indices):
            # Degenerate identical vectors — stop splitting
            return [indices]
        leaves.extend(
            recursive_spherical_cluster(
                embs_f32,
                child,
                prob_ids,
                target_max_probs=target_max_probs,
                min_split_probs=min_split_probs,
                stop_cohesion=stop_cohesion,
                seed=seed + c + 1,
            )
        )
    return leaves


async def canonicalize_clusters_agentic(
    clusters: list[dict],
    api_key: str,
    ckpt_path: Path,
    concurrency: int = 36,
) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if ckpt_path.exists():
        for l in ckpt_path.open(encoding="utf-8"):
            l = l.strip()
            if l:
                rec = json.loads(l)
                if rec.get("ok"):
                    done[rec["cluster_id"]] = rec

    todo = [c for c in clusters if c["cluster_id"] not in done]
    print(f"[Agentic Cluster Canon] total={len(clusters)}, cached={len(done)}, todo={len(todo)}")
    if not todo:
        return done

    headers = {"Authorization": f"Bearer {api_key}"}
    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    q: asyncio.Queue[dict | None] = asyncio.Queue()
    for c in todo:
        q.put_nowait(c)
    for _ in range(concurrency):
        q.put_nowait(None)

    t0 = time.time()
    completed = 0

    async with httpx.AsyncClient(headers=headers, limits=httpx.Limits(max_connections=concurrency + 10)) as client:
        with ckpt_path.open("a", encoding="utf-8") as fh:
            async def worker():
                nonlocal completed
                while True:
                    c = await q.get()
                    if c is None:
                        return
                    ideas_sample = c["sample_ideas"][:18]
                    lines = "\n".join(f"{i}. {txt}" for i, txt in enumerate(ideas_sample))
                    user_msg = f"DOMAIN: {c['domain']}\nCLUSTER SIZE: {c['n_unique_problems']} problems\nIDEAS:\n{lines}"
                    payload = {
                        "model": JUDGE_MODEL,
                        "messages": [
                            {"role": "system", "content": CANON_SYS},
                            {"role": "user", "content": user_msg},
                        ],
                        "max_tokens": 256,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"thinking": False},
                    }
                    res = {
                        "cluster_id": c["cluster_id"],
                        "ok": False,
                        "canonical_name": ideas_sample[0][:100] if ideas_sample else c["cluster_id"],
                        "outliers": [],
                        "is_trivial_or_degenerate": False,
                    }
                    for att in range(4):
                        try:
                            async with sem:
                                r = await client.post(CHAT_URL, json=payload, timeout=60.0)
                            if r.status_code == 200:
                                txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
                                m = re.search(r"\{.*\}", txt, flags=re.S)
                                if m:
                                    obj = json.loads(m.group(0))
                                    res = {
                                        "cluster_id": c["cluster_id"],
                                        "ok": True,
                                        "canonical_name": str(obj.get("canonical_name") or res["canonical_name"]).strip()[:140],
                                        "outliers": [int(x) for x in (obj.get("outliers") or []) if isinstance(x, int)],
                                        "is_trivial_or_degenerate": bool(obj.get("is_trivial_or_degenerate", False)),
                                    }
                                    break
                            if r.status_code in (429, 500, 502, 503, 504):
                                await asyncio.sleep(min(15.0, 1.8 ** att))
                        except Exception:
                            await asyncio.sleep(min(12.0, 1.6 ** att))

                    async with write_lock:
                        done[c["cluster_id"]] = res
                        fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                        completed += 1
                        if completed % 100 == 0 or completed == len(todo):
                            fh.flush()
                            print(f"  [Canon {completed:4d}/{len(todo)}] {time.time()-t0:5.1f}s")

            await asyncio.gather(*(worker() for _ in range(concurrency)))

    return done


def submodular_select(
    candidates: list[dict],
    prob_techs: dict[str, list[str]],
    prob_primary: dict[str, str],
    trivial_clusters: set[str],
    n_select: int,
    max_per_primary: int = 3,
    pair_weight: float = 0.6,
    richness_fn=None,
    exclude_ids: set[str] | None = None,
) -> list[dict]:
    """Greedy submodular selector maximizing unique L3 techniques & technique-pair combinations."""
    if n_select <= 0:
        return []
    excl = exclude_ids or set()
    pool = [
        r for r in candidates
        if r["id"] not in excl
        and r["id"] in prob_techs
        and prob_primary.get(r["id"]) not in trivial_clusters
    ]
    if not pool:
        return []

    tech_cnt: Counter = Counter()
    pair_cnt: Counter = Counter()
    prim_cnt: Counter = Counter()
    selected: list[dict] = []
    chosen_ids: set[str] = set()

    # Precompute pairs & richness bonus
    pairs_map: dict[str, list[tuple[str, str]]] = {}
    rich_map: dict[str, float] = {}
    for r in pool:
        rid = r["id"]
        ts = sorted(set(t for t in prob_techs[rid] if t not in trivial_clusters))
        pairs_map[rid] = [(ts[i], ts[j]) for i in range(len(ts)) for j in range(i + 1, len(ts))]
        rich_map[rid] = float(richness_fn(r)) if richness_fn else 0.0

    # Fast lazy-like greedy over pool (N <= 15k, n_select <= 3k -> ~3s in Python via periodic cap!)
    # Optimize with priority bucket: each step evaluate marginal gain cleanly
    # Actually for 13k x 2.5k, plain loop is ~32M ops (~8s); use inverted index to update scores incrementally!
    scores: dict[str, float] = {}
    tech_to_rids: dict[str, list[str]] = defaultdict(list)
    pair_to_rids: dict[tuple[str, str], list[str]] = defaultdict(list)

    def calc_score(rid: str) -> float:
        ts = [t for t in prob_techs[rid] if t not in trivial_clusters]
        s = sum(1.0 / math.sqrt(1.0 + tech_cnt[t]) for t in set(ts))
        s += pair_weight * sum(1.0 / (1.0 + pair_cnt[p]) for p in pairs_map[rid])
        s += rich_map[rid]
        return s

    row_by_id = {r["id"]: r for r in pool}
    for r in pool:
        rid = r["id"]
        for t in set(prob_techs[rid]):
            if t not in trivial_clusters:
                tech_to_rids[t].append(rid)
        for p in pairs_map[rid]:
            pair_to_rids[p].append(rid)
        scores[rid] = calc_score(rid)

    import heapq
    heap = [(-scores[rid], rid) for rid in scores]
    heapq.heapify(heap)

    while len(selected) < n_select and heap:
        neg_s, rid = heapq.heappop(heap)
        if rid in chosen_ids:
            continue
        prim = prob_primary.get(rid, "")
        if prim and prim_cnt[prim] >= max_per_primary:
            continue
        # Lazy CELF recompute check
        true_s = calc_score(rid)
        if heap and -true_s > heap[0][0] + 1e-9:
            heapq.heappush(heap, (-true_s, rid))
            continue
        chosen_ids.add(rid)
        selected.append(row_by_id[rid])
        if prim:
            prim_cnt[prim] += 1
        for t in set(prob_techs[rid]):
            if t not in trivial_clusters:
                tech_cnt[t] += 1
        for p in pairs_map[rid]:
            pair_cnt[p] += 1

    return selected


def parse_domain_quotas(total_n: int, spec: str | None) -> dict[str, int]:
    doms = ["Algebra", "Number Theory", "Combinatorics", "Geometry"]
    if total_n <= 0:
        return {d: 0 for d in doms}
    if not spec:
        base = total_n // 4
        rem = total_n - base * 4
        return {d: base + (1 if i < rem else 0) for i, d in enumerate(doms)}
    parts = [int(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise ValueError("Quota spec must have 4 comma-separated ints: Alg,NT,Comb,Geom")
    return dict(zip(doms, parts))


def select_per_domain(
    candidates: list[dict],
    l3_map: dict[str, dict],
    prob_techs: dict[str, list[str]],
    prob_primary: dict[str, str],
    trivial_clusters: set[str],
    quotas: dict[str, int],
    max_per_primary: int = 3,
    pair_weight: float = 0.6,
    richness_fn=None,
    exclude_ids: set[str] | None = None,
) -> list[dict]:
    """Run submodular unique-idea-combination selection STRICTLY SEPARATELY per Olympiad topic."""
    doms = ["Algebra", "Number Theory", "Combinatorics", "Geometry"]
    excl = set(exclude_ids or set())
    selected: list[dict] = []
    shortfall = 0

    for d in doms:
        q = quotas.get(d, 0)
        if q <= 0:
            continue
        dom_cands = [r for r in candidates if l3_map[r["id"]]["domain"] == d]
        got = submodular_select(
            candidates=dom_cands,
            prob_techs=prob_techs,
            prob_primary=prob_primary,
            trivial_clusters=trivial_clusters,
            n_select=q,
            max_per_primary=max_per_primary,
            pair_weight=pair_weight,
            richness_fn=richness_fn,
            exclude_ids=excl,
        )
        # If max_per_primary cap left a domain slightly under quota, relax cap on that domain only
        if len(got) < q and len(dom_cands) > len(got):
            got_ids = {r["id"] for r in got}
            extra = submodular_select(
                candidates=dom_cands,
                prob_techs=prob_techs,
                prob_primary=prob_primary,
                trivial_clusters=trivial_clusters,
                n_select=q - len(got),
                max_per_primary=8,
                pair_weight=pair_weight,
                richness_fn=richness_fn,
                exclude_ids=excl | got_ids,
            )
            got.extend(extra)
        selected.extend(got)
        excl.update(r["id"] for r in got)
        shortfall += max(0, q - len(got))

    # Redistribute any unavoidable shortfall evenly across domains that still have spare capacity
    if shortfall > 0:
        for d in doms:
            if shortfall <= 0:
                break
            dom_cands = [r for r in candidates if l3_map[r["id"]]["domain"] == d and r["id"] not in excl]
            if not dom_cands:
                continue
            extra = submodular_select(
                candidates=dom_cands,
                prob_techs=prob_techs,
                prob_primary=prob_primary,
                trivial_clusters=trivial_clusters,
                n_select=shortfall,
                max_per_primary=max_per_primary + 2,
                pair_weight=pair_weight,
                richness_fn=richness_fn,
                exclude_ids=excl,
            )
            selected.extend(extra)
            excl.update(r["id"] for r in extra)
            shortfall -= len(extra)

    return selected


def main():
    ap = argparse.ArgumentParser(description="Cluster L3 ideas into ~10-problem groups & select disjoint SFT/GRPO pools")
    ap.add_argument("--pool", choices=["text_proofs", "lean", "text_sa"], required=True)
    ap.add_argument("--target-max-probs", type=int, default=14)
    ap.add_argument("--agentic", action="store_true")
    ap.add_argument("--select-sft", type=int, default=0)
    ap.add_argument("--select-grpo", type=int, default=0)
    ap.add_argument("--sft-quotas", default="", help="Optional Alg,NT,Comb,Geom exact counts (default: equal 25/25/25/25)")
    ap.add_argument("--grpo-quotas", default="", help="Optional Alg,NT,Comb,Geom exact counts (default: equal 25/25/25/25)")
    args = ap.parse_args()

    env = load_env()
    api_key = env["NEBIUS_TOKEN_FACTORY"]
    l3_dir = ROOT / "data" / "curation" / "l3_ideas"
    out_dir = ROOT / "data" / "curation" / f"clusters_{args.pool}"
    out_dir.mkdir(parents=True, exist_ok=True)

    pool_paths = {
        "text_proofs": (
            ROOT / "data" / "clean_pool" / "text_full" / "text_proofs_with_refs.jsonl",
            l3_dir / "text_proofs_l3.jsonl",
        ),
        "lean": (
            ROOT / "data" / "clean_pool" / "lean_full" / "lean427_dedup_with_refs.jsonl",
            l3_dir / "lean427_l3.jsonl",
        ),
        "text_sa": (
            ROOT / "data" / "clean_pool" / "text_full" / "text_sa_verified_hard_dedup.jsonl",
            l3_dir / "text_sa_l3.jsonl",
        ),
    }
    data_path, l3_path = pool_paths[args.pool]
    rows = [json.loads(l) for l in data_path.open(encoding="utf-8") if l.strip()]
    l3_map: dict[str, dict] = {}
    for l in l3_path.open(encoding="utf-8"):
        if l.strip():
            rec = json.loads(l)
            if rec.get("ok"):
                l3_map[rec["id"]] = rec

    rows = [r for r in rows if r["id"] in l3_map]
    # For Lean, drop statements flagged as mathematically suspect formalizations (no ref proof)
    n_suspect = 0
    if args.pool == "lean":
        clean_rows = []
        for r in rows:
            if l3_map[r["id"]].get("formalization_suspect"):
                n_suspect += 1
            else:
                clean_rows.append(r)
        rows = clean_rows

    print(f"[Cluster {args.pool}] loaded={len(rows)} rows with L3 ideas (lean_suspect_dropped={n_suspect})")

    # Flatten atomic L3 idea occurrences: (prob_id, domain, idea_idx, idea_text)
    occ_prob_ids: list[str] = []
    occ_domains: list[str] = []
    occ_is_prim: list[bool] = []
    occ_texts: list[str] = []
    for r in rows:
        l3 = l3_map[r["id"]]
        dom = l3["domain"]
        for i, txt in enumerate(l3["ideas"]):
            occ_prob_ids.append(r["id"])
            occ_domains.append(dom)
            occ_is_prim.append(i == 0)
            occ_texts.append(txt)

    # Deduplicate exact idea strings for embedding, then map back
    uniq_texts = list(dict.fromkeys(occ_texts))
    text_to_uidx = {t: i for i, t in enumerate(uniq_texts)}
    sha_key = hashlib.sha256("\n".join(uniq_texts).encode("utf-8")).hexdigest()[:16]
    emb_cache = out_dir / "l3_idea_embs.npz"
    uniq_embs = None
    if emb_cache.exists():
        z = np.load(emb_cache, allow_pickle=True)
        if str(z.get("sha_key", "")) == sha_key:
            uniq_embs = z["embs"]
            print(f"  Loaded cached L3 embeddings {uniq_embs.shape}")
    if uniq_embs is None:
        print(f"  Embedding {len(uniq_texts)} unique atomic L3 ideas ({len(occ_texts)} total occurrences)...")
        uniq_embs = asyncio.run(fetch_embeddings(uniq_texts, api_key))
        np.savez_compressed(emb_cache, sha_key=sha_key, embs=uniq_embs)

    occ_uidx = np.array([text_to_uidx[t] for t in occ_texts], dtype=np.int32)
    occ_embs = uniq_embs[occ_uidx].astype(np.float32)

    # Cluster within each domain into ~8-14 problem technique groups!
    clusters: list[dict] = []
    prob_techs: dict[str, list[str]] = defaultdict(list)
    prob_primary: dict[str, str] = {}

    for dom in ["Algebra", "Number Theory", "Combinatorics", "Geometry"]:
        d_indices = np.array([i for i, d in enumerate(occ_domains) if d == dom], dtype=np.int32)
        if len(d_indices) == 0:
            continue
        leaves = recursive_spherical_cluster(
            occ_embs,
            d_indices,
            occ_prob_ids,
            target_max_probs=args.target_max_probs,
            min_split_probs=6,
            stop_cohesion=0.89,
            seed=42,
        )
        dom_tag = dom[:4].upper().replace(" ", "")
        for ci, leaf in enumerate(leaves):
            cid = f"{dom_tag}_{ci:04d}"
            leaf_embs = occ_embs[leaf]
            cent = leaf_embs.mean(axis=0)
            cent /= max(float(np.linalg.norm(cent)), 1e-9)
            sims = leaf_embs @ cent
            order = np.argsort(-sims)
            ordered_leaf = leaf[order]
            uniq_p = list(dict.fromkeys(occ_prob_ids[i] for i in ordered_leaf))
            sample_ideas = [occ_texts[i] for i in ordered_leaf[:20]]
            clusters.append({
                "cluster_id": cid,
                "domain": dom,
                "n_occurrences": int(len(leaf)),
                "n_unique_problems": len(uniq_p),
                "cohesion": round(float(sims.mean()), 4),
                "problem_ids": uniq_p,
                "sample_ideas": sample_ideas,
                "member_occ_indices": [int(i) for i in ordered_leaf],
            })
            for idx in leaf:
                pid = occ_prob_ids[idx]
                prob_techs[pid].append(cid)
                if occ_is_prim[idx]:
                    prob_primary[pid] = cid

    sizes = [c["n_unique_problems"] for c in clusters]
    print(
        f"  Built {len(clusters)} atomic L3 clusters | median_size={np.median(sizes):.1f}, "
        f"mean={np.mean(sizes):.1f}, p10={np.percentile(sizes,10):.0f}, p90={np.percentile(sizes,90):.0f}"
    )

    # Stage C: Optional Agentic Canonicalization + Outlier Ejection
    trivial_clusters: set[str] = set()
    if args.agentic:
        canon_map = asyncio.run(
            canonicalize_clusters_agentic(clusters, api_key, out_dir / "cluster_canon_ckpt.jsonl")
        )
        ejected_occ = 0
        for c in clusters:
            cm = canon_map.get(c["cluster_id"], {})
            c["canonical_name"] = cm.get("canonical_name", c["sample_ideas"][0][:100])
            c["is_trivial_or_degenerate"] = bool(cm.get("is_trivial_or_degenerate", False))
            if c["is_trivial_or_degenerate"]:
                trivial_clusters.add(c["cluster_id"])
            out_idxs = set(cm.get("outliers") or [])
            if out_idxs:
                for oi in out_idxs:
                    if 0 <= oi < len(c["member_occ_indices"]):
                        occ_i = c["member_occ_indices"][oi]
                        pid = occ_prob_ids[occ_i]
                        if c["cluster_id"] in prob_techs[pid]:
                            prob_techs[pid].remove(c["cluster_id"])
                            ejected_occ += 1
        print(f"  Agentic canon done: trivial_clusters={len(trivial_clusters)}, outliers_ejected={ejected_occ}")
    else:
        for c in clusters:
            c["canonical_name"] = c["sample_ideas"][0][:100]
            c["is_trivial_or_degenerate"] = False

    # Save clusters summary (without huge member_occ_indices)
    save_clusters = [{k: v for k, v in c.items() if k != "member_occ_indices"} for c in clusters]
    (out_dir / "clusters.json").write_text(json.dumps(save_clusters, indent=2), encoding="utf-8")

    # Print 2 crisp ~10-problem sample clusters per domain
    print("\n=== SAMPLE ~10-PROBLEM L3 TECHNIQUE CLUSTERS ===")
    for dom in ["Algebra", "Number Theory", "Combinatorics", "Geometry"]:
        good = [
            c for c in save_clusters
            if c["domain"] == dom and not c["is_trivial_or_degenerate"] and 8 <= c["n_unique_problems"] <= 15
        ]
        good.sort(key=lambda x: -x["cohesion"])
        for c in good[:2]:
            print(f"\n[{dom} | {c['cluster_id']} | n={c['n_unique_problems']} | coh={c['cohesion']}] {c['canonical_name']}")
            for s in c["sample_ideas"][:4]:
                print(f"   - {s}")

    # Stage D: Submodular Unique-Idea-Combination Selection + Disjoint SFT / GRPO Split
    def richness(r: dict) -> float:
        bonus = 0.0
        if args.pool == "lean":
            lf = r.get("lean_features") or {}
            if lf.get("ref_have_count", 0) >= 3:
                bonus += 0.18
            if lf.get("ref_proof_lines", 0) >= 20:
                bonus += 0.12
            if r.get("source_dataset") == "formalmath_all":
                bonus += 0.15
        else:
            # Prefer clean multi-idea Olympiad problems
            n_ideas = len(l3_map[r["id"]]["ideas"])
            bonus += 0.08 * min(n_ideas, 4)
            if r.get("source_dataset") in ("omni_math", "nemotron_proofs_v3"):
                bonus += 0.08
        return bonus

    sft_quotas = parse_domain_quotas(args.select_sft, args.sft_quotas or None)
    grpo_quotas = parse_domain_quotas(args.select_grpo, args.grpo_quotas or None)

    if args.pool == "lean" and args.select_grpo > 0:
        # Select certified-provable Lean GRPO FIRST so scarce proved Combinatorics/Geometry
        # rows are preserved for GRPO, while SFT draws freely from all 4 sources (incl. formalmath/numina_lean)!
        grpo_cands = [r for r in rows if (r.get("reference_proof") or "").strip()]
        grpo_rows = select_per_domain(
            candidates=grpo_cands,
            l3_map=l3_map,
            prob_techs=prob_techs,
            prob_primary=prob_primary,
            trivial_clusters=trivial_clusters,
            quotas=grpo_quotas,
            max_per_primary=2,
            pair_weight=0.6,
            richness_fn=richness,
        )
        grpo_ids = {r["id"] for r in grpo_rows}
        sft_rows = select_per_domain(
            candidates=rows,
            l3_map=l3_map,
            prob_techs=prob_techs,
            prob_primary=prob_primary,
            trivial_clusters=trivial_clusters,
            quotas=sft_quotas,
            max_per_primary=3,
            pair_weight=0.6,
            richness_fn=richness,
            exclude_ids=grpo_ids,
        )
        sft_ids = {r["id"] for r in sft_rows}
    else:
        sft_rows = select_per_domain(
            candidates=rows,
            l3_map=l3_map,
            prob_techs=prob_techs,
            prob_primary=prob_primary,
            trivial_clusters=trivial_clusters,
            quotas=sft_quotas,
            max_per_primary=3,
            pair_weight=0.6,
            richness_fn=richness,
        )
        sft_ids = {r["id"] for r in sft_rows}
        grpo_rows = select_per_domain(
            candidates=rows,
            l3_map=l3_map,
            prob_techs=prob_techs,
            prob_primary=prob_primary,
            trivial_clusters=trivial_clusters,
            quotas=grpo_quotas,
            max_per_primary=2,
            pair_weight=0.6,
            richness_fn=richness,
            exclude_ids=sft_ids,
        )

    def write_sel(sel: list[dict], path: Path):
        with path.open("w", encoding="utf-8") as fh:
            for r in sel:
                rid = r["id"]
                fh.write(json.dumps({
                    **r,
                    "l3": l3_map[rid],
                    "l3_cluster_ids": sorted(set(prob_techs[rid])),
                    "l3_primary_cluster": prob_primary.get(rid),
                }, ensure_ascii=False) + "\n")

    if sft_rows:
        write_sel(sft_rows, out_dir / "selected_sft.jsonl")
    if grpo_rows:
        write_sel(grpo_rows, out_dir / "selected_grpo.jsonl")

    sft_techs = {t for r in sft_rows for t in prob_techs[r["id"]] if t not in trivial_clusters}
    grpo_techs = {t for r in grpo_rows for t in prob_techs[r["id"]] if t not in trivial_clusters}
    non_triv_total = len(clusters) - len(trivial_clusters)

    summary = {
        "pool": args.pool,
        "n_input": len(rows),
        "n_suspect_lean_dropped": n_suspect,
        "n_clusters_total": len(clusters),
        "n_trivial_clusters": len(trivial_clusters),
        "n_valid_clusters": non_triv_total,
        "median_cluster_probs": round(float(np.median(sizes)), 1),
        "mean_cluster_probs": round(float(np.mean(sizes)), 1),
        "sft_selected": len(sft_rows),
        "sft_unique_clusters_covered": len(sft_techs),
        "sft_domain_dist": dict(Counter(l3_map[r["id"]]["domain"] for r in sft_rows)),
        "sft_source_dist": dict(Counter(r.get("source_dataset") for r in sft_rows)),
        "grpo_selected": len(grpo_rows),
        "grpo_unique_clusters_covered": len(grpo_techs),
        "grpo_domain_dist": dict(Counter(l3_map[r["id"]]["domain"] for r in grpo_rows)),
        "grpo_source_dist": dict(Counter(r.get("source_dataset") for r in grpo_rows)),
        "sft_grpo_overlap": len(sft_ids & {r["id"] for r in grpo_rows}),
    }
    (out_dir / "selection_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== L3 CLUSTERING & SELECTION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
