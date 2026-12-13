#!/usr/bin/env python3
"""
Joint Per-Topic L3 Technique Clustering of Text Proofs (13,154) + Verified Hard Short-Answer (12,422).

Reuses cached Qwen3-Embedding-8B problem embeddings and L3 idea embeddings from disk ($0 API cost!):
  1. Cross-pool semantic dedup (cos >= 0.94) between Short-Answer and Text Proofs so the exact same
     problem NEVER leaks between SFT (proofs) and RL (short-answer).
  2. Joint per-topic recursive spherical clustering (Algebra / Number Theory / Combinatorics / Geometry)
     into ~10-15 problem L3 technique clusters.
  3. Reports exact Mixed (Proof + SA) vs. Proof-Only vs. SA-Only cluster breakdown and prints real
     paired Proof <-> Short-Answer clusters across all 4 Olympiad topics.

Usage:
  uv run --with numpy --with scikit-learn python3 -u scripts/curation/joint_text_l3_cluster.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.curation.cluster_and_select_l3 import recursive_spherical_cluster


def load_cached_idea_embs(data_path: Path, l3_path: Path, emb_cache_path: Path) -> tuple[list[dict], dict[str, dict], dict[str, np.ndarray]]:
    """Reconstruct exact {idea_text: f16_embedding} map from cached cluster_and_select_l3 .npz!"""
    rows = [json.loads(l) for l in data_path.open(encoding="utf-8") if l.strip()]
    l3_map: dict[str, dict] = {}
    for l in l3_path.open(encoding="utf-8"):
        if l.strip():
            rec = json.loads(l)
            if rec.get("ok"):
                l3_map[rec["id"]] = rec
    rows = [r for r in rows if r["id"] in l3_map]

    occ_texts: list[str] = []
    for r in rows:
        for txt in l3_map[r["id"]]["ideas"]:
            occ_texts.append(txt)
    uniq_texts = list(dict.fromkeys(occ_texts))

    z = np.load(emb_cache_path, allow_pickle=True)
    embs = z["embs"]
    assert len(uniq_texts) == embs.shape[0], f"Mismatch {len(uniq_texts)} vs {embs.shape[0]} in {emb_cache_path}"
    emb_map = {t: embs[i] for i, t in enumerate(uniq_texts)}
    return rows, l3_map, emb_map


def main():
    t0 = time.time()
    # 1. Load both pools + their cached L3 idea embeddings ($0!)
    proof_rows, proof_l3, proof_emb_map = load_cached_idea_embs(
        ROOT / "data/clean_pool/text_full/text_proofs_with_refs.jsonl",
        ROOT / "data/curation/l3_ideas/text_proofs_l3.jsonl",
        ROOT / "data/curation/clusters_text_proofs/l3_idea_embs.npz",
    )
    sa_rows, sa_l3, sa_emb_map = load_cached_idea_embs(
        ROOT / "data/clean_pool/text_full/text_sa_verified_hard_dedup.jsonl",
        ROOT / "data/curation/l3_ideas/text_sa_l3.jsonl",
        ROOT / "data/curation/clusters_text_sa/l3_idea_embs.npz",
    )
    print(f"[Joint L3] Loaded {len(proof_rows)} proofs + {len(sa_rows)} verified short-answer ({time.time()-t0:.1f}s)")

    # 2. Cross-pool problem-level dedup (cos >= 0.94) using saved problem embeddings ($0!)
    zp = np.load(ROOT / "data/clean_pool/text_full/text_proofs_dedup_embs.npz", allow_pickle=True)
    zs = np.load(ROOT / "data/clean_pool/text_full/text_sa_verified_hard_dedup_embs.npz", allow_pickle=True)
    p_embs = zp["embs"].astype(np.float32)
    p_ids = [str(x) for x in zp["ids"]]
    s_embs = zs["embs"].astype(np.float32)
    s_ids = [str(x) for x in zs["ids"]]

    cross_dups = []
    drop_proof_ids: set[str] = set()
    # Keep the verifiable Short-Answer version when the exact same problem appears in both!
    for i0 in range(0, len(s_ids), 1024):
        i1 = min(len(s_ids), i0 + 1024)
        sims = s_embs[i0:i1] @ p_embs.T
        best_j = np.argmax(sims, axis=1)
        best_v = sims[np.arange(i1 - i0), best_j]
        for li in range(i1 - i0):
            sc = float(best_v[li])
            if sc >= 0.94:
                pid = p_ids[int(best_j[li])]
                sid = s_ids[i0 + li]
                drop_proof_ids.add(pid)
                cross_dups.append({"sa_id": sid, "proof_id": pid, "cos": round(sc, 4)})

    proof_rows_clean = [r for r in proof_rows if r["id"] not in drop_proof_ids]
    print(f"[Cross-Dedup cos>=0.94] Found {len(cross_dups)} SA<->Proof pairs -> dropped {len(drop_proof_ids)} overlapping proofs (kept verifiable SA); joint total={len(proof_rows_clean) + len(sa_rows)}")

    # Print 3 sample cross-dups to verify precision
    p_by_id = {r["id"]: r for r in proof_rows}
    s_by_id = {r["id"]: r for r in sa_rows}
    for d in sorted(cross_dups, key=lambda x: x["cos"])[:3]:
        print(f"  [CrossDup cos={d['cos']}]")
        print(f"    SA:    {s_by_id[d['sa_id']]['input']['problem'][:95]!r}")
        print(f"    PROOF: {p_by_id[d['proof_id']]['input']['problem'][:95]!r}")

    # 3. Combine idea embeddings + occurrences
    idea_emb_map = {**proof_emb_map, **sa_emb_map}
    joint_l3 = {**proof_l3, **sa_l3}
    joint_rows = []
    for r in proof_rows_clean:
        joint_rows.append({**r, "pool_kind": "proof"})
    for r in sa_rows:
        joint_rows.append({**r, "pool_kind": "short_answer"})
    kind_by_id = {r["id"]: r["pool_kind"] for r in joint_rows}

    occ_prob_ids: list[str] = []
    occ_domains: list[str] = []
    occ_is_prim: list[bool] = []
    occ_texts: list[str] = []
    occ_vecs: list[np.ndarray] = []

    for r in joint_rows:
        rid = r["id"]
        l3 = joint_l3[rid]
        dom = l3["domain"]
        for i, txt in enumerate(l3["ideas"]):
            vec = idea_emb_map.get(txt)
            if vec is None:
                continue
            occ_prob_ids.append(rid)
            occ_domains.append(dom)
            occ_is_prim.append(i == 0)
            occ_texts.append(txt)
            occ_vecs.append(vec)

    occ_embs = np.vstack(occ_vecs).astype(np.float32)
    print(f"[Joint L3] Stacked {occ_embs.shape[0]} atomic L3 idea occurrences across {len(joint_rows)} problems")

    # 4. Per-topic recursive spherical clustering (target ~10-16 problems/cluster!)
    out_dir = ROOT / "data/curation/clusters_text_joint"
    out_dir.mkdir(parents=True, exist_ok=True)

    clusters: list[dict] = []
    for dom in ["Algebra", "Number Theory", "Combinatorics", "Geometry"]:
        d_indices = np.array([i for i, d in enumerate(occ_domains) if d == dom], dtype=np.int32)
        leaves = recursive_spherical_cluster(
            occ_embs,
            d_indices,
            occ_prob_ids,
            target_max_probs=16,
            min_split_probs=6,
            stop_cohesion=0.89,
            seed=42,
        )
        dom_tag = dom[:4].upper().replace(" ", "")
        for ci, leaf in enumerate(leaves):
            cid = f"J_{dom_tag}_{ci:04d}"
            leaf_embs = occ_embs[leaf]
            cent = leaf_embs.mean(axis=0)
            cent /= max(float(np.linalg.norm(cent)), 1e-9)
            sims = leaf_embs @ cent
            order = np.argsort(-sims)
            ordered_leaf = leaf[order]
            uniq_p = list(dict.fromkeys(occ_prob_ids[i] for i in ordered_leaf))
            proof_pids = [pid for pid in uniq_p if kind_by_id[pid] == "proof"]
            sa_pids = [pid for pid in uniq_p if kind_by_id[pid] == "short_answer"]
            if proof_pids and sa_pids:
                mix_type = "mixed"
            elif proof_pids:
                mix_type = "proof_only"
            else:
                mix_type = "sa_only"

            sample_proof_ideas = [occ_texts[i] for i in ordered_leaf if kind_by_id[occ_prob_ids[i]] == "proof"][:5]
            sample_sa_ideas = [occ_texts[i] for i in ordered_leaf if kind_by_id[occ_prob_ids[i]] == "short_answer"][:5]

            clusters.append({
                "cluster_id": cid,
                "domain": dom,
                "mix_type": mix_type,
                "n_unique_problems": len(uniq_p),
                "n_proofs": len(proof_pids),
                "n_sa": len(sa_pids),
                "cohesion": round(float(sims.mean()), 4),
                "proof_ids": proof_pids,
                "sa_ids": sa_pids,
                "sample_ideas": [occ_texts[i] for i in ordered_leaf[:12]],
                "sample_proof_ideas": sample_proof_ideas,
                "sample_sa_ideas": sample_sa_ideas,
            })

    (out_dir / "joint_clusters.json").write_text(json.dumps(clusters, indent=2), encoding="utf-8")
    (out_dir / "cross_dups_dropped.json").write_text(json.dumps(cross_dups, indent=2), encoding="utf-8")

    # 5. Compute comprehensive Mixed vs Proof-Only vs SA-Only stats!
    sizes = [c["n_unique_problems"] for c in clusters]
    cohs = [c["cohesion"] for c in clusters]
    mix_counts = Counter(c["mix_type"] for c in clusters)

    # Problem-level coverage in Mixed clusters (how many unique proofs & SAs participate in >=1 Mixed cluster!)
    proofs_in_mixed = {pid for c in clusters if c["mix_type"] == "mixed" for pid in c["proof_ids"]}
    sas_in_mixed = {pid for c in clusters if c["mix_type"] == "mixed" for pid in c["sa_ids"]}
    proofs_in_strong_mixed = {pid for c in clusters if c["n_proofs"] >= 2 and c["n_sa"] >= 2 for pid in c["proof_ids"]}
    sas_in_strong_mixed = {pid for c in clusters if c["n_proofs"] >= 2 and c["n_sa"] >= 2 for pid in c["sa_ids"]}
    n_strong_mixed = sum(1 for c in clusters if c["n_proofs"] >= 2 and c["n_sa"] >= 2)

    print(f"\n================ JOINT TEXT L3 CLUSTERS ({len(clusters)} total, {time.time()-t0:.1f}s) ================")
    print(f"  Joint Problems: {len(joint_rows)} ({len(proof_rows_clean)} proofs + {len(sa_rows)} verified SA; {len(drop_proof_ids)} cross-dups removed)")
    print(f"  Cluster Sizes:  min={min(sizes)} p10={np.percentile(sizes,10):.0f} p25={np.percentile(sizes,25):.0f} med={np.median(sizes):.1f} p75={np.percentile(sizes,75):.0f} p90={np.percentile(sizes,90):.0f} max={max(sizes)}")
    print(f"  Cohesion:       p10={np.percentile(cohs,10):.3f} med={np.median(cohs):.3f} p90={np.percentile(cohs,90):.3f}")
    print(f"  Cluster Mix:    MIXED={mix_counts['mixed']} ({100*mix_counts['mixed']/len(clusters):.1f}%) [strong >=2P & >=2SA: {n_strong_mixed}] | PROOF_ONLY={mix_counts['proof_only']} ({100*mix_counts['proof_only']/len(clusters):.1f}%) | SA_ONLY={mix_counts['sa_only']} ({100*mix_counts['sa_only']/len(clusters):.1f}%)")
    print(f"  Problems in >=1 Mixed cluster:        {len(proofs_in_mixed)}/{len(proof_rows_clean)} proofs ({100*len(proofs_in_mixed)/len(proof_rows_clean):.1f}%) | {len(sas_in_mixed)}/{len(sa_rows)} SA ({100*len(sas_in_mixed)/len(sa_rows):.1f}%)")
    print(f"  Problems in >=1 Strong-Mixed (>=2/2): {len(proofs_in_strong_mixed)}/{len(proof_rows_clean)} proofs ({100*len(proofs_in_strong_mixed)/len(proof_rows_clean):.1f}%) | {len(sas_in_strong_mixed)}/{len(sa_rows)} SA ({100*len(sas_in_strong_mixed)/len(sa_rows):.1f}%)")

    per_dom = {}
    print("\n  Per-Topic Breakdown:")
    for dom in ["Algebra", "Number Theory", "Combinatorics", "Geometry"]:
        sub = [c for c in clusters if c["domain"] == dom]
        mc = Counter(c["mix_type"] for c in sub)
        sm = sum(1 for c in sub if c["n_proofs"] >= 2 and c["n_sa"] >= 2)
        ss = [c["n_unique_problems"] for c in sub]
        cc = [c["cohesion"] for c in sub]
        dp = len({pid for c in sub for pid in c["proof_ids"]})
        ds = len({pid for c in sub for pid in c["sa_ids"]})
        print(
            f"    {dom:14s}: {len(sub):4d} clusters (med={np.median(ss):4.1f}, coh={np.median(cc):.3f}) | "
            f"MIXED={mc['mixed']:4d} ({100*mc['mixed']/len(sub):4.1f}%, >=2/2:{sm:4d}) | "
            f"PROOF_ONLY={mc['proof_only']:4d} | SA_ONLY={mc['sa_only']:4d} | probs={dp}P+{ds}SA"
        )
        per_dom[dom] = {
            "n_clusters": len(sub),
            "median_size": round(float(np.median(ss)), 1),
            "median_cohesion": round(float(np.median(cc)), 3),
            "mixed": mc["mixed"],
            "strong_mixed_2_2": sm,
            "proof_only": mc["proof_only"],
            "sa_only": mc["sa_only"],
            "n_proofs": dp,
            "n_sa": ds,
        }

    print("\n=== SAMPLE PAIRED MIXED CLUSTERS (Proof -> SFT | Short-Answer -> RL) ===")
    for dom in ["Algebra", "Number Theory", "Combinatorics", "Geometry"]:
        good = [c for c in clusters if c["domain"] == dom and c["n_proofs"] >= 3 and c["n_sa"] >= 3 and c["n_unique_problems"] <= 16]
        good.sort(key=lambda x: -x["cohesion"])
        if good:
            c = good[0]
            print(f"\n[{dom} | {c['cluster_id']} | n={c['n_unique_problems']} ({c['n_proofs']}P + {c['n_sa']}SA) | coh={c['cohesion']}]")
            print(f"  PROOF (SFT): {c['sample_proof_ideas'][0]}")
            if len(c["sample_proof_ideas"]) > 1:
                print(f"  PROOF (SFT): {c['sample_proof_ideas'][1]}")
            print(f"  SA    (RL):  {c['sample_sa_ideas'][0]}")
            if len(c["sample_sa_ideas"]) > 1:
                print(f"  SA    (RL):  {c['sample_sa_ideas'][1]}")

    stats = {
        "n_joint_problems": len(joint_rows),
        "n_proofs": len(proof_rows_clean),
        "n_sa": len(sa_rows),
        "cross_dups_removed": len(drop_proof_ids),
        "n_clusters": len(clusters),
        "median_size": round(float(np.median(sizes)), 1),
        "median_cohesion": round(float(np.median(cohs)), 3),
        "mix_counts": dict(mix_counts),
        "strong_mixed_2_2": n_strong_mixed,
        "proofs_in_mixed": len(proofs_in_mixed),
        "sas_in_mixed": len(sas_in_mixed),
        "proofs_in_strong_mixed": len(proofs_in_strong_mixed),
        "sas_in_strong_mixed": len(sas_in_strong_mixed),
        "per_domain": per_dom,
    }
    (out_dir / "joint_cluster_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
