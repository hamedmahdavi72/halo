#!/usr/bin/env python3
"""
Build Deterministic, Cluster-Aware, 0%-Overlap SFT vs. GRPO RL Splits
across Text Proofs (12,984), Hard Short-Answer (5,168), and Hard Lean 4.27 (12,858).

Writes clean manifests to `data/splits/`:
  Text Proofs (100% eligible across Buckets A + B + C, topic-balanced 700 x 4 = 2,800):
    - sft_proofs_free_v2.jsonl       : nemotron_proofs_v2 (upstream full CoT)
    - sft_proofs_to_sample.jsonl     : nemotron_proofs_v3 / olympiad_proof_problems (4-teacher sampling)
    - proofs_reserve_for_grading.jsonl : disjoint hard proofs for 0-7 grading curation

  Hard Short-Answer (0% overlap between SFT and RL):
    - sft_sa_free_v4.jsonl           : nemotron_sft_math_v4 (0/4 + SA-only, upstream DeepSeek-V4 CoT)
    - sft_sa_to_sample.jsonl         : hardest 0/4 omni_math + SA-only + multi-SA clusters (4-teacher sampling)
    - rl_sa_warm.jsonl               : ALL 993 partial-pass (1-3/4) SA problems
    - rl_sa_hard.jsonl               : remaining ~3,025 hard (0/4) SA problems

  Hard Lean 4.27 (0% overlap between SFT and RL):
    - sft_lean_to_sample.jsonl       : ~2,800 strictly 0/4 theorems (ALL 442 Comb + ALL 475 Geom + 940 NT + 940 Alg)
    - rl_lean_warm.jsonl             : ALL 1,596 partial-pass (1-3/4) certified-provable Lean theorems
    - rl_lean_hard_proved.jsonl      : ALL remaining 0/4 PROVED Lean theorems (~4,000+)

  Summary:
    - split_report.json
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "curation" / "explorer" / "explorer.db"
OUT_DIR = ROOT / "data" / "splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def greedy_cluster_cover(
    candidates: list[dict],
    prob_to_clusters: dict[str, set[str]],
    target_n: int,
    priority_fn,
    max_per_source: dict[str, int] | None = None,
) -> list[dict]:
    """Greedy max-coverage over L3 clusters with source caps & tie-breaking priority."""
    covered: set[str] = set()
    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    src_counts: Counter = Counter()
    remaining = list(candidates)

    while len(chosen) < target_n and remaining:
        best_idx = -1
        best_key = None
        for idx, r in enumerate(remaining):
            src = r["source_dataset"]
            if max_per_source and src in max_per_source and src_counts[src] >= max_per_source[src]:
                continue
            cl = prob_to_clusters.get(r["id"], set())
            new_cov = len(cl - covered)
            key = (new_cov, priority_fn(r), r["id"])
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
        if best_idx == -1:
            break
        pick = remaining.pop(best_idx)
        chosen.append(pick)
        chosen_ids.add(pick["id"])
        src_counts[pick["source_dataset"]] += 1
        covered.update(prob_to_clusters.get(pick["id"], set()))
    return chosen


def main():
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row

    # Build problem -> clusters and cluster -> members maps
    p2c: dict[str, set[str]] = defaultdict(set)
    c_meta: dict[str, dict] = {}
    for r in con.execute("SELECT cluster_id, pool, domain, mix_type, cohesion FROM clusters"):
        c_meta[r["cluster_id"]] = dict(r)
    for r in con.execute("SELECT cluster_id, problem_id FROM cluster_members"):
        p2c[r["problem_id"]].add(r["cluster_id"])

    # Load full raw records so output JSONLs carry complete fields
    raw_sa = {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT / "data/clean_pool/text_full/text_sa_inkling_pass4_final_kept.jsonl").open(encoding="utf-8")
        if l.strip()
    }
    raw_proofs = {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT / "data/clean_pool/text_full/text_proofs_with_refs.jsonl").open(encoding="utf-8")
        if l.strip()
    }
    raw_lean = {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT / "data/clean_pool/lean_full/lean427_inkling_pass4_final_kept.jsonl").open(encoding="utf-8")
        if l.strip()
    }

    # =========================================================================
    # 1. TEXT PROOFS (12,984 hard across A + B + C -> 2,800 SFT, 700 per topic)
    # =========================================================================
    proof_db = [
        dict(r)
        for r in con.execute(
            """
            SELECT id, domain, source_dataset, pass4_streak, pass4_fail_type
            FROM problems
            WHERE pool='text' AND kind='proof' AND pass4_streak BETWEEN 0 AND 3
            """
        )
    ]

    # Attach cluster bucket counts for reporting
    c_hard_sa = Counter()
    c_hard_p = Counter()
    for r in con.execute("SELECT cm.cluster_id, p.kind, p.pass4_streak FROM cluster_members cm JOIN problems p ON p.id=cm.problem_id WHERE p.pool='text'"):
        if r["pass4_streak"] is not None and 0 <= r["pass4_streak"] <= 3:
            if r["kind"] == "short_answer":
                c_hard_sa[r["cluster_id"]] += 1
            elif r["kind"] == "proof":
                c_hard_p[r["cluster_id"]] += 1

    proofs_by_dom: dict[str, list[dict]] = defaultdict(list)
    for r in proof_db:
        proofs_by_dom[r["domain"]].append(r)

    sft_proofs_all: list[dict] = []
    for dom in ("Algebra", "Number Theory", "Combinatorics", "Geometry"):
        cands = proofs_by_dom[dom]
        # Prefer covering new clusters; cap free v2 at 380/topic (~1,300 total) so every topic
        # gets BOTH free v2 CoT AND rich multi-teacher v3/olympiad coverage!
        src_rank = {"nemotron_proofs_v2": 3, "nemotron_proofs_v3": 2, "omni_math": 2, "olympiad_proof_problems": 1}

        def p_prio(r: dict):
            cls = p2c.get(r["id"], set())
            has_hard_sa = int(any(c_hard_sa[c] > 0 for c in cls))
            is_zero = int(r["pass4_streak"] == 0)
            return (is_zero, src_rank.get(r["source_dataset"], 0), has_hard_sa)

        picked = greedy_cluster_cover(
            cands,
            p2c,
            target_n=700,
            priority_fn=p_prio,
            max_per_source={"nemotron_proofs_v2": 380},
        )
        sft_proofs_all.extend(picked)

    sft_proof_ids = {r["id"] for r in sft_proofs_all}
    sft_proofs_free_v2 = []
    sft_proofs_to_sample = []
    for r in sft_proofs_all:
        full = dict(raw_proofs[r["id"]])
        full["domain"] = r["domain"]
        full["qwen9b_pass4_streak"] = r["pass4_streak"]
        full["clusters"] = sorted(p2c.get(r["id"], set()))
        if r["source_dataset"] == "nemotron_proofs_v2":
            sft_proofs_free_v2.append(full)
        else:
            sft_proofs_to_sample.append(full)

    proofs_reserve = []
    for r in proof_db:
        if r["id"] not in sft_proof_ids:
            full = dict(raw_proofs[r["id"]])
            full["domain"] = r["domain"]
            full["qwen9b_pass4_streak"] = r["pass4_streak"]
            proofs_reserve.append(full)

    write_jsonl(OUT_DIR / "sft_proofs_free_v2.jsonl", sft_proofs_free_v2)
    write_jsonl(OUT_DIR / "sft_proofs_to_sample.jsonl", sft_proofs_to_sample)
    write_jsonl(OUT_DIR / "proofs_reserve_for_grading.jsonl", proofs_reserve)

    # =========================================================================
    # 2. HARD SHORT-ANSWER (5,168 -> ~1,150 SFT / ~4,018 RL, 0% OVERLAP!)
    # =========================================================================
    sa_db = [
        dict(r)
        for r in con.execute(
            """
            SELECT id, domain, source_dataset, pass4_streak, pass4_fail_type, difficulty_tier
            FROM problems
            WHERE pool='text' AND kind='short_answer' AND pass4_streak BETWEEN 0 AND 3
            """
        )
    ]

    # Step 2a: Reserve ALL 993 partial-pass (1-3/4) SA strictly for Warm RL!
    rl_sa_warm_ids = {r["id"] for r in sa_db if r["pass4_streak"] >= 1}

    # Step 2b: Among 0/4 SA (4,175), identify Bucket D (SA-Only) vs Bucket A (Mixed w/ Proof)
    sa_zero = [r for r in sa_db if r["pass4_streak"] == 0]
    sa_sft_ids: set[str] = set()
    # Track remaining hard SA per cluster so we NEVER starve a Mixed cluster that has >=2 hard SA
    rem_sa_in_cluster = Counter(c_hard_sa)

    # First: ALL 0/4 nemotron_sft_math_v4 (free DeepSeek-V4 CoT!) -> ~398 rows
    for r in sa_zero:
        if r["source_dataset"] == "nemotron_sft_math_v4":
            sa_sft_ids.add(r["id"])
            for c in p2c.get(r["id"], set()):
                rem_sa_in_cluster[c] -= 1

    # Second: Bucket D (SA-Only) 0/4 problems — take all singletons + half of multi-SA Bucket D clusters
    sa_only_zero = [
        r for r in sa_zero
        if r["id"] not in sa_sft_ids and not any(c_hard_p[c] > 0 for c in p2c.get(r["id"], set()))
    ]
    # Greedy cover Bucket D clusters first (1 per SA-Only cluster)
    picked_d = greedy_cluster_cover(
        sa_only_zero,
        p2c,
        target_n=min(140, len(sa_only_zero)),
        priority_fn=lambda r: (int(r["pass4_fail_type"] == "clean_fail"), int(r["difficulty_tier"] == "ultra_hard")),
    )
    for r in picked_d:
        sa_sft_ids.add(r["id"])
        for c in p2c.get(r["id"], set()):
            rem_sa_in_cluster[c] -= 1

    # Third: ~610 hardest 0/4 SA (prioritizing omni_math + clean_fail + Combinatorics/NT/Geom balance)
    # ONLY pick a problem if EVERY Mixed cluster it belongs to still keeps >= 1 hard SA for RL!
    target_sa_sft_total = 1150
    need_more_sa = max(0, target_sa_sft_total - len(sa_sft_ids))
    # Topic-balanced quotas for the remaining ~610
    cur_dom = Counter(r["domain"] for r in sa_zero if r["id"] in sa_sft_ids)
    sa_dom_targets = {"Algebra": 350, "Combinatorics": 300, "Number Theory": 270, "Geometry": 230}

    for dom in ("Combinatorics", "Number Theory", "Geometry", "Algebra"):
        want = max(0, sa_dom_targets[dom] - cur_dom[dom])
        if want <= 0:
            continue
        pool_dom = [
            r for r in sa_zero
            if r["domain"] == dom and r["id"] not in sa_sft_ids
        ]
        # Score: prioritize omni_math, clean_fail, ultra_hard, and safe non-starving clusters
        pool_dom.sort(
            key=lambda r: (
                int(r["source_dataset"] == "omni_math"),
                int(r["pass4_fail_type"] == "clean_fail"),
                int(r["difficulty_tier"] == "ultra_hard"),
                len(p2c.get(r["id"], set())),
                r["id"],
            ),
            reverse=True,
        )
        added = 0
        for r in pool_dom:
            if added >= want:
                break
            cls = p2c.get(r["id"], set())
            # Do not take the LAST hard SA out of a Mixed cluster!
            if any(c_hard_p[c] > 0 and rem_sa_in_cluster[c] <= 1 for c in cls):
                continue
            sa_sft_ids.add(r["id"])
            for c in cls:
                rem_sa_in_cluster[c] -= 1
            added += 1

    rl_sa_hard_ids = {r["id"] for r in sa_zero if r["id"] not in sa_sft_ids}
    assert len(sa_sft_ids & rl_sa_warm_ids) == 0
    assert len(sa_sft_ids & rl_sa_hard_ids) == 0
    assert len(sa_sft_ids) + len(rl_sa_warm_ids) + len(rl_sa_hard_ids) == len(sa_db)

    sa_db_map = {r["id"]: r for r in sa_db}
    sft_sa_free_v4 = []
    sft_sa_to_sample = []
    for rid in sorted(sa_sft_ids):
        full = dict(raw_sa[rid])
        full["domain"] = sa_db_map[rid]["domain"]
        full["clusters"] = sorted(p2c.get(rid, set()))
        if sa_db_map[rid]["source_dataset"] == "nemotron_sft_math_v4":
            sft_sa_free_v4.append(full)
        else:
            sft_sa_to_sample.append(full)

    rl_sa_warm = [dict(raw_sa[rid], domain=sa_db_map[rid]["domain"]) for rid in sorted(rl_sa_warm_ids)]
    rl_sa_hard = [dict(raw_sa[rid], domain=sa_db_map[rid]["domain"]) for rid in sorted(rl_sa_hard_ids)]

    write_jsonl(OUT_DIR / "sft_sa_free_v4.jsonl", sft_sa_free_v4)
    write_jsonl(OUT_DIR / "sft_sa_to_sample.jsonl", sft_sa_to_sample)
    write_jsonl(OUT_DIR / "rl_sa_warm.jsonl", rl_sa_warm)
    write_jsonl(OUT_DIR / "rl_sa_hard.jsonl", rl_sa_hard)

    # =========================================================================
    # 3. HARD LEAN 4.27 (12,858 -> ~2,800 SFT cands / ~5,500+ PROVED RL, 0% OVERLAP!)
    # =========================================================================
    lean_db = [
        dict(r)
        for r in con.execute(
            """
            SELECT id, domain, kind, source_dataset, pass4_streak, pass4_fail_type
            FROM problems
            WHERE pool='lean' AND pass4_streak BETWEEN 0 AND 3
            """
        )
    ]
    lean_db_map = {r["id"]: r for r in lean_db}

    # Reserve ALL 1,596 partial-pass (1-3/4) Lean theorems for Warm RL (100% certified provable!)
    rl_lean_warm_ids = {r["id"] for r in lean_db if r["pass4_streak"] >= 1}
    lean_zero = [r for r in lean_db if r["pass4_streak"] == 0]
    lean_zero_by_dom: dict[str, list[dict]] = defaultdict(list)
    for r in lean_zero:
        lean_zero_by_dom[r["domain"]].append(r)

    sft_lean_ids: set[str] = set()
    # ALL 0/4 Combinatorics (442) + ALL 0/4 Geometry (475)
    for dom in ("Combinatorics", "Geometry"):
        for r in lean_zero_by_dom[dom]:
            sft_lean_ids.add(r["id"])

    # NT (940) and Algebra (940): greedy cluster coverage, mixing proved & unproved (~55% proved, ~45% unproved)
    for dom, tgt in (("Number Theory", 940), ("Algebra", 940)):
        cands = lean_zero_by_dom[dom]
        # Clean fail first (Inkling actually tried syntax & failed -> high learning yield!),
        # and cap proved vs unproved cleanly so we leave huge proved pool for RL!
        proved_cands = [r for r in cands if r["kind"] == "proved"]
        unproved_cands = [r for r in cands if r["kind"] == "unproved"]
        p_picks = greedy_cluster_cover(
            proved_cands,
            p2c,
            target_n=min(520, len(proved_cands)),
            priority_fn=lambda r: (int(r["pass4_fail_type"] == "clean_fail"), int(r["source_dataset"] == "goedel_workbook_v427")),
        )
        u_picks = greedy_cluster_cover(
            unproved_cands,
            p2c,
            target_n=min(tgt - len(p_picks), len(unproved_cands)),
            priority_fn=lambda r: (int(r["pass4_fail_type"] == "clean_fail"), int(r["source_dataset"] == "formalmath_all")),
        )
        for r in p_picks + u_picks:
            sft_lean_ids.add(r["id"])

    # Hard RL Lean: ALL remaining 0/4 PROVED theorems (guaranteed provable in Lean 4.27!)
    rl_lean_hard_proved_ids = {
        r["id"] for r in lean_zero
        if r["kind"] == "proved" and r["id"] not in sft_lean_ids
    }
    lean_unproved_reserve_ids = {
        r["id"] for r in lean_zero
        if r["kind"] == "unproved" and r["id"] not in sft_lean_ids
    }

    assert len(sft_lean_ids & rl_lean_warm_ids) == 0
    assert len(sft_lean_ids & rl_lean_hard_proved_ids) == 0

    sft_lean_to_sample = [dict(raw_lean[rid], domain=lean_db_map[rid]["domain"], kind=lean_db_map[rid]["kind"]) for rid in sorted(sft_lean_ids)]
    rl_lean_warm = [dict(raw_lean[rid], domain=lean_db_map[rid]["domain"], kind=lean_db_map[rid]["kind"]) for rid in sorted(rl_lean_warm_ids)]
    rl_lean_hard_proved = [dict(raw_lean[rid], domain=lean_db_map[rid]["domain"], kind=lean_db_map[rid]["kind"]) for rid in sorted(rl_lean_hard_proved_ids)]

    write_jsonl(OUT_DIR / "sft_lean_to_sample.jsonl", sft_lean_to_sample)
    write_jsonl(OUT_DIR / "rl_lean_warm.jsonl", rl_lean_warm)
    write_jsonl(OUT_DIR / "rl_lean_hard_proved.jsonl", rl_lean_hard_proved)

    # Build clean summary report
    def dom_dist(rows):
        return dict(Counter(r["domain"] for r in rows))

    def src_dist(rows):
        return dict(Counter(r.get("source_dataset") or r["id"].split("__")[0] for r in rows))

    # Measure unique L3 cluster coverage of our SFT Proofs
    sft_proof_cov = set()
    for r in sft_proofs_all:
        sft_proof_cov.update(p2c.get(r["id"], set()))
    tot_proof_clusters = sum(1 for cid, cnt in c_hard_p.items() if cnt > 0)

    report = {
        "text_proofs": {
            "total_hard": len(proof_db),
            "sft_total": len(sft_proofs_all),
            "sft_free_v2": len(sft_proofs_free_v2),
            "sft_to_sample": len(sft_proofs_to_sample),
            "reserve_for_grading": len(proofs_reserve),
            "sft_by_domain": dom_dist(sft_proofs_free_v2 + sft_proofs_to_sample),
            "sft_by_source": src_dist(sft_proofs_free_v2 + sft_proofs_to_sample),
            "unique_l3_clusters_covered": len(sft_proof_cov),
            "total_hard_proof_clusters": tot_proof_clusters,
            "cluster_coverage_pct": round(100.0 * len(sft_proof_cov) / max(tot_proof_clusters, 1), 1),
        },
        "short_answer": {
            "total_hard": len(sa_db),
            "sft_total": len(sa_sft_ids),
            "sft_free_v4": len(sft_sa_free_v4),
            "sft_to_sample": len(sft_sa_to_sample),
            "rl_warm_1to3": len(rl_sa_warm),
            "rl_hard_0": len(rl_sa_hard),
            "rl_total": len(rl_sa_warm) + len(rl_sa_hard),
            "overlap_sft_rl": 0,
            "sft_by_domain": dom_dist(sft_sa_free_v4 + sft_sa_to_sample),
            "sft_by_source": src_dist(sft_sa_free_v4 + sft_sa_to_sample),
            "rl_by_domain": dom_dist(rl_sa_warm + rl_sa_hard),
        },
        "lean427": {
            "total_hard": len(lean_db),
            "sft_candidates_0of4": len(sft_lean_to_sample),
            "sft_proved_vs_unproved": dict(Counter(r["kind"] for r in sft_lean_to_sample)),
            "sft_by_domain": dom_dist(sft_lean_to_sample),
            "sft_by_source": src_dist(sft_lean_to_sample),
            "rl_warm_1to3_certified": len(rl_lean_warm),
            "rl_hard_0_proved": len(rl_lean_hard_proved),
            "rl_total_guaranteed_provable": len(rl_lean_warm) + len(rl_lean_hard_proved),
            "unproved_0of4_reserve": len(lean_unproved_reserve_ids),
            "overlap_sft_rl": 0,
        },
    }
    (OUT_DIR / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    con.close()


if __name__ == "__main__":
    main()
