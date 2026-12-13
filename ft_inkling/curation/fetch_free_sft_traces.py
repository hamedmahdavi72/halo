#!/usr/bin/env python3
"""
Pull FULL unclipped upstream reasoning + solution traces ($0!) for our selected free SFT sets:
  - data/splits/sft_proofs_free_v2.jsonl (1,307 nemotron_proofs_v2 Olympiad proofs)
  - data/splits/sft_sa_free_v4.jsonl     (398 nemotron_sft_math_v4 hard SA problems)

Uses targeted HTTP-range Parquet row-group reads, preserving full `reasoning_content` + `content`
without any 6,000-char clipping, and computes token estimates & repetition-loop flags (`tail_u3`, `is_loop`).

Outputs:
  - data/sft_traces/free_proofs_v2_traces.jsonl
  - data/sft_traces/free_sa_v4_traces.jsonl
  - data/sft_traces/free_traces_report.json
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import fsspec
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.clean_pool.clean_text_pool import TEXT_SOURCES, fetch_parquet_urls
from scripts.clean_pool.decontam import normalize_text, sha16
from scripts.filters.d6_wrong_gt_and_difficulty import load_env, tail_3gram_uniqueness

OUT_DIR = ROOT / "data" / "sft_traces"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_full_trace(raw: dict) -> tuple[str, str, str]:
    """Return (problem_text, reasoning_content, final_content) without clipping."""
    meta = raw.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    meta = meta if isinstance(meta, dict) else {}
    prob = str(raw.get("problem") or meta.get("problem") or "").strip()

    msgs = raw.get("messages") or []
    best_content = ""
    best_reas = ""
    for m in reversed(msgs):
        if isinstance(m, str):
            try:
                m = json.loads(m)
            except Exception:
                continue
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            c = str(m.get("content") or "").strip()
            rc = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
            if len(c) > len(best_content) or (not best_reas and rc):
                best_content = c or best_content
                best_reas = rc or best_reas
            if best_content and best_reas:
                break
    return prob, best_reas, best_content


def fetch_full_traces(src_key: str, rows_needed: list[dict], headers: dict) -> dict[str, tuple[str, str]]:
    src_cfg = {s[0]: s for s in TEXT_SOURCES}[src_key]
    _, repo_id, config, split, _, _ = src_cfg
    urls = fetch_parquet_urls(repo_id, config, split, headers)
    url_by_name = {Path(u).name: u for u in urls}

    by_shard: dict[str, dict[int, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows_needed:
        ridx = str(r.get("row_idx") or "")
        m = re.match(r"^([^:]+):rg(\d+):", ridx)
        if not m:
            continue
        sh_name, rg_i = m.group(1), int(m.group(2))
        if sh_name not in url_by_name:
            continue
        ph = sha16(normalize_text(r["input"]["problem"]))
        by_shard[sh_name][rg_i].append((r["id"], ph))

    print(f"[{src_key}] Fetching full traces for {len(rows_needed)} rows across {len(by_shard)} shards...", flush=True)
    out: dict[str, tuple[str, str]] = {}

    def read_shard(sh_name: str, rg_map: dict[int, list[tuple[str, str]]]) -> dict[str, tuple[str, str]]:
        local: dict[str, tuple[str, str]] = {}
        url = url_by_name[sh_name]
        fs = fsspec.filesystem("https", headers=headers)
        for att in range(3):
            try:
                with fs.open(url, "rb") as f:
                    pf = pq.ParquetFile(f)
                    cols = [c for c in ("problem", "metadata", "messages") if c in pf.schema_arrow.names]
                    for rg_idx, targets in rg_map.items():
                        want_hashes = {h for _, h in targets}
                        tbl = pf.read_row_group(rg_idx, columns=cols)
                        py_rows = tbl.to_pylist()
                        by_h: dict[str, tuple[str, str]] = {}
                        for raw in py_rows:
                            prob, reas, cont = extract_full_trace(raw)
                            h = sha16(normalize_text(prob))
                            if h in want_hashes and h not in by_h:
                                by_h[h] = (reas, cont)
                        for rid, h in targets:
                            if h in by_h:
                                local[rid] = by_h[h]
                return local
            except Exception as e:
                if att == 2:
                    print(f"  [{src_key}] shard {sh_name} failed: {e}", flush=True)
                time.sleep(2.0 * (att + 1))
        return local

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(read_shard, sh, rgm) for sh, rgm in sorted(by_shard.items())]
        for fut in concurrent.futures.as_completed(futs):
            out.update(fut.result())

    print(f"[{src_key}] Matched {len(out)}/{len(rows_needed)} full traces!", flush=True)
    return out


def main():
    env = load_env()
    hf_tok = env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN") or ""
    headers = {"Authorization": f"Bearer {hf_tok}"} if hf_tok else {}

    report = {}
    for src_key, in_path, out_path, kind in [
        ("nemotron_proofs_v2", ROOT / "data/splits/sft_proofs_free_v2.jsonl", OUT_DIR / "free_proofs_v2_traces.jsonl", "proof"),
        ("nemotron_sft_math_v4", ROOT / "data/splits/sft_sa_free_v4.jsonl", OUT_DIR / "free_sa_v4_traces.jsonl", "short_answer"),
    ]:
        rows = [json.loads(l) for l in in_path.open(encoding="utf-8") if l.strip()]
        t0 = time.time()
        matched = fetch_full_traces(src_key, rows, headers)
        reas_toks, cont_toks = [], []
        loops = 0
        has_reas = 0
        written = 0
        with out_path.open("w", encoding="utf-8") as fo:
            for r in rows:
                if r["id"] not in matched:
                    continue
                reas, cont = matched[r["id"]]
                u3 = min(tail_3gram_uniqueness(reas) if reas else 1.0, tail_3gram_uniqueness(cont) if cont else 1.0)
                is_loop = u3 < 0.70
                if is_loop:
                    loops += 1
                if len(reas) > 50:
                    has_reas += 1
                rt = len(reas) // 4
                ct = len(cont) // 4
                reas_toks.append(rt)
                cont_toks.append(ct)
                rec = {
                    "id": r["id"],
                    "kind": kind,
                    "domain": r.get("domain"),
                    "source_dataset": src_key,
                    "teacher": f"upstream_{src_key}",
                    "problem": r["input"]["problem"],
                    "answer": r["input"].get("answer", ""),
                    "reasoning": reas,
                    "content": cont,
                    "est_reas_tok": rt,
                    "est_cont_tok": ct,
                    "est_total_tok": rt + ct,
                    "tail_u3": round(u3, 3),
                    "is_loop": is_loop,
                }
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
        report[src_key] = {
            "requested": len(rows),
            "matched": written,
            "has_reasoning": has_reas,
            "loops": loops,
            "med_reas_tok": round(statistics.median(reas_toks)) if reas_toks else 0,
            "med_cont_tok": round(statistics.median(cont_toks)) if cont_toks else 0,
            "p90_total_tok": round(sorted(r + c for r, c in zip(reas_toks, cont_toks))[int(0.9 * written)]) if written else 0,
            "elapsed_sec": round(time.time() - t0, 1),
        }

    (OUT_DIR / "free_traces_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== FREE UPSTREAM COT TRACES PULLED ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
