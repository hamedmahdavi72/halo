#!/usr/bin/env python3
"""
D3: Qwen3.5-9B Internal-Representation Linear Probe Pipeline (Apple Silicon MLX)
Single prefill pass (ZERO generation) hidden-state extractor across 6 layer depths
(25%, 50%, 65%, 75%, 90%, 100%), comparing last-token, mean-pooled, and concat
representations + zero-shot Yes/No log-odds against a Qwen3-Embedding-8B baseline.

Supports:
  - D3a: Olympiad Solution Correctness / Incorrectness Detection (ProcessBench)
  - D3b: Dirty Prompt / Bad-GT Detection (apples-to-apples on Pod 2's D2 split)
"""

import argparse
import gc
import hashlib
import json
import math
import os
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "results" / "filter_evals" / "cache"
RESULTS_DIR = ROOT / "results" / "filter_evals"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MLX_MODEL = "mlx-community/Qwen3.5-9B-4bit"
NEBIUS_EMBED_URL = "https://api.tokenfactory.nebius.com/v1/embeddings"
NEBIUS_EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"

DEPTH_FRACS = [0.25, 0.50, 0.65, 0.75, 0.90, 1.00]
C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]


def load_env() -> Dict[str, str]:
    env: Dict[str, str] = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_binary_label(row: Dict[str, Any]) -> int:
    """Return 1 for KEEP/CLEAN/CORRECT, 0 for DROP/DIRTY/INCORRECT."""
    if "y" in row and row["y"] in (0, 1):
        return int(row["y"])
    for key in ("gold_label", "label", "label_str", "verdict", "gold"):
        if key in row and isinstance(row[key], str):
            val = row[key].strip().upper()
            if val in ("KEEP", "CLEAN", "CORRECT", "VALID", "PASS", "1", "TRUE"):
                return 1
            if val in ("DROP", "DIRTY", "INCORRECT", "BAD", "FAIL", "0", "FALSE"):
                return 0
    if "is_clean" in row:
        return 1 if bool(row["is_clean"]) else 0
    if "is_dirty" in row:
        return 0 if bool(row["is_dirty"]) else 1
    if "label" in row and isinstance(row["label"], int):
        # ProcessBench convention: -1 is correct, >=0 is error step
        return 1 if row["label"] == -1 else 0
    raise ValueError(f"Cannot infer binary KEEP/DROP label from keys: {list(row.keys())}")


def _unwrap_problem_fields(row: Dict[str, Any]) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    inp = row.get("input")
    if isinstance(inp, dict):
        prob = inp.get("problem") or inp.get("prompt") or inp.get("question") or ""
        gt = inp.get("answer") or inp.get("ground_truth") or inp.get("gt")
        qtype = inp.get("question_type")
        sol = inp.get("solution")
        return str(prob), (str(gt) if gt is not None else None), (str(qtype) if qtype is not None else None), (str(sol) if sol is not None else None)
    prob = row.get("problem") or row.get("prompt") or row.get("question") or row.get("text") or ""
    gt = row.get("answer") or row.get("ground_truth") or row.get("gt") or row.get("expected_answer")
    qtype = row.get("question_type")
    sol = row.get("solution")
    return str(prob), (str(gt) if gt is not None else None), (str(qtype) if qtype is not None else None), (str(sol) if sol is not None else None)


def extract_group_id(row: Dict[str, Any], idx: int) -> str:
    for key in ("problem_hash", "group_id", "problem_id"):
        if key in row and row[key]:
            return str(row[key])
    prob, _, _, _ = _unwrap_problem_fields(row)
    if prob:
        norm = re.sub(r"\s+", " ", prob.strip().lower())
        return f"p_{hash(norm)}"
    return f"row_{idx}"


def format_d3a_core(row: Dict[str, Any]) -> str:
    problem = row["problem"].strip()
    steps = row.get("steps") or []
    step_lines = [f"Step {i + 1}: {s.strip()}" for i, s in enumerate(steps)]
    sol_text = "\n\n".join(step_lines)
    return (
        "Carefully check every step of the following Olympiad math solution for mathematical errors, "
        "invalid deductions, or unjustified leaps.\n\n"
        f"Problem:\n{problem}\n\n"
        f"Solution:\n{sol_text}\n\n"
        "Is this solution completely correct across all steps? Answer Yes or No."
    )


def format_d3b_core(row: Dict[str, Any]) -> str:
    prob, gt, qtype, sol = _unwrap_problem_fields(row)
    parts = [f"Problem:\n{prob.strip()}"]
    if qtype and qtype.strip():
        parts.append(f"Question Type: {qtype.strip()}")
    if gt is not None and gt.strip() != "":
        parts.append(f"Provided Ground-Truth Answer:\n{gt.strip()}")
    if sol is not None and sol.strip() != "" and len(sol) <= 2500:
        parts.append(f"Provided Reference Solution:\n{sol.strip()}")
    body = "\n\n".join(parts)

    return (
        "Carefully audit the following math problem and ground-truth answer for Olympiad-level training quality. "
        "Reject if it is trivial/routine K-12 homework, has a wrong or mismatched ground-truth answer, "
        "is missing a required diagram/figure/context, or has garbled OCR/nonsensical LaTeX. "
        "Keep if it is a clean, self-contained, challenging competition or Olympiad-level math problem with a consistent answer.\n\n"
        f"{body}\n\n"
        "Should this problem be kept for Olympiad math training? Answer Yes or No."
    )


def format_core_text(row: Dict[str, Any], task: str) -> str:
    if task == "d3a":
        return format_d3a_core(row)
    elif task == "d3b":
        return format_d3b_core(row)
    raise ValueError(f"Unknown task: {task}")


def compute_layer_indices(num_layers: int) -> List[int]:
    """Map [25%, 50%, 65%, 75%, 90%, 100%] to unique 0-based layer indices."""
    idxs = []
    for f in DEPTH_FRACS:
        # 1-based layer number = round(f * num_layers), clamped to [1, num_layers]
        layer_1b = max(1, min(num_layers, int(round(f * num_layers))))
        idx = layer_1b - 1
        if idx not in idxs:
            idxs.append(idx)
    return idxs


def tokenize_for_qwen9b(
    tokenizer: Any, core_text: str, max_tokens: int
) -> Tuple[List[int], bool]:
    """Apply Qwen3.5 instruct chat template (thinking disabled) and safely middle-truncate if > max_tokens."""
    messages = [{"role": "user", "content": core_text}]
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    ids = tokenizer.encode(rendered)
    truncated = False
    if len(ids) > max_tokens:
        # Preserve head (problem + early steps) and tail (ending steps + verification question + assistant turn)
        tail_keep = min(640, max_tokens // 3)
        head_keep = max_tokens - tail_keep
        ids = ids[:head_keep] + ids[-tail_keep:]
        truncated = True
    return ids, truncated


def compute_rows_sha256(rows: List[Dict[str, Any]], task: str) -> str:
    """Stable SHA-256 over exact ordered texts so stale feature caches never misalign."""
    h = hashlib.sha256()
    h.update(task.encode("utf-8"))
    for r in rows:
        h.update(b"\x00")
        h.update(format_core_text(r, task).encode("utf-8", errors="replace"))
    return h.hexdigest()


def extract_qwen9b_features(
    rows: List[Dict[str, Any]],
    task: str,
    model_id: str,
    max_tokens: int,
    cache_path: Path,
    force: bool = False,
) -> Dict[str, Any]:
    """Run single-prefill MLX extraction on Qwen3.5-9B (zero generation) and cache to .npz."""
    meta_path = cache_path.with_suffix(".meta.json")
    rows_sha = compute_rows_sha256(rows, task)
    if cache_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if meta.get("rows_sha256") == rows_sha and meta.get("n_items") == len(rows):
            print(f"[CACHE] Loading Qwen3.5-9B features from {cache_path}")
            return {"npz": np.load(cache_path), "meta": meta}
        print(f"[CACHE STALE] Row order/content changed for {cache_path}; re-extracting...")

    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    env = load_env()
    if env.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = env["HF_TOKEN"]

    t_load0 = time.time()
    model, tokenizer = mlx_lm.load(model_id)
    load_secs = time.time() - t_load0

    # Resolve language_model.model (Qwen3.5 VLM wrapper) or model.model
    lm = getattr(model, "language_model", model)
    tm = lm.model
    num_layers = len(tm.layers)
    hidden_size = int(getattr(lm.args, "hidden_size", 4096))
    target_layers = compute_layer_indices(num_layers)
    layer_types = {
        idx: ("GatedDeltaNet" if getattr(tm.layers[idx], "is_linear", False) else "FullAttn")
        for idx in target_layers
    }

    # Resolve Yes / No token IDs for zero-shot single-prefill logit baseline
    yes_candidates = []
    no_candidates = []
    for tok_s in ("Yes", "yes", " Yes"):
        tids = tokenizer.encode(tok_s, add_special_tokens=False)
        if len(tids) == 1 and tids[0] not in yes_candidates:
            yes_candidates.append(tids[0])
    for tok_s in ("No", "no", " No"):
        tids = tokenizer.encode(tok_s, add_special_tokens=False)
        if len(tids) == 1 and tids[0] not in no_candidates:
            no_candidates.append(tids[0])

    # Pre-tokenize all items
    token_lists: List[List[int]] = []
    n_trunc = 0
    for r in rows:
        core = format_core_text(r, task)
        ids, tr = tokenize_for_qwen9b(tokenizer, core, max_tokens=max_tokens)
        token_lists.append(ids)
        if tr:
            n_trunc += 1
    tok_lens = np.array([len(x) for x in token_lists], dtype=np.int32)

    n = len(rows)
    last_arrs = {idx: np.zeros((n, hidden_size), dtype=np.float32) for idx in target_layers}
    mean_arrs = {idx: np.zeros((n, hidden_size), dtype=np.float32) for idx in target_layers}
    zeroshot_logit_diff = np.zeros(n, dtype=np.float32)

    target_set = set(target_layers)
    tie_emb = bool(getattr(lm.args, "tie_word_embeddings", False))

    def forward_one(token_ids: List[int]):
        x = mx.array([token_ids], dtype=mx.int32)
        h = tm.embed_tokens(x)
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None)
        captured: Dict[int, Tuple[Any, Any]] = {}
        final_norm_last = None
        for idx, layer in enumerate(tm.layers):
            mask = ssm_mask if getattr(layer, "is_linear", False) else fa_mask
            h = layer(h, mask=mask, cache=None)
            if idx in target_set:
                h_use = tm.norm(h) if idx == num_layers - 1 else h
                last_v = h_use[0, -1, :].astype(mx.float32)
                mean_v = mx.mean(h_use[0, :, :].astype(mx.float32), axis=0)
                captured[idx] = (last_v, mean_v)
                if idx == num_layers - 1:
                    final_norm_last = h_use[0:1, -1:, :]
        # Zero-shot Yes vs No logit at final token (tiny 1-token projection, zero generation!)
        if final_norm_last is None:
            final_norm_last = tm.norm(h)[0:1, -1:, :]
        if tie_emb:
            logits = tm.embed_tokens.as_linear(final_norm_last)[0, 0, :].astype(mx.float32)
        else:
            logits = lm.lm_head(final_norm_last)[0, 0, :].astype(mx.float32)
        yes_l = mx.logsumexp(logits[mx.array(yes_candidates, dtype=mx.int32)])
        no_l = mx.logsumexp(logits[mx.array(no_candidates, dtype=mx.int32)])
        diff = yes_l - no_l
        mx.eval(diff, *[v for pair in captured.values() for v in pair])
        return captured, float(diff.item())

    # Warmup on first sample (not counted in steady-state throughput, but timed separately)
    _ = forward_one(token_lists[0])
    mx.reset_peak_memory()

    print(
        f"[MLX] Extracting {n} items on {model_id} | layers={target_layers} | "
        f"tok_len median={int(np.median(tok_lens))} p95={int(np.percentile(tok_lens, 95))} "
        f"max={int(tok_lens.max())} trunc={n_trunc}/{n}"
    )
    t0 = time.time()
    for i, ids in enumerate(token_lists):
        cap, diff = forward_one(ids)
        for idx in target_layers:
            lv, mv = cap[idx]
            last_arrs[idx][i] = np.asarray(lv)
            mean_arrs[idx][i] = np.asarray(mv)
        zeroshot_logit_diff[i] = diff
        if (i + 1) % 100 == 0 or (i + 1) == n:
            dt = time.time() - t0
            tot_toks = int(tok_lens[: i + 1].sum())
            print(
                f"  [{i + 1:4d}/{n}] {dt:6.1f}s | {(i + 1) / dt:5.2f} items/s | "
                f"{tot_toks / dt:6.0f} tok/s | peak_mem={mx.get_peak_memory() / 1e9:.2f} GB"
            )
            if (i + 1) % 200 == 0:
                mx.clear_cache()

    total_secs = time.time() - t0
    active_gb = mx.get_active_memory() / 1e9
    peak_gb = mx.get_peak_memory() / 1e9
    total_tokens = int(tok_lens.sum())

    save_dict: Dict[str, np.ndarray] = {
        "zeroshot_logit_diff": zeroshot_logit_diff,
        "tok_lens": tok_lens,
    }
    for idx in target_layers:
        save_dict[f"L{idx}_last"] = last_arrs[idx]
        save_dict[f"L{idx}_mean"] = mean_arrs[idx]
    np.savez(cache_path, **save_dict)

    meta = {
        "model_id": model_id,
        "backend": f"mlx {mx.__version__} / mlx_lm {mlx_lm.__version__} ({mx.default_device()})",
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "target_layers": target_layers,
        "layer_depths_pct": {
            str(idx): round(100.0 * (idx + 1) / num_layers, 1) for idx in target_layers
        },
        "layer_types": {str(idx): layer_types[idx] for idx in target_layers},
        "n_items": n,
        "rows_sha256": rows_sha,
        "max_tokens": max_tokens,
        "n_truncated": n_trunc,
        "token_len_stats": {
            "min": int(tok_lens.min()),
            "median": int(np.median(tok_lens)),
            "p90": int(np.percentile(tok_lens, 90)),
            "p95": int(np.percentile(tok_lens, 95)),
            "max": int(tok_lens.max()),
            "total": total_tokens,
        },
        "load_secs": round(load_secs, 2),
        "prefill_secs": round(total_secs, 2),
        "items_per_sec": round(n / max(total_secs, 1e-6), 3),
        "tokens_per_sec": round(total_tokens / max(total_secs, 1e-6), 1),
        "active_mem_gb": round(active_gb, 2),
        "peak_mem_gb": round(peak_gb, 2),
        "yes_token_ids": yes_candidates,
        "no_token_ids": no_candidates,
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    del model, tokenizer
    gc.collect()
    mx.clear_cache()

    return {"npz": np.load(cache_path), "meta": meta}


def extract_nebius_embeddings(
    rows: List[Dict[str, Any]],
    task: str,
    cache_path: Path,
    batch_size: int = 16,
    max_workers: int = 4,
    force: bool = False,
) -> Dict[str, Any]:
    """Extract Qwen/Qwen3-Embedding-8B embeddings via Nebius Token Factory on exact same core text."""
    meta_path = cache_path.with_suffix(".meta.json")
    rows_sha = compute_rows_sha256(rows, task)
    if cache_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if meta.get("rows_sha256") == rows_sha and meta.get("n_items") == len(rows):
            print(f"[CACHE] Loading Qwen3-Embedding-8B features from {cache_path}")
            return {"npz": np.load(cache_path), "meta": meta}
        print(f"[CACHE STALE] Row order/content changed for {cache_path}; re-extracting...")

    env = load_env()
    token = env.get("NEBIUS_TOKEN_FACTORY") or env.get("NEBIUS_API_KEY")
    if not token:
        raise RuntimeError("Missing NEBIUS_TOKEN_FACTORY / NEBIUS_API_KEY in .env")

    texts = []
    for r in rows:
        t = format_core_text(r, task)
        # Safety clip extreme char outliers (~2048 tokens ~ 8500 chars)
        if len(t) > 9000:
            t = t[:6000] + "\n...[truncated]...\n" + t[-2800:]
        texts.append(t)

    n = len(texts)
    batches = [(i, texts[i : i + batch_size]) for i in range(0, n, batch_size)]
    results: Dict[int, np.ndarray] = {}

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def fetch_batch(start_idx: int, batch_texts: List[str]) -> Tuple[int, np.ndarray]:
        for attempt in range(5):
            try:
                with httpx.Client(timeout=90.0) as client:
                    resp = client.post(
                        NEBIUS_EMBED_URL,
                        headers=headers,
                        json={"model": NEBIUS_EMBED_MODEL, "input": batch_texts},
                    )
                if resp.status_code == 200:
                    data = resp.json()["data"]
                    data.sort(key=lambda x: x["index"])
                    arr = np.array([d["embedding"] for d in data], dtype=np.float32)
                    return start_idx, arr
                elif resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2**attempt))
                else:
                    raise RuntimeError(f"Nebius HTTP {resp.status_code}: {resp.text[:300]}")
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (2**attempt))
        raise RuntimeError("Unreachable")

    print(f"[NEBIUS] Extracting {n} embeddings with {NEBIUS_EMBED_MODEL} ({len(batches)} batches)...")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fetch_batch, s, b) for s, b in batches]
        done = 0
        for fut in as_completed(futs):
            s_idx, arr = fut.result()
            results[s_idx] = arr
            done += len(arr)
            if done % 160 < batch_size or done == n:
                print(f"  [{done:4d}/{n}] {time.time() - t0:5.1f}s")

    embs = np.vstack([results[s] for s, _ in batches])
    secs = time.time() - t0
    np.savez(cache_path, embeddings=embs)
    meta = {
        "model_id": NEBIUS_EMBED_MODEL,
        "backend": "Nebius Token Factory /v1/embeddings",
        "n_items": n,
        "rows_sha256": rows_sha,
        "dim": int(embs.shape[1]),
        "secs": round(secs, 2),
        "items_per_sec": round(n / max(secs, 1e-6), 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return {"npz": np.load(cache_path), "meta": meta}


def make_cv_splits(y: np.ndarray, groups: np.ndarray, n_splits: int = 5):
    """Use StratifiedGroupKFold if groups have duplicates and enough groups, else StratifiedKFold."""
    n_unique_groups = len(set(groups.tolist()))
    if n_unique_groups >= n_splits and n_unique_groups < len(y):
        cv = StratifiedGroupKFold(n_splits=n_splits)
        return list(cv.split(np.zeros(len(y)), y, groups))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return list(cv.split(np.zeros(len(y)), y))


def eval_scores_on_test(
    y_test: np.ndarray,
    probs_test: np.ndarray,
    tau_95: float,
    tau_97: float,
    test_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    auroc = float(roc_auc_score(y_test, probs_test))
    auprc = float(average_precision_score(y_test, probs_test))

    def metrics_at(thresh: float) -> Dict[str, Any]:
        preds = (probs_test >= thresh).astype(int)
        # cm: [[TN, FP], [FN, TP]] where 1=KEEP, 0=DROP
        tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
        keep_rec = tp / max(tp + fn, 1)
        keep_prec = tp / max(tp + fp, 1)
        drop_rej = tn / max(tn + fp, 1)  # specificity / TNR
        acc = float(accuracy_score(y_test, preds))
        f1_keep = float(f1_score(y_test, preds, pos_label=1, zero_division=0))
        f1_drop = float(f1_score(y_test, preds, pos_label=0, zero_division=0))
        macro_f1 = 0.5 * (f1_keep + f1_drop)
        return {
            "threshold": round(float(thresh), 5),
            "accuracy": round(acc, 4),
            "f1_keep": round(f1_keep, 4),
            "f1_drop": round(f1_drop, 4),
            "macro_f1": round(macro_f1, 4),
            "keep_recall": round(float(keep_rec), 4),
            "keep_precision": round(float(keep_prec), 4),
            "drop_rejection_rate": round(float(drop_rej), 4),
            "confusion_matrix": {
                "TP_keep": int(tp),
                "FN_keep_dropped": int(fn),
                "FP_drop_kept": int(fp),
                "TN_drop_caught": int(tn),
            },
        }

    out = {
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "symmetric_0p5": metrics_at(0.5),
        "high_recall_conformal_95": metrics_at(tau_95),
        "high_recall_conformal_97": metrics_at(tau_97),
    }

    # Subgroup diagnostics (e.g. subtle flaws and late errors in D3a, or flaw/defect categories in D3b)
    subtle_idx = [
        i
        for i, r in enumerate(test_rows)
        if y_test[i] == 0
        and (
            r.get("final_answer_correct") is True
            or r.get("flaw_type") == "subtle_flaw_right_final_answer"
        )
    ]
    if subtle_idx:
        keep_idx = [i for i in range(len(test_rows)) if y_test[i] == 1]
        sub_y = np.array([1] * len(keep_idx) + [0] * len(subtle_idx))
        sub_p = np.concatenate([probs_test[keep_idx], probs_test[subtle_idx]])
        out["subtle_flaw_metrics"] = {
            "n_subtle": len(subtle_idx),
            "auroc_keep_vs_subtle": round(float(roc_auc_score(sub_y, sub_p)), 4),
            "catch_rate_at_0p5": round(float(np.mean(probs_test[subtle_idx] < 0.5)), 4),
            "caught_at_0p5": int(np.sum(probs_test[subtle_idx] < 0.5)),
            "catch_rate_at_tau95": round(float(np.mean(probs_test[subtle_idx] < tau_95)), 4),
            "caught_at_tau95": int(np.sum(probs_test[subtle_idx] < tau_95)),
            "catch_rate_at_tau97": round(float(np.mean(probs_test[subtle_idx] < tau_97)), 4),
            "caught_at_tau97": int(np.sum(probs_test[subtle_idx] < tau_97)),
        }

    late_idx = [
        i
        for i, r in enumerate(test_rows)
        if y_test[i] == 0 and isinstance(r.get("processbench_label"), int) and r["processbench_label"] >= 4
    ]
    if late_idx:
        out["late_error_metrics"] = {
            "n_late": len(late_idx),
            "catch_rate_at_0p5": round(float(np.mean(probs_test[late_idx] < 0.5)), 4),
            "caught_at_0p5": int(np.sum(probs_test[late_idx] < 0.5)),
            "catch_rate_at_tau95": round(float(np.mean(probs_test[late_idx] < tau_95)), 4),
            "caught_at_tau95": int(np.sum(probs_test[late_idx] < tau_95)),
        }

    # Per-category / per-flaw_type catch rate for D3b or general taxonomy
    cat_key = None
    for k in ("defect_type", "category", "dirty_type", "flaw_type", "error_type", "subtype"):
        if any(k in r for r in test_rows):
            cat_key = k
            break
    if cat_key:
        by_cat: Dict[str, Dict[str, Any]] = {}
        cats = sorted({str(r.get(cat_key, "unknown")) for r in test_rows})
        for c in cats:
            c_idx = [i for i, r in enumerate(test_rows) if str(r.get(cat_key, "unknown")) == c]
            if not c_idx:
                continue
            y_c = y_test[c_idx]
            p_c = probs_test[c_idx]
            if np.all(y_c == 0):
                by_cat[c] = {
                    "n": len(c_idx),
                    "gold": "DROP",
                    "catch_rate_0p5": round(float(np.mean(p_c < 0.5)), 4),
                    "catch_rate_tau95": round(float(np.mean(p_c < tau_95)), 4),
                }
            elif np.all(y_c == 1):
                by_cat[c] = {
                    "n": len(c_idx),
                    "gold": "KEEP",
                    "keep_recall_0p5": round(float(np.mean(p_c >= 0.5)), 4),
                    "keep_recall_tau95": round(float(np.mean(p_c >= tau_95)), 4),
                }
            else:
                by_cat[c] = {
                    "n": len(c_idx),
                    "gold": "MIXED",
                    "acc_0p5": round(float(accuracy_score(y_c, (p_c >= 0.5).astype(int))), 4),
                }
        out["by_category"] = by_cat

    return out


def train_and_eval_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_rows: List[Dict[str, Any]],
    return_artifact: bool = False,
):
    """5-fold GroupCV for C -> OOF Platt calibration + Conformal threshold -> test evaluation."""
    splits = make_cv_splits(y_train, groups_train, n_splits=5)

    best_c = C_GRID[0]
    best_oof_auc = -1.0
    best_oof_logits = None
    cv_curve = {}

    for c_val in C_GRID:
        oof_logits = np.zeros(len(y_train), dtype=np.float64)
        for tr_idx, va_idx in splits:
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=c_val,
                            max_iter=2000,
                            solver="lbfgs",
                            class_weight="balanced",
                        ),
                    ),
                ]
            )
            pipe.fit(X_train[tr_idx], y_train[tr_idx])
            oof_logits[va_idx] = pipe.decision_function(X_train[va_idx])
        auc = float(roc_auc_score(y_train, oof_logits))
        cv_curve[str(c_val)] = round(auc, 4)
        if auc > best_oof_auc:
            best_oof_auc = auc
            best_c = c_val
            best_oof_logits = oof_logits

    # Fit Platt calibrator strictly on OOF decision logits
    platt = LogisticRegression(C=1e6, solver="lbfgs")
    platt.fit(best_oof_logits.reshape(-1, 1), y_train)
    oof_probs = platt.predict_proba(best_oof_logits.reshape(-1, 1))[:, 1]

    # Split/OOF conformal threshold targeting >= 95% (and >= 97%) KEEP recall strictly on train_cal
    keep_oof_probs = np.sort(oof_probs[y_train == 1])
    n_k = len(keep_oof_probs)
    idx_95 = max(0, min(n_k - 1, int(math.floor(0.05 * (n_k + 1))) - 1))
    idx_97 = max(0, min(n_k - 1, int(math.floor(0.03 * (n_k + 1))) - 1))
    tau_95 = float(keep_oof_probs[idx_95])
    tau_97 = float(keep_oof_probs[idx_97])

    # Refit final probe on 100% of train_cal
    final_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=best_c,
                    max_iter=2000,
                    solver="lbfgs",
                    class_weight="balanced",
                ),
            ),
        ]
    )
    final_pipe.fit(X_train, y_train)
    test_logits = final_pipe.decision_function(X_test)
    test_probs = platt.predict_proba(test_logits.reshape(-1, 1))[:, 1]

    res = {
        "dim": int(X_train.shape[1]),
        "best_C": best_c,
        "oof_cv_auroc": round(best_oof_auc, 4),
        "oof_keep_recall_at_tau95": round(float(np.mean(oof_probs[y_train == 1] >= tau_95)), 4),
        "oof_drop_rej_at_tau95": round(float(np.mean(oof_probs[y_train == 0] < tau_95)), 4),
        "cv_curve": cv_curve,
        "test": eval_scores_on_test(y_test, test_probs, tau_95, tau_97, test_rows),
    }
    if return_artifact:
        artifact = {
            "pipe": final_pipe,
            "platt": platt,
            "tau_95": tau_95,
            "tau_97": tau_97,
            "best_C": best_c,
            "oof_cv_auroc": round(best_oof_auc, 4),
        }
        return res, test_probs, artifact
    return res, test_probs


def eval_zeroshot_baseline(
    zs_train: np.ndarray,
    y_train: np.ndarray,
    zs_test: np.ndarray,
    y_test: np.ndarray,
    test_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate zero-shot Yes-No logit diff (raw 0-threshold + Platt-calibrated on train_cal)."""
    platt = LogisticRegression(C=1e6, solver="lbfgs")
    platt.fit(zs_train.reshape(-1, 1), y_train)
    p_train = platt.predict_proba(zs_train.reshape(-1, 1))[:, 1]
    p_test = platt.predict_proba(zs_test.reshape(-1, 1))[:, 1]
    keep_p = np.sort(p_train[y_train == 1])
    n_k = len(keep_p)
    tau_95 = float(keep_p[max(0, min(n_k - 1, int(math.floor(0.05 * (n_k + 1))) - 1))])
    tau_97 = float(keep_p[max(0, min(n_k - 1, int(math.floor(0.03 * (n_k + 1))) - 1))])
    raw_acc = float(accuracy_score(y_test, (zs_test >= 0.0).astype(int)))
    return {
        "raw_auroc": round(float(roc_auc_score(y_test, zs_test)), 4),
        "raw_acc_at_0": round(raw_acc, 4),
        "calibrated_test": eval_scores_on_test(y_test, p_test, tau_95, tau_97, test_rows),
    }


def build_error_diagnosis(
    test_rows: List[Dict[str, Any]],
    y_test: np.ndarray,
    probs_test: np.ndarray,
    tau_95: float,
    top_k: int = 8,
) -> Dict[str, Any]:
    """Return worst FPs (DROP predicted KEEP) and worst FNs (KEEP predicted DROP)."""
    fps = []
    fns = []
    for i, r in enumerate(test_rows):
        p = float(probs_test[i])
        prob_txt, _, _, _ = _unwrap_problem_fields(r)
        prob_snip = re.sub(r"\s+", " ", prob_txt.strip())[:160]
        entry = {
            "id": r.get("id", f"row_{i}"),
            "prob_keep": round(p, 4),
            "gold": "KEEP" if y_test[i] == 1 else "DROP",
            "flaw_type": r.get("flaw_type") or r.get("subtype") or r.get("defect_type") or r.get("category") or "",
            "generator": r.get("generator") or r.get("source_dataset") or "",
            "processbench_label": r.get("processbench_label"),
            "n_steps": r.get("n_steps"),
            "final_answer_correct": r.get("final_answer_correct"),
            "problem_snippet": prob_snip,
            "verification_note": str(r.get("verification_note") or r.get("reason") or "")[:200],
        }
        if y_test[i] == 0 and p >= 0.5:
            fps.append(entry)
        elif y_test[i] == 1 and p < 0.5:
            fns.append(entry)

    fps.sort(key=lambda x: -x["prob_keep"])
    fns.sort(key=lambda x: x["prob_keep"])

    # Also list FNs at high-recall tau_95
    fns_tau95 = [
        {
            "id": test_rows[i].get("id", f"row_{i}"),
            "prob_keep": round(float(probs_test[i]), 4),
            "flaw_type": test_rows[i].get("flaw_type") or test_rows[i].get("subtype") or "",
            "generator": test_rows[i].get("generator") or test_rows[i].get("source_dataset") or "",
            "problem_snippet": re.sub(
                r"\s+", " ", _unwrap_problem_fields(test_rows[i])[0].strip()
            )[:140],
        }
        for i in range(len(test_rows))
        if y_test[i] == 1 and float(probs_test[i]) < tau_95
    ]
    fns_tau95.sort(key=lambda x: x["prob_keep"])

    return {
        "n_fp_at_0p5": len(fps),
        "n_fn_at_0p5": len(fns),
        "n_fn_at_tau95": len(fns_tau95),
        "top_fps_drop_kept": fps[:top_k],
        "top_fns_keep_dropped": fns[:top_k],
        "fns_at_tau95": fns_tau95[:top_k],
    }


def main():
    ap = argparse.ArgumentParser(description="D3 Qwen3.5-9B Single-Prefill Linear Probe Benchmark")
    ap.add_argument("--task", choices=["d3a", "d3b"], required=True)
    ap.add_argument("--train", type=Path, default=None)
    ap.add_argument("--test", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", type=str, default=DEFAULT_MLX_MODEL)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--only-embeddings", action="store_true")
    ap.add_argument("--only-qwen9b", action="store_true")
    ap.add_argument("--force-extract", action="store_true")
    ap.add_argument("--save-probe", type=Path, default=None, help="Optional path to save fitted OOF-winner probe pickle")
    args = ap.parse_args()

    if args.task == "d3a":
        train_path = args.train or (ROOT / "data/filter_train/d3a_train_cal.jsonl")
        test_path = args.test or (ROOT / "benchmarks/filter_evals/D3a_sol_correctness_test100.jsonl")
        out_path = args.out or (RESULTS_DIR / "D3a_report.json")
    else:
        train_path = args.train or (ROOT / "data/filter_train/d2_train_cal.jsonl")
        test_path = args.test or (ROOT / "benchmarks/filter_evals/D2_prompt_subtle_test100.jsonl")
        out_path = args.out or (RESULTS_DIR / "D3b_report.json")

    train_rows = load_jsonl(train_path)
    test_rows = load_jsonl(test_path)
    all_rows = train_rows + test_rows
    n_train = len(train_rows)
    n_test = len(test_rows)

    y_train = np.array([extract_binary_label(r) for r in train_rows], dtype=np.int32)
    y_test = np.array([extract_binary_label(r) for r in test_rows], dtype=np.int32)
    groups_train = np.array([extract_group_id(r, i) for i, r in enumerate(train_rows)])

    print(
        f"=== Task {args.task.upper()} | train={n_train} (KEEP={y_train.sum()}, DROP={(1-y_train).sum()}) "
        f"| test={n_test} (KEEP={y_test.sum()}, DROP={(1-y_test).sum()}) ==="
    )

    emb_cache = CACHE_DIR / f"{args.task}_qwen3_emb8b.npz"
    q9_cache = CACHE_DIR / f"{args.task}_qwen35_9b_4bit.npz"

    if args.only_embeddings:
        extract_nebius_embeddings(all_rows, args.task, emb_cache, force=args.force_extract)
        print("Done extracting Nebius embeddings.")
        return

    if args.only_qwen9b:
        extract_qwen9b_features(
            all_rows, args.task, args.model, args.max_tokens, q9_cache, force=args.force_extract
        )
        print("Done extracting Qwen3.5-9B hidden states.")
        return

    # Full pipeline: extract (or load cached) both Qwen3.5-9B hidden states and Qwen3-Embedding-8B
    q9 = extract_qwen9b_features(
        all_rows, args.task, args.model, args.max_tokens, q9_cache, force=args.force_extract
    )
    emb = extract_nebius_embeddings(all_rows, args.task, emb_cache, force=args.force_extract)

    q9_npz = q9["npz"]
    q9_meta = q9["meta"]
    emb_arr = emb["npz"]["embeddings"]

    # 1. Qwen3-Embedding-8B baseline probe
    emb_res, emb_test_probs = train_and_eval_linear_probe(
        emb_arr[:n_train], y_train, groups_train, emb_arr[n_train:], y_test, test_rows
    )

    # 2. Qwen3.5-9B zero-shot Yes/No baseline (zero generation, zero training!)
    zs = q9_npz["zeroshot_logit_diff"]
    zs_res = eval_zeroshot_baseline(zs[:n_train], y_train, zs[n_train:], y_test, test_rows)

    # 3. Qwen3.5-9B layer-by-layer linear probes (last_token, mean_pool, concat)
    target_layers: List[int] = q9_meta["target_layers"]
    layer_results: Dict[str, Any] = {}
    best_single = {"name": "", "oof_auc": -1.0, "test_auc": -1.0, "res": None, "probs": None}

    print("\n--- Layer-by-Layer Linear Probe Results ---")
    print(f"{'Config':28s} | {'OOF AUC':7s} | {'Test AUC':8s} | {'Acc@0.5':7s} | {'F1':6s} | {'Rec@t95':7s} | {'Rej@t95':7s} | {'Subtle@0.5':10s}")
    print("-" * 102)

    for idx in target_layers:
        pct = q9_meta["layer_depths_pct"][str(idx)]
        ltype = q9_meta["layer_types"][str(idx)]
        X_last = q9_npz[f"L{idx}_last"]
        X_mean = q9_npz[f"L{idx}_mean"]
        X_concat = np.concatenate([X_last, X_mean], axis=1)

        layer_entry: Dict[str, Any] = {
            "layer_idx_0based": idx,
            "layer_num_1based": idx + 1,
            "depth_pct": pct,
            "layer_type": ltype,
        }
        for mode, X_all in [("last_token", X_last), ("mean_pool", X_mean), ("concat", X_concat)]:
            res, test_probs, artifact = train_and_eval_linear_probe(
                X_all[:n_train], y_train, groups_train, X_all[n_train:], y_test, test_rows,
                return_artifact=True,
            )
            layer_entry[mode] = res
            t = res["test"]
            sub_s = (
                f"{t['subtle_flaw_metrics']['catch_rate_at_0p5']:.3f}"
                if "subtle_flaw_metrics" in t
                else "  n/a"
            )
            label_name = f"L{idx+1:02d}({pct:4.0f}%,{ltype[:4]})/{mode}"
            print(
                f"{label_name:28s} | {res['oof_cv_auroc']:7.4f} | {t['auroc']:8.4f} | "
                f"{t['symmetric_0p5']['accuracy']:7.4f} | {t['symmetric_0p5']['macro_f1']:6.4f} | "
                f"{t['high_recall_conformal_95']['keep_recall']:7.4f} | "
                f"{t['high_recall_conformal_95']['drop_rejection_rate']:7.4f} | {sub_s:>10s}"
            )
            # Select best model STRICTLY by OOF CV AUROC (zero test leakage!)
            if res["oof_cv_auroc"] > best_single["oof_auc"]:
                best_single = {
                    "name": f"L{idx+1} ({pct:.1f}%, {ltype}) / {mode}",
                    "layer_idx": idx,
                    "mode": mode,
                    "oof_auc": res["oof_cv_auroc"],
                    "test_auc": t["auroc"],
                    "res": res,
                    "probs": test_probs,
                    "artifact": artifact,
                }
        layer_results[f"L{idx+1}_{int(round(pct))}pct"] = layer_entry

    # 4. Multi-layer concat probe (combining upper-half last_token layers: 50%, 65%, 75%, 90%, 100%)
    upper_layers = target_layers[1:]  # skip 25%
    X_multi_last = np.concatenate([q9_npz[f"L{idx}_last"] for idx in upper_layers], axis=1)
    multi_res, multi_probs = train_and_eval_linear_probe(
        X_multi_last[:n_train], y_train, groups_train, X_multi_last[n_train:], y_test, test_rows
    )
    mt = multi_res["test"]
    sub_m = (
        f"{mt['subtle_flaw_metrics']['catch_rate_at_0p5']:.3f}"
        if "subtle_flaw_metrics" in mt
        else "  n/a"
    )
    print(
        f"{'MultiLayer(50-100%)/last':28s} | {multi_res['oof_cv_auroc']:7.4f} | {mt['auroc']:8.4f} | "
        f"{mt['symmetric_0p5']['accuracy']:7.4f} | {mt['symmetric_0p5']['macro_f1']:6.4f} | "
        f"{mt['high_recall_conformal_95']['keep_recall']:7.4f} | "
        f"{mt['high_recall_conformal_95']['drop_rejection_rate']:7.4f} | {sub_m:>10s}"
    )

    et = emb_res["test"]
    sub_e = (
        f"{et['subtle_flaw_metrics']['catch_rate_at_0p5']:.3f}"
        if "subtle_flaw_metrics" in et
        else "  n/a"
    )
    print("-" * 102)
    print(
        f"{'Qwen3-Embedding-8B':28s} | {emb_res['oof_cv_auroc']:7.4f} | {et['auroc']:8.4f} | "
        f"{et['symmetric_0p5']['accuracy']:7.4f} | {et['symmetric_0p5']['macro_f1']:6.4f} | "
        f"{et['high_recall_conformal_95']['keep_recall']:7.4f} | "
        f"{et['high_recall_conformal_95']['drop_rejection_rate']:7.4f} | {sub_e:>10s}"
    )
    zt = zs_res["calibrated_test"]
    sub_z = (
        f"{zt['subtle_flaw_metrics']['catch_rate_at_0p5']:.3f}"
        if "subtle_flaw_metrics" in zt
        else "  n/a"
    )
    print(
        f"{'Qwen3.5-9B ZeroShot Yes/No':28s} | {'n/a':>7s} | {zt['auroc']:8.4f} | "
        f"{zt['symmetric_0p5']['accuracy']:7.4f} | {zt['symmetric_0p5']['macro_f1']:6.4f} | "
        f"{zt['high_recall_conformal_95']['keep_recall']:7.4f} | "
        f"{zt['high_recall_conformal_95']['drop_rejection_rate']:7.4f} | {sub_z:>10s}"
    )

    # Error diagnosis on best single-layer (selected by OOF CV AUROC)
    best_tau95 = best_single["res"]["test"]["high_recall_conformal_95"]["threshold"]
    diag_best = build_error_diagnosis(test_rows, y_test, best_single["probs"], best_tau95)
    diag_emb = build_error_diagnosis(
        test_rows, y_test, emb_test_probs, et["high_recall_conformal_95"]["threshold"]
    )

    report = {
        "task": args.task,
        "train_path": str(train_path.relative_to(ROOT)),
        "test_path": str(test_path.relative_to(ROOT)),
        "n_train": n_train,
        "n_test": n_test,
        "train_class_balance": {"KEEP": int(y_train.sum()), "DROP": int((1 - y_train).sum())},
        "test_class_balance": {"KEEP": int(y_test.sum()), "DROP": int((1 - y_test).sum())},
        "qwen35_9b_extraction": q9_meta,
        "qwen3_emb8b_extraction": emb["meta"],
        "best_single_layer_by_oof_cv": {
            "name": best_single["name"],
            "layer_idx_0based": best_single["layer_idx"],
            "mode": best_single["mode"],
            "metrics": best_single["res"],
        },
        "multi_layer_upper_last_token": multi_res,
        "layer_by_layer": layer_results,
        "qwen3_embedding_8b_baseline": emb_res,
        "qwen35_9b_zeroshot_yes_no": zs_res,
        "error_diagnosis_best_qwen9b": diag_best,
        "error_diagnosis_emb8b": diag_emb,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report -> {out_path}")
    if args.save_probe and best_single.get("artifact") is not None:
        args.save_probe.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "task": args.task,
            "model": q9_meta.get("model", args.model),
            "layer_idx_0based": best_single["layer_idx"],
            "layer_num_1based": best_single["layer_idx"] + 1,
            "mode": best_single["mode"],
            "name": best_single["name"],
            **best_single["artifact"],
        }
        with args.save_probe.open("wb") as f:
            pickle.dump(payload, f)
        print(f"Saved OOF-winner probe -> {args.save_probe} ({best_single['name']})")
    print(
        f"WINNER (selected by OOF CV): {best_single['name']} -> "
        f"Test AUROC={best_single['test_auc']:.4f} vs Qwen3-Embedding-8B AUROC={et['auroc']:.4f} "
        f"(delta={best_single['test_auc'] - et['auroc']:+.4f})"
    )


if __name__ == "__main__":
    main()
