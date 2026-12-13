#!/usr/bin/env python3
"""
D2 Subtle Dirty-Prompt & Bad-GT Filter (Learned Embedding Probe -> Flash LLM Cascade).

Layer 1:
  - Embeds (problem + "\nAnswer: " + answer) via Qwen/Qwen3-Embedding-8B on Nebius Token Factory.
  - Fits L2-regularized LogisticRegression (5-fold Stratified CV to choose C) on 80% of d2_train_cal.jsonl.
  - Fits Platt calibrator + conformal/quantile threshold on held-out 20% calibration fold targeting >= 97% KEEP recall.
  - Saves probe + calibrator + threshold to models/filters/d2_embed_probe.pkl.

Layer 2:
  - DeepSeek-V4.1-Flash-1017 (chat_template_kwargs={"thinking": False}) strict structured prompt + GT audit.
  - Invoked ONLY on Layer 1 survivors (prob_keep >= threshold).

Evaluation:
  - Evaluates Layer 1 alone (AUROC, Recall@Rejection curve, calibrated operating point)
    AND Layer 1 + Layer 2 Cascade on frozen benchmarks/filter_evals/D2_prompt_subtle_test100.jsonl.
  - Writes full structured report to results/filter_evals/D2_report.json.
"""
import argparse
import asyncio
import json
import pickle
import random
import re
import time
from pathlib import Path

import httpx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

ROOT = Path(__file__).resolve().parents[2]
TRAIN_CAL_PATH = ROOT / "data" / "filter_train" / "d2_train_cal.jsonl"
TEST100_PATH = ROOT / "benchmarks" / "filter_evals" / "D2_prompt_subtle_test100.jsonl"
MODEL_OUT_PATH = ROOT / "models" / "filters" / "d2_embed_probe.pkl"
REPORT_OUT_PATH = ROOT / "results" / "filter_evals" / "D2_report.json"

EMBED_URL = "https://api.tokenfactory.nebius.com/v1/embeddings"
EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"
CHAT_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
FLASH_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

TARGET_CAL_KEEP_RECALL = 0.97


def load_env() -> dict:
    env = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()


EMBED_INSTRUCT = (
    "Instruct: Classify whether this math problem and answer is a clean, self-contained, well-posed "
    "contest or Olympiad-level problem with a valid ground-truth answer (KEEP), versus K12/elementary trivia, "
    "missing context/ill-posed statement, wrong/mismatched answer, or garbled OCR/translation (DROP).\nQuery: "
)


def format_embed_plain(inp: dict) -> str:
    prob = (inp.get("problem") or "").strip()
    ans = (inp.get("answer") or "").strip()
    return f"{prob}\nAnswer: {ans}"[:6000]


def format_embed_instruct(inp: dict) -> str:
    prob = (inp.get("problem") or "").strip()
    ans = (inp.get("answer") or "").strip()
    return f"{EMBED_INSTRUCT}{prob}\nAnswer: {ans}"[:6000]


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(norms, 1e-12)).astype(np.float32)


async def embed_dual_view(rows: list, api_key: str, batch_size: int = 32) -> np.ndarray:
    """Dual-view Qwen3-Embedding-8B: [L2(plain(problem+answer)) || L2(instruct(problem+answer))]."""
    plain_texts = [format_embed_plain(r["input"]) for r in rows]
    inst_texts = [format_embed_instruct(r["input"]) for r in rows]
    X_plain, X_inst = await asyncio.gather(
        embed_texts(plain_texts, api_key, batch_size=batch_size),
        embed_texts(inst_texts, api_key, batch_size=batch_size),
    )
    return np.hstack([l2_normalize_rows(X_plain), l2_normalize_rows(X_inst)])


async def embed_texts(texts: list, api_key: str, batch_size: int = 32) -> np.ndarray:
    headers = {"Authorization": f"Bearer {api_key}"}
    sem = asyncio.Semaphore(8)
    limits = httpx.Limits(max_connections=20, max_keepalive_connections=12)

    batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
    results = [None] * len(batches)

    async def run_batch(b_idx: int, batch: list):
        payload = {"model": EMBED_MODEL, "input": batch}
        for attempt in range(6):
            try:
                async with sem:
                    r = await client.post(EMBED_URL, json=payload, timeout=90.0)
                if r.status_code == 200:
                    data = r.json()["data"]
                    data.sort(key=lambda d: d["index"])
                    results[b_idx] = [d["embedding"] for d in data]
                    return
                if r.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(min(15.0, (1.7 ** attempt) + random.uniform(0.1, 0.5)))
                    continue
                raise RuntimeError(f"Embedding HTTP {r.status_code}: {r.text[:250]}")
            except Exception:
                if attempt == 5:
                    raise
                await asyncio.sleep(min(15.0, (1.6 ** attempt) + random.uniform(0.1, 0.5)))

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        await asyncio.gather(*(run_batch(i, b) for i, b in enumerate(batches)))

    flat = [vec for batch in results for vec in batch]
    return np.asarray(flat, dtype=np.float32)


def fit_and_calibrate_layer1(X_all: np.ndarray, y_all: np.ndarray, seed: int = 42) -> dict:
    """
    80/20 stratified train/calibration split on d2_train_cal.jsonl.
    - 5-fold Stratified CV on 80% train to choose L2 LogisticRegression C.
    - Fit final L2 LogisticRegression on full 80% train.
    - Fit Platt calibrator on 20% cal logits + quantile/conformal threshold targeting >= 97% KEEP recall.
    """
    X_tr, X_cal, y_tr, y_cal = train_test_split(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=seed
    )

    c_grid = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = {}

    for c_val in c_grid:
        fold_aucs = []
        for tr_i, va_i in skf.split(X_tr, y_tr):
            pipe = Pipeline([
                ("l2norm", Normalizer(norm="l2")),
                ("clf", LogisticRegression(C=c_val, solver="lbfgs", max_iter=2000, random_state=seed)),
            ])
            pipe.fit(X_tr[tr_i], y_tr[tr_i])
            probs = pipe.predict_proba(X_tr[va_i])[:, 1]
            fold_aucs.append(roc_auc_score(y_tr[va_i], probs))
        cv_scores[c_val] = float(np.mean(fold_aucs))

    best_c = max(cv_scores, key=cv_scores.get)

    best_pipe = Pipeline([
        ("l2norm", Normalizer(norm="l2")),
        ("clf", LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=seed)),
    ])
    best_pipe.fit(X_tr, y_tr)

    # Platt scaling on held-out calibration fold logits
    cal_logits = best_pipe.decision_function(X_cal).reshape(-1, 1)
    platt = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
    platt.fit(cal_logits, y_cal)
    cal_probs = platt.predict_proba(cal_logits)[:, 1]
    cal_auroc = float(roc_auc_score(y_cal, cal_probs))

    # Calibrate highest threshold achieving >= TARGET_CAL_KEEP_RECALL (97%) on held-out calibration KEEP positives
    alpha = 1.0 - TARGET_CAL_KEEP_RECALL
    pos_scores = np.sort(cal_probs[y_cal == 1])
    n_pos = len(pos_scores)
    # Allowing at most floor(n_pos * alpha) misses guarantees empirical recall >= 1 - alpha (e.g. 117/120 = 97.5%)
    max_misses = int(np.floor(n_pos * alpha))
    threshold = float(pos_scores[max_misses])

    cal_preds = (cal_probs >= threshold).astype(int)
    cal_keep_recall = float(np.mean(cal_preds[y_cal == 1] == 1))
    cal_drop_rej = float(np.mean(cal_preds[y_cal == 0] == 0))
    assert cal_keep_recall >= TARGET_CAL_KEEP_RECALL - 1e-9, f"Cal recall {cal_keep_recall} < {TARGET_CAL_KEEP_RECALL}"

    return {
        "pipeline": best_pipe,
        "platt_calibrator": platt,
        "threshold": threshold,
        "best_C": best_c,
        "cv_auroc_by_C": {str(k): round(v, 4) for k, v in cv_scores.items()},
        "best_cv_auroc": round(cv_scores[best_c], 4),
        "cal_auroc": round(cal_auroc, 4),
        "cal_n_total": int(len(y_cal)),
        "cal_n_keep": int(n_pos),
        "cal_n_drop": int(np.sum(y_cal == 0)),
        "cal_allowed_misses": int(max_misses),
        "cal_keep_recall": round(cal_keep_recall, 4),
        "cal_drop_rejection": round(cal_drop_rej, 4),
        "target_cal_keep_recall": TARGET_CAL_KEEP_RECALL,
        "embed_model": EMBED_MODEL,
        "train_n": int(len(y_tr)),
    }


def predict_layer1_probs(artifact: dict, X: np.ndarray) -> np.ndarray:
    logits = artifact["pipeline"].decision_function(X).reshape(-1, 1)
    return artifact["platt_calibrator"].predict_proba(logits)[:, 1]


LAYER2_SYS_PROMPT = r"""You are a strict, forensic Olympiad-mathematics dataset auditor (Layer 2 precision verifier).
Given a math problem, its question_type ("short_answer" or "proof"), and its ground-truth answer (empty for proof problems), run a thorough 7-point audit and return ONLY valid JSON.

Perform EVERY check strictly — NEVER rationalize away missing definitions, undefined GT symbols, unanswered sub-parts, or corrupted notation!

CHECK 1 — `all_objects_defined` (bool):
- List every geometric point, polygon, grid, variable, operator, or external reference used in the problem.
- Set FALSE if ANY point/shape/variable/operator is referenced without an explicit definition (do NOT invent or guess unstated positions like "presumably on side XY"!), if MCQ options are missing ("which of the following" with no choices), or if a grid/table/diagram layout needed to solve the problem is absent.

CHECK 2 — `unique_and_consistent_problem` (bool):
- Set FALSE if the problem is under-specified or admits different answers depending on unstated choices: e.g., missing initial condition in a recurrence, unstated geometric configuration (how two shapes overlap, which angle is 90 degrees, which orientation of an inscribed figure), underdetermined word problem with a free variable, or an impossible/typo hypothesis (check inequalities against domain restrictions, e.g., a sum of two positive terms forced < 1 when one can be arbitrarily large).

CHECK 3 — `text_and_latex_clean` (bool):
- Set FALSE if ANY part of the prompt has OCR corruption, garbled function/symbol names, broken/malformed LaTeX arrays or notation, bullet hyphens turned into minus signs making an equation false, stripped formulas leaving blank clauses, dropped options, leaked translation instructions/foreign commentary, truncated text, or mathematical nonsense (e.g. probabilities > 1 or placeholder text).
- NOTE: Standard AoPS/forum BBCode or LaTeX macros such as `\plus{}`, `\equal{}`, `[i]`, `[b]`, `[list]`, `[*]` are benign source markup, NOT OCR corruption — keep `text_and_latex_clean = true` for those.

CHECK 4 — `contest_difficulty` (bool):
- Set FALSE for routine K12 / middle-school / elementary plug-and-chug trivia (1-step substitution, basic algebra/log/modulus/perimeter/area plug-and-chug, basic vocabulary MCQs, trivial counting or ordering puzzles).
- Set TRUE for genuine contest / AMC-hard / AIME / Olympiad / Putnam / undergraduate problems.
- CRITICAL: Short 1-2 sentence Diophantine equations, Putnam integrals/limits/trig/combinatorics, minimax approximations, extremal graph theory, or Olympiad proofs are HIGH difficulty -> TRUE!

CHECK 5 — `gt_symbols_all_in_prompt` (bool; ALWAYS true if question_type == "proof"):
- For short_answer: list EVERY FREE symbolic variable/parameter appearing in GROUND_TRUTH_ANSWER (excluding standard constants/functions like pi, e, i, sin, cos, log, Gamma, zeta, Z, R, N, and BOUND/QUANTIFIED variables explicitly introduced inside the GT itself via phrases like "where <var> is an integer...", "for any/all <var> in ...", summation indices, or set-builder notation "{... | ...}").
- Set FALSE ONLY if the GT uses a genuinely FREE/UNQUANTIFIED symbol/variable that is neither defined in the prompt nor explicitly introduced/quantified inside the GT (e.g., naming a set's cardinality n, prime factorization symbols p_i/r_i, or unrelated letters a,b,d without defining them anywhere — NEVER excuse truly free undefined symbols as "implicitly defined"!).

CHECK 6 — `gt_answers_all_asked_parts` (bool; ALWAYS true if question_type == "proof"):
- List EVERY distinct quantity/question the prompt asks to find (e.g. ["largest value of a", "the limit"], or ["closed form", "convergence domain"]).
- Set FALSE if GT omits ANY asked part, gives a single number when a range/interval is requested, gives a number instead of Yes/No, or gives the wrong type/magnitude (explicitly COUNT DIGITS if a specific digit-count integer is asked — e.g. a 10-digit number is NOT a 5-digit integer!).

CHECK 7 — `gt_math_verified` (bool; ALWAYS true if question_type == "proof"):
- For short_answer: perform ONLY fast, airtight sanity checks that cannot suffer from mental-arithmetic errors:
  (a) Trivial termwise upper/lower bound (e.g. a sum of bounded trig terms cannot exceed the sum of termwise maxima).
  (b) Direct small-integer counterexample when the prompt asks for "all solutions / all integers / all pairs" (e.g. plug ONE explicit small pair/integer directly into the prompt's equation or divisibility/partition condition to see if it satisfies the prompt while missing from GT, OR plug a trivial index like k=0 into a formula GT that omitted a coprimality/index restriction).
  (c) Elementary definitional error (e.g. wrong complex conjugate).
- Set FALSE ONLY when you exhibit an airtight, directly verified contradiction (a simple bound violation, an explicit small-integer counterexample checked by arithmetic, an omitted index restriction, or a basic definitional error).
- CRITICAL: NEVER set FALSE by trying to solve or re-derive a hard Olympiad/Putnam/graduate problem from scratch in 2 sentences (e.g., 3D volumes of revolution, extremal graph/Turán numbers, multi-term trig extrema, complicated geometry radicals, integrals, or module/CRT decompositions — note that CRT direct-sum decompositions over coprime ideals are isomorphic and valid!). If no simple, airtight contradiction is directly verified, keep `gt_math_verified = true`.

Return ONLY valid JSON with these exact keys:
{
  "prompt_undefined_or_ambiguous": [string],
  "asked_quantities": [string],
  "gt_undefined_symbols": [string],
  "math_and_type_check": "2-4 concise sentences explicitly checking digit counts, bounds, small-case counterexamples, and whether every asked quantity is answered.",
  "all_objects_defined": true|false,
  "unique_and_consistent_problem": true|false,
  "text_and_latex_clean": true|false,
  "contest_difficulty": true|false,
  "gt_symbols_all_in_prompt": true|false,
  "gt_answers_all_asked_parts": true|false,
  "gt_math_verified": true|false,
  "flags": [string],
  "decision": "KEEP"|"DROP"
}
Allowed flags (empty iff all 7 booleans are true): ["k12_trivial", "missing_context_or_ill_posed", "wrong_or_mismatched_gt", "garbled_ocr_or_translation"]."""


def parse_json_obj(txt: str):
    txt = txt.strip()
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


BOOL_KEYS = [
    "all_objects_defined",
    "unique_and_consistent_problem",
    "text_and_latex_clean",
    "contest_difficulty",
    "gt_symbols_all_in_prompt",
    "gt_answers_all_asked_parts",
    "gt_math_verified",
]


async def run_layer2_audit(survivors: list, api_key: str) -> dict:
    """Invoke DeepSeek-V4.1-Flash-1017 ONLY on Layer 1 survivors."""
    headers = {"Authorization": f"Bearer {api_key}"}
    sem = asyncio.Semaphore(24)
    limits = httpx.Limits(max_connections=40, max_keepalive_connections=24)

    async def audit_one(client, row: dict):
        inp = row["input"]
        qtype = inp["question_type"]
        ans_str = inp["answer"] if inp["answer"] else "(none - proof problem)"
        user_msg = (
            f"QUESTION_TYPE: {qtype}\n"
            f"PROBLEM:\n{inp['problem'][:2500]}\n\n"
            f"GROUND_TRUTH_ANSWER:\n{ans_str[:700]}"
        )
        payload = {
            "model": FLASH_MODEL,
            "messages": [
                {"role": "system", "content": LAYER2_SYS_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": 550,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": False},
        }
        for attempt in range(5):
            try:
                async with sem:
                    r = await client.post(CHAT_URL, json=payload, timeout=55.0)
                if r.status_code == 200:
                    content = r.json()["choices"][0]["message"]["content"] or ""
                    parsed = parse_json_obj(content)
                    if parsed and all(isinstance(parsed.get(k), bool) for k in BOOL_KEYS):
                        # For proof problems, GT checks are automatically True
                        if qtype == "proof":
                            parsed["gt_symbols_all_in_prompt"] = True
                            parsed["gt_answers_all_asked_parts"] = True
                            parsed["gt_math_verified"] = True
                        all_ok = all(parsed[k] for k in BOOL_KEYS)
                        parsed["decision"] = "KEEP" if all_ok else "DROP"
                        return row["id"], parsed
                if r.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(min(12.0, (1.6 ** attempt) + random.uniform(0.1, 0.5)))
                    continue
            except Exception:
                await asyncio.sleep(min(10.0, (1.5 ** attempt) + random.uniform(0.1, 0.5)))
        return row["id"], {"decision": "KEEP", "flags": ["l2_error"], "math_and_type_check": "API error fallback"}

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        res = await asyncio.gather(*(audit_one(client, row) for row in survivors))
    return dict(res)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    drop_rej = tn / max(1, tn + fp)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    acc = (tp + tn) / max(1, len(y_true))
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "precision": round(prec, 4),
        "keep_recall": round(rec, 4),
        "drop_rejection": round(drop_rej, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
    }


def recall_at_rejection_table(y_true: np.ndarray, probs: np.ndarray) -> list:
    neg_scores = np.sort(probs[y_true == 0])
    pos_scores = probs[y_true == 1]
    table = []
    for target_rej in [0.20, 0.30, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]:
        idx = int(np.ceil(target_rej * len(neg_scores))) - 1
        idx = max(0, min(len(neg_scores) - 1, idx))
        thr = float(neg_scores[idx]) + 1e-12
        actual_rej = float(np.mean(probs[y_true == 0] < thr))
        keep_rec = float(np.mean(pos_scores >= thr))
        table.append({
            "target_drop_rejection": target_rej,
            "actual_drop_rejection": round(actual_rej, 4),
            "keep_recall": round(keep_rec, 4),
            "threshold": round(thr, 6),
        })
    return table


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed-cache", type=str, default="", help="Optional .npz cache path for embeddings")
    args = parser.parse_args()

    t0 = time.time()
    env = load_env()
    api_key = env["NEBIUS_TOKEN_FACTORY"]

    # 1. Load train/cal and frozen test100, and assert ZERO overlap
    train_rows = [json.loads(l) for l in TRAIN_CAL_PATH.open()]
    test_rows = [json.loads(l) for l in TEST100_PATH.open()]

    test_exact = {r["input"]["problem"].strip() for r in test_rows}
    test_norm = {norm_text(r["input"]["problem"]) for r in test_rows}
    overlap_exact = sum(1 for r in train_rows if r["input"]["problem"].strip() in test_exact)
    overlap_norm = sum(1 for r in train_rows if norm_text(r["input"]["problem"]) in test_norm)
    assert overlap_exact == 0 and overlap_norm == 0, f"LEAKAGE DETECTED: exact={overlap_exact}, norm={overlap_norm}"
    print(f"Loaded train_cal={len(train_rows)}, test100={len(test_rows)} | verified 0 exact & 0 normalized overlap.")

    # 2. Embed train_cal and test100 via dual-view Qwen/Qwen3-Embedding-8B
    t_emb = time.time()
    cache_p = Path(args.embed_cache) if args.embed_cache else None
    if cache_p and cache_p.exists():
        npz = np.load(cache_p)
        X_train_all, X_test = npz["X_train_all"], npz["X_test"]
        print(f"Loaded cached embeddings from {cache_p}: train={X_train_all.shape}, test={X_test.shape}")
    else:
        print(f"Embedding {len(train_rows)} train_cal + {len(test_rows)} test100 dual-view via {EMBED_MODEL}...")
        X_train_all = await embed_dual_view(train_rows, api_key, batch_size=32)
        X_test = await embed_dual_view(test_rows, api_key, batch_size=32)
        print(f"Embeddings ready: train={X_train_all.shape}, test={X_test.shape} ({time.time()-t_emb:.1f}s)")
        if cache_p:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_p, X_train_all=X_train_all, X_test=X_test)

    y_train_all = np.array([1 if r["label"] == "KEEP" else 0 for r in train_rows], dtype=int)
    y_test = np.array([1 if r["gold_label"] == "KEEP" else 0 for r in test_rows], dtype=int)

    # 3. Fit & calibrate Layer 1 strictly on d2_train_cal.jsonl (ZERO peeking at test100!)
    artifact = fit_and_calibrate_layer1(X_train_all, y_train_all, seed=42)
    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_OUT_PATH.open("wb") as f:
        pickle.dump(artifact, f)
    print(
        f"Saved Layer 1 probe -> {MODEL_OUT_PATH} | best_C={artifact['best_C']} "
        f"cv_AUROC={artifact['best_cv_auroc']} cal_AUROC={artifact['cal_auroc']} "
        f"thr={artifact['threshold']:.5f} (cal KEEP rec={artifact['cal_keep_recall']:.3f}, cal DROP rej={artifact['cal_drop_rejection']:.3f})"
    )

    # 4. Evaluate Layer 1 alone on frozen test100
    test_probs = predict_layer1_probs(artifact, X_test)
    l1_auroc = float(roc_auc_score(y_test, test_probs))
    l1_preds = (test_probs >= artifact["threshold"]).astype(int)
    l1_metrics = compute_metrics(y_test, l1_preds)
    rar_table = recall_at_rejection_table(y_test, test_probs)

    print(
        f"\n[Layer 1 on test100] AUROC={l1_auroc:.4f} | "
        f"KEEP Recall={l1_metrics['keep_recall']*100:.1f}% ({l1_metrics['tp']}/50) | "
        f"DROP Rejection={l1_metrics['drop_rejection']*100:.1f}% ({l1_metrics['tn']}/50) | "
        f"Precision={l1_metrics['precision']*100:.1f}%"
    )

    # 5. Run Layer 2 ONLY on Layer 1 survivors
    survivors = [row for row, pred in zip(test_rows, l1_preds) if pred == 1]
    print(f"Invoking Layer 2 ({FLASH_MODEL}) ONLY on {len(survivors)}/{len(test_rows)} Layer 1 survivors...")
    t_l2 = time.time()
    l2_results = await run_layer2_audit(survivors, api_key)
    print(f"Layer 2 complete in {time.time()-t_l2:.1f}s")

    cascade_preds = np.zeros(len(test_rows), dtype=int)
    per_row_out = []
    for i, row in enumerate(test_rows):
        rid = row["id"]
        l1_surv = int(l1_preds[i])
        l2_info = l2_results.get(rid)
        if l1_surv == 1:
            final_pred = 1 if (l2_info and l2_info.get("decision") == "KEEP") else 0
        else:
            final_pred = 0
        cascade_preds[i] = final_pred
        failed_checks = [k for k in BOOL_KEYS if l2_info and l2_info.get(k) is False] if l2_info else []
        per_row_out.append({
            "id": rid,
            "source_dataset": row["source_dataset"],
            "subtype": row["subtype"],
            "gold_label": row["gold_label"],
            "l1_prob_keep": round(float(test_probs[i]), 6),
            "l1_pred": "KEEP" if l1_surv == 1 else "DROP",
            "l2_invoked": bool(l1_surv == 1),
            "l2_decision": l2_info.get("decision") if l2_info else None,
            "l2_failed_checks": failed_checks if l2_info else None,
            "l2_flags": l2_info.get("flags") if l2_info else None,
            "l2_verification": l2_info.get("math_and_type_check") if l2_info else None,
            "cascade_pred": "KEEP" if final_pred == 1 else "DROP",
        })

    cascade_metrics = compute_metrics(y_test, cascade_preds)
    print(
        f"[Cascade L1+L2 on test100] Precision={cascade_metrics['precision']*100:.1f}% | "
        f"Recall={cascade_metrics['keep_recall']*100:.1f}% | "
        f"DROP Rejection={cascade_metrics['drop_rejection']*100:.1f}% | "
        f"F1={cascade_metrics['f1']*100:.1f}% | "
        f"TP={cascade_metrics['tp']} FP={cascade_metrics['fp']} FN={cascade_metrics['fn']} TN={cascade_metrics['tn']}"
    )

    subtype_breakdown = {}
    for st in sorted({r["subtype"] for r in per_row_out}):
        sub = [r for r in per_row_out if r["subtype"] == st]
        subtype_breakdown[st] = {
            "n": len(sub),
            "gold": sub[0]["gold_label"],
            "l1_keep": sum(1 for r in sub if r["l1_pred"] == "KEEP"),
            "l1_drop": sum(1 for r in sub if r["l1_pred"] == "DROP"),
            "cascade_keep": sum(1 for r in sub if r["cascade_pred"] == "KEEP"),
            "cascade_drop": sum(1 for r in sub if r["cascade_pred"] == "DROP"),
        }

    fps = [r for r in per_row_out if r["gold_label"] == "DROP" and r["cascade_pred"] == "KEEP"]
    fns = [r for r in per_row_out if r["gold_label"] == "KEEP" and r["cascade_pred"] == "DROP"]
    l1_fns = [r for r in per_row_out if r["gold_label"] == "KEEP" and r["l1_pred"] == "DROP"]

    gate_l1_pass = (l1_metrics["keep_recall"] >= 0.96) and (l1_metrics["drop_rejection"] >= 0.45)
    gate_cascade_pass = (cascade_metrics["precision"] >= 0.92) and (cascade_metrics["keep_recall"] >= 0.92)

    report = {
        "benchmark": str(TEST100_PATH),
        "train_cal": str(TRAIN_CAL_PATH),
        "model_path": str(MODEL_OUT_PATH),
        "overlap_check": {"exact": overlap_exact, "normalized": overlap_norm},
        "embed_model": EMBED_MODEL,
        "flash_model": FLASH_MODEL,
        "train_cal_summary": {
            "n_total": len(train_rows),
            "n_keep": int(np.sum(y_train_all == 1)),
            "n_drop": int(np.sum(y_train_all == 0)),
            "train_split_n": artifact["train_n"],
            "cal_split_n": artifact["cal_n_total"],
            "best_C": artifact["best_C"],
            "cv_auroc_by_C": artifact["cv_auroc_by_C"],
            "best_cv_auroc": artifact["best_cv_auroc"],
            "cal_auroc": artifact["cal_auroc"],
            "calibrated_threshold": round(artifact["threshold"], 6),
            "cal_keep_recall": artifact["cal_keep_recall"],
            "cal_drop_rejection": artifact["cal_drop_rejection"],
        },
        "layer1_test100": {
            "auroc": round(l1_auroc, 4),
            "threshold": round(artifact["threshold"], 6),
            "metrics": l1_metrics,
            "recall_at_rejection": rar_table,
            "l1_false_negatives": [r["id"] for r in l1_fns],
        },
        "cascade_test100": {
            "l2_invoked_count": len(survivors),
            "l2_compute_saved_pct": round(100.0 * (1.0 - len(survivors) / len(test_rows)), 1),
            "metrics": cascade_metrics,
            "false_positives": fps,
            "false_negatives": fns,
        },
        "subtype_breakdown": subtype_breakdown,
        "acceptance_gate": {
            "layer1_pass": gate_l1_pass,
            "layer1_criteria": "KEEP Recall >= 96% AND DROP Rejection >= 45%",
            "cascade_pass": gate_cascade_pass,
            "cascade_criteria": "Precision >= 92% AND Recall >= 92%",
            "all_passed": bool(gate_l1_pass and gate_cascade_pass),
        },
        "per_row": per_row_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    REPORT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved full report -> {REPORT_OUT_PATH}")
    print("Acceptance Gate:", report["acceptance_gate"])
    print("\nSubtype breakdown:")
    for st, info in subtype_breakdown.items():
        print(f"  {st:30s} n={info['n']:2d} ({info['gold']:4s}) | L1 keep={info['l1_keep']:2d} drop={info['l1_drop']:2d} | Cascade keep={info['cascade_keep']:2d} drop={info['cascade_drop']:2d}")
    print(f"\nCascade FPs ({len(fps)}): {[r['id'] for r in fps]}")
    print(f"Cascade FNs ({len(fns)}): {[r['id'] for r in fns]}")


if __name__ == "__main__":
    asyncio.run(main())
