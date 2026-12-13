#!/usr/bin/env python3
"""High-throughput async evaluator for Google DeepMind's IMO-Bench v2.

Supports multi-endpoint data-parallel vLLM inference (e.g. 1 replica per H200 GPU)
for maximum throughput, resumable JSONL outputs, 3-seed competition reporting,
and token/loop/truncation telemetry.

Suites:
  - answer  : IMO-AnswerBench v2 (400 problems, exact + SymPy equivalence grading)
  - grading : IMO-GradingBench   (1000 human-graded proofs -> 0-7 MAE, Spearman/Pearson, category acc)
  - proof   : IMO-ProofBench v2  (60 problems: 30 Basic + 30 Advanced; optional LLM autograding
              using official IMO-Bench grading guidelines + reference solutions)

Example:
  python3 evals/imobench/run_imobench.py \
    --suite answer,grading,proof \
    --model thinkingmachines/Inkling-2-Mini \
    --base-urls http://localhost:8000/v1 \
    --concurrency 64 \
    --seeds 42
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "benchmarks" / "imobench"

ANSWER_SYSTEM_PROMPT = (
    "You are an expert Olympiad mathematician. Solve the problem rigorously, clearly, and without redundant loops. "
    "Put ONLY the final simplified answer inside \\boxed{}."
)

PROOF_SYSTEM_PROMPT = (
    "You are an expert International Mathematical Olympiad (IMO) mathematician. "
    "Write a complete, rigorous, self-contained mathematical proof. "
    "State every lemma, case split, and boundary condition explicitly. "
    "Do not skip steps or rely on hand-waving. If the problem asks to find all objects "
    "satisfying a condition, prove both that your candidates work and that no others exist."
)

GRADING_SYSTEM_PROMPT = (
    "You are an official International Mathematical Olympiad (IMO) coordinator and proof grader. "
    "Grade the candidate's proof strictly according to the reference solution and grading guidelines. "
    "Output a valid JSON object at the end of your response inside ```json ... ``` with keys:\n"
    '  "points": integer from 0 to 7,\n'
    '  "reward": one of "Incorrect", "Partial", "Almost", "Correct",\n'
    '  "brief_reason": concise 1-2 sentence explanation of key errors or completeness.\n'
    "Official IMO-GradingBench scoring map: 0 -> Incorrect, 1-3 -> Partial, 4-6 -> Almost, 7 -> Correct."
)


def points_to_reward(pts: int) -> str:
    if pts <= 0:
        return "Incorrect"
    if pts <= 3:
        return "Partial"
    if pts <= 6:
        return "Almost"
    return "Correct"


def detect_repetition_loop(text: str, ngram: int = 12, min_repeats: int = 4) -> bool:
    """Detect degenerate exact repetition loops (e.g., stuck reasoning loops)."""
    words = text.split()
    if len(words) < ngram * min_repeats:
        return False
    counts = Counter(tuple(words[i : i + ngram]) for i in range(0, len(words) - ngram + 1, 3))
    return any(c >= min_repeats for c in counts.values())


def extract_boxed(text: str) -> str:
    """Extract the last non-empty \\boxed{...} expression, handling nested braces."""
    if not text:
        return ""
    found: list[str] = []
    pos = 0
    while True:
        idx = text.find("\\boxed{", pos)
        if idx == -1:
            break
        start = idx + len("\\boxed{")
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            val = text[start : i - 1].strip()
            if val and val not in ("...", "\\dots", "\\ldots"):
                found.append(val)
            pos = i
        else:
            val = text[start:].strip()
            if val and val not in ("...", "\\dots", "\\ldots"):
                found.append(val)
            break
    if found:
        return found[-1]
    # Fallback: look for "Final Answer:" line
    m = re.findall(r"(?:final\s+answer|answer)\s*[:=]\s*(.+)", text, flags=re.I)
    return m[-1].strip().strip("$").rstrip(".") if m else ""


def normalize_math_str(s: str) -> str:
    s = s.strip().rstrip(".")
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\!", "").replace("\\ ", " ")
    s = s.replace("\\quad", " ").replace("\\qquad", " ")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Fix shorthand LaTeX: \sqrt2 -> \sqrt{2}, \frac12 -> \frac{1}{2}, \log_{2} -> \log_2
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"_\{([0-9a-zA-Z])\}", r"_\1", s)
    s = re.sub(r"\^\{([0-9a-zA-Z])\}", r"^\1", s)
    # Normalize common parity phrasings: "n is odd" / "odd n" / "all odd positive integers" -> "__parity_odd__"
    s_low_sp = re.sub(r"\s+", " ", s.lower()).strip().rstrip(".")
    m_par = re.fullmatch(
        r"(?:all\s+)?(?:positive\s+|natural\s+|integer\s+)?(?:(odd|even)(?:\s+(?:positive|natural|integers?))*(?:\s+[a-z])?|([a-z])\s+(?:is\s+|are\s+)?(odd|even))",
        s_low_sp,
    )
    if m_par:
        par = m_par.group(1) or m_par.group(3)
        return f"__parity_{par}__"
    # Strip trailing degree symbol: 72^\circ / 72° -> 72
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    s = s.replace("°", "")
    # Strip leading variable assignment or membership like "n=0,2,6" or "r\in\{...\}"
    s = re.sub(r"^[a-zA-Z]\s*(=|\\in)\s*", "", s)
    # Unwrap outer set braces \{...\} if present
    s = s.strip()
    if s.startswith("\\{") and s.endswith("\\}"):
        s = s[2:-2].strip()
    elif s.startswith("{") and s.endswith("}"):
        s = s[1:-1].strip()
    s = s.replace("−", "-").replace("–", "-")
    s = re.sub(r"\\pi(?![a-zA-Z])", "(pi)", s)
    # Preserve multiplication between an exponentiated factor and a following digit (e.g. "3^6 7^2 11^2" -> "3^6*7^2*11^2")
    s = re.sub(r"(\^(?:\{[^{}]+\}|[0-9a-zA-Z]))\s+(?=[0-9])", r"\1*", s)
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def _is_safe_sympy_expr(cur: str) -> bool:
    """Fast AST guard preventing SymPy/Python big-int or nested-exponent DoS hangs (e.g. 3**67**211**2)."""
    import ast

    if not cur or len(cur) > 250 or cur.count("**") > 10:
        return False
    try:
        tree = ast.parse(cur, mode="eval")
    except SyntaxError:
        return False

    nodes = list(ast.walk(tree))
    if len(nodes) > 120:
        return False

    def _const_num(node: ast.AST) -> float | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _const_num(node.operand)
            if v is not None:
                return -v if isinstance(node.op, ast.USub) else v
        return None

    allowed_calls = {"sqrt", "sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan", "log", "ln", "exp", "abs", "Abs", "Rational", "floor", "ceiling", "factorial"}
    for node in nodes:
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in allowed_calls):
                return False
            if node.func.id == "factorial" and node.args:
                v = _const_num(node.args[0])
                if v is None or v < 0 or v > 100:
                    return False
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            # Reject chained/tower powers (e.g. a ** (b ** c) or (a ** b) ** c with large exponents)
            if any(isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow) for sub in ast.walk(node.right)):
                return False
            exp_v = _const_num(node.right)
            if exp_v is not None:
                if abs(exp_v) > 5000:
                    return False
                base_v = _const_num(node.left)
                if base_v is not None and abs(base_v) > 1:
                    import math
                    if abs(exp_v) * math.log2(abs(base_v)) > 20000:
                        return False
    return True


def _to_sympy(expr: str):
    import sympy as sp

    # Handle ratio notation like "4:3" or "2:1"
    if re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?:-?[0-9]+(?:\.[0-9]+)?", expr):
        a, b = expr.split(":")
        return sp.Rational(a) / sp.Rational(b)
    if len(expr) > 250:
        raise ValueError("Expression too long for SymPy")
    # Repeatedly expand nested powers ^{a}, \sqrt{a}, and fractions \frac{a}{b} (including shorthand \frac{...}2)
    prev = None
    cur = expr
    for _ in range(16):
        if cur == prev:
            break
        prev = cur
        cur = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", cur)
        cur = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", cur)
        cur = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", cur)
        cur = re.sub(r"\\frac\{([^{}]+)\}([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"((\1)/(\2))", cur)
        cur = re.sub(r"\\frac([0-9a-zA-Z])\{([^{}]+)\}", r"((\1)/(\2))", cur)
    cur = cur.replace("{", "(").replace("}", ")")
    cur = cur.replace("^", "**")
    cur = re.sub(r"\\pi\b", "(pi)", cur)
    cur = cur.replace("\\cdot", "*").replace("\\times", "*")
    # Implicit multiplication like 9sqrt(3), 50A, (50/39)A, (pi)l, 2^n(n-2)
    cur = re.sub(r"(\d)(sqrt|pi|[a-zA-Z]|\()", r"\1*\2", cur)
    cur = re.sub(r"(\))([a-zA-Z0-9\(])", r"\1*\2", cur)
    cur = re.sub(r"(?<![a-zA-Z])([a-zA-Z])\(", r"\1*(", cur)
    if not _is_safe_sympy_expr(cur):
        raise ValueError("Unsafe or overly complex SymPy expression")
    return sp.sympify(cur)


def _expand_pm_parts(parts: list[str]) -> list[str]:
    out: list[str] = []
    for p in parts:
        if p.startswith("\\pm"):
            rest = p[3:]
            out.extend([rest, "-" + rest])
        elif p.startswith("±"):
            rest = p[1:]
            out.extend([rest, "-" + rest])
        else:
            out.append(p)
    return out


def _single_var_func_match(pred: str, gold: str) -> bool:
    """Alpha-equivalent match for single-variable function definitions like g(m)=m-1 vs g(n)=n-1."""
    mp = re.fullmatch(r"([a-zA-Z])\(([a-zA-Z])\)=(.+)", pred)
    mg = re.fullmatch(r"([a-zA-Z])\(([a-zA-Z])\)=(.+)", gold)
    if not (mp and mg) or mp.group(1) != mg.group(1):
        return False
    vp, vg = mp.group(2), mg.group(2)
    try:
        import sympy as sp

        ep = _to_sympy(mp.group(3)).subs(sp.Symbol(vp), sp.Symbol(vg))
        eg = _to_sympy(mg.group(3))
        return bool(sp.simplify(ep - eg) == 0)
    except Exception:
        return False


def _equation_scale_match(pred: str, gold: str) -> bool:
    """Check if two equations L1=R1 and L2=R2 are equivalent up to nonzero constant scaling (e.g. x^2-y^2/3=1 vs 3x^2-y^2=3)."""
    if pred.count("=") != 1 or gold.count("=") != 1:
        return False
    pl, pr = pred.split("=", 1)
    gl, gr = gold.split("=", 1)
    try:
        import sympy as sp

        ep = sp.simplify(_to_sympy(pl) - _to_sympy(pr))
        eg = sp.simplify(_to_sympy(gl) - _to_sympy(gr))
        if ep == 0 or eg == 0 or ep.free_symbols != eg.free_symbols:
            return False
        ratio = sp.simplify(ep / eg)
        return bool(ratio.is_number and ratio != 0)
    except Exception:
        return False


def answers_match(pred_raw: str, gold_raw: str) -> bool:
    pred = normalize_math_str(pred_raw)
    gold = normalize_math_str(gold_raw)
    if not pred:
        return False
    if pred == gold or pred.lower() == gold.lower():
        return True
    # Single-variable function alpha-renaming: g(m)=m-1 == g(n)=n-1
    if _single_var_func_match(pred, gold):
        return True
    # Equation equivalence up to nonzero constant factor: x^2-y^2/3=1 == 3x^2-y^2=3
    if _equation_scale_match(pred, gold):
        return True
    # If gold has no '=', allow pred of form 'LHS = RHS' by comparing RHS
    if "=" not in gold and "=" in pred:
        rhs = pred.rsplit("=", 1)[-1]
        if rhs and answers_match(rhs, gold):
            return True
    # Compare comma-separated lists/sets element-wise (order-insensitive for non-tuples)
    is_tuple = (gold.startswith("(") and gold.endswith(")")) or (pred.startswith("(") and pred.endswith(")"))
    if ("," in pred or "\\pm" in pred or "±" in pred) and "," in gold and not is_tuple:
        from itertools import permutations

        p_parts = _expand_pm_parts([p.strip() for p in pred.split(",") if p.strip()])
        g_parts = _expand_pm_parts([g.strip() for g in gold.split(",") if g.strip()])
        if len(p_parts) == len(g_parts):
            if all(answers_match(p, g) for p, g in zip(p_parts, g_parts)):
                return True
            if len(p_parts) <= 6:
                for perm in permutations(p_parts):
                    if all(answers_match(p, g) for p, g in zip(perm, g_parts)):
                        return True
    # Optional SymPy numeric/symbolic equivalence check
    try:
        import sympy as sp

        p_expr = _to_sympy(pred)
        g_expr = _to_sympy(gold)
        if sp.simplify(p_expr - g_expr) == 0:
            return True
    except Exception:
        pass
    return False


_OPEN_FORM_RE = re.compile(
    r"(?:\\in\b|\\pmod|\\equiv|\\begin\{cases\}|\\exists|\\forall|\\neq|\\ge|\\le|"
    r"\bif\b|\ball\b|\bfor\b|\bsuch\b|\botherwise\b|\bwhere\b|\band\b|\bor\b|\bmod\b|:)",
    re.I,
)
_REFUSAL_RE = re.compile(r"^(?:\\emptyset|\\varnothing|none|no\s+such|no\s+values|impossible)", re.I)


def grade_decision_tree(pred_raw: str, gold_raw: str) -> tuple[str, str]:
    """Deterministic 4-stage grading router returning (verdict, reason).

    verdict in {'DEFINITELY_RIGHT', 'DEFINITELY_WRONG', 'ROUTE_TO_LLM_JUDGE'}.
    """
    pred_s = (pred_raw or "").strip()
    gold_s = (gold_raw or "").strip()
    if not pred_s:
        return "DEFINITELY_WRONG", "empty_prediction"
    if answers_match(pred_s, gold_s):
        return "DEFINITELY_RIGHT", "symbolic_match"

    # Stage 2: If both parse cleanly in SymPy with identical symbols and neither is open-form prose/cases
    pred_n = normalize_math_str(pred_s)
    gold_n = normalize_math_str(gold_s)
    if not _OPEN_FORM_RE.search(pred_s) and not _OPEN_FORM_RE.search(gold_s) and "=" not in pred_n and "=" not in gold_n:
        try:
            import sympy as sp

            pe = _to_sympy(pred_n)
            ge = _to_sympy(gold_n)
            if pe.free_symbols == ge.free_symbols:
                diff = sp.simplify(pe - ge)
                if diff != 0:
                    return "DEFINITELY_WRONG", "sympy_proven_unequal"
        except Exception:
            pass

    # Stage 3: Gold is a plain numeric/closed-form constant, while pred is a refusal ("none", "\emptyset")
    try:
        import sympy as sp

        ge_only = _to_sympy(gold_n)
        if ge_only.is_number and _REFUSAL_RE.search(pred_s):
            return "DEFINITELY_WRONG", "numeric_gold_vs_refusal"
    except Exception:
        pass

    # Stage 4: Escalate only open-form prose, congruences, set-builders, variable-renamed equations, or unparsed LaTeX
    if _OPEN_FORM_RE.search(gold_s) or _OPEN_FORM_RE.search(pred_s):
        return "ROUTE_TO_LLM_JUDGE", "open_form_prose_or_logic"
    if "=" in gold_n or "=" in pred_n:
        return "ROUTE_TO_LLM_JUDGE", "equation_or_dummy_variable"
    return "ROUTE_TO_LLM_JUDGE", "unparsed_symbolic_expr"


def parse_grading_json(text: str) -> tuple[int | None, str | None]:
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    candidates = blocks + re.findall(r'(\{[^{}]*"points"[^{}]*\})', text, flags=re.S)
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
            pts = int(obj["points"]) if "points" in obj and obj["points"] is not None else None
            rew = str(obj.get("reward", "")).strip() or None
            if pts is not None and 0 <= pts <= 7:
                if not rew:
                    rew = points_to_reward(pts)
                return pts, rew
        except Exception:
            continue
    # Regex fallback
    m_pts = re.search(r'"?points"?\s*[:=]\s*([0-7])\b', text, flags=re.I)
    m_rew = re.search(r'"?reward"?\s*[:=]\s*"?(Incorrect|Partial|Almost|Correct)"?', text, flags=re.I)
    pts = int(m_pts.group(1)) if m_pts else None
    rew = m_rew.group(1).capitalize() if m_rew else None
    if pts is not None and not rew:
        rew = points_to_reward(pts)
    return pts, rew


def pearson_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else float("nan")


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def stratified_sample(suite: str, rows: list[dict[str, str]], n: int, sample_seed: int = 42) -> list[dict[str, str]]:
    """Deterministic stratified sample preserving domain / reward / level balance."""
    if n <= 0 or n >= len(rows):
        return rows
    import random

    rng = random.Random(sample_seed)
    buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if suite == "answer":
            cat = row.get("Category", "Unknown")
            key = "Algebra" if cat == "Functional Equation" else cat
        elif suite == "grading":
            key = row.get("Reward", "Unknown")
        elif suite == "proof":
            key = row.get("Level", "Unknown")
        else:
            key = "all"
        buckets[key].append(row)

    keys = sorted(buckets.keys())
    # For gradingbench, spread round-robin across unique Problem IDs within each reward bucket
    for k in keys:
        if suite == "grading":
            by_pid: dict[str, list[dict[str, str]]] = defaultdict(list)
            for r in buckets[k]:
                by_pid[r["Problem ID"]].append(r)
            for p_rows in by_pid.values():
                rng.shuffle(p_rows)
            pids = sorted(by_pid.keys())
            rng.shuffle(pids)
            interleaved = []
            while any(by_pid.values()):
                for pid in pids:
                    if by_pid[pid]:
                        interleaved.append(by_pid[pid].pop())
            buckets[k] = interleaved
        else:
            rng.shuffle(buckets[k])

    selected: list[dict[str, str]] = []
    # Round-robin across strata until we hit n
    while len(selected) < n and any(buckets[k] for k in keys):
        for k in keys:
            if len(selected) >= n:
                break
            if buckets[k]:
                selected.append(buckets[k].pop(0))
    return selected


def load_completed_keys(jsonl_path: Path, retry_truncated: bool = False) -> dict[tuple[str, int], dict[str, Any]]:
    done: dict[tuple[str, int], dict[str, Any]] = {}
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = (rec["item_id"], int(rec["seed"]))
                done[key] = rec
            except Exception:
                continue
    if retry_truncated:
        done = {
            k: v
            for k, v in done.items()
            if v.get("finish_reason") != "length" and not v.get("error")
        }
    return done


async def call_chat(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    extra_headers: dict[str, str] | None = None,
    reasoning_effort: str | None = None,
    presence_penalty: float | None = None,
    top_k: int | None = None,
    enable_thinking: bool = False,
    stream: bool = False,
    retries: int = 5,
) -> dict[str, Any]:
    import random

    url = base_url.rstrip("/") + "/chat/completions"
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if top_k is not None:
        payload["top_k"] = top_k
    if enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    last_err = ""
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            if stream:
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                finish_reason: str | None = None
                usage: dict[str, Any] = {}
                async with client.stream("POST", url, json=payload, headers=headers) as resp:
                    if resp.status_code in (429, 500, 502, 503, 504):
                        body = (await resp.aread()).decode("utf-8", errors="ignore")[:160]
                        ra = resp.headers.get("retry-after")
                        delay = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(2.0 * (2**attempt), 45.0)
                        last_err = f"HTTP {resp.status_code}: {body}"
                        await asyncio.sleep(delay + random.uniform(0.2, 1.5))
                        continue
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        chunk = json.loads(raw)
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if choices:
                            c0 = choices[0]
                            delta = c0.get("delta") or {}
                            if delta.get("content"):
                                content_parts.append(delta["content"])
                            rc = delta.get("reasoning_content") or delta.get("reasoning")
                            if rc:
                                reasoning_parts.append(rc)
                            if c0.get("finish_reason"):
                                finish_reason = c0["finish_reason"]
                dt = time.perf_counter() - t0
                return {
                    "content": "".join(content_parts),
                    "reasoning": "".join(reasoning_parts),
                    "finish_reason": finish_reason,
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "latency_s": round(dt, 3),
                    "error": None,
                }
            else:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code in (429, 500, 502, 503, 504):
                    ra = resp.headers.get("retry-after")
                    delay = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(2.0 * (2**attempt), 45.0)
                    last_err = f"HTTP {resp.status_code}: {resp.text[:160]}"
                    await asyncio.sleep(delay + random.uniform(0.2, 1.5))
                    continue
                resp.raise_for_status()
                data = resp.json()
                dt = time.perf_counter() - t0
                choice = data["choices"][0]
                msg = choice["message"]
                usage = data.get("usage") or {}
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                return {
                    "content": content,
                    "reasoning": reasoning,
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "latency_s": round(dt, 3),
                    "error": None,
                }
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            await asyncio.sleep(min(2**attempt, 8))
    return {
        "content": "",
        "reasoning": "",
        "finish_reason": "error",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_s": 0.0,
        "error": last_err,
    }


async def run_suite(
    suite: str,
    rows: list[dict[str, str]],
    out_jsonl: Path,
    base_urls: list[str],
    api_key: str,
    model: str,
    seeds: list[int],
    concurrency: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout_s: float,
    extra_headers: dict[str, str] | None = None,
    reasoning_effort: str | None = None,
    presence_penalty: float | None = None,
    top_k: int | None = None,
    enable_thinking: bool = False,
    stream: bool = False,
    retry_truncated: bool = False,
    judge_url: str | None = None,
    judge_api_key: str = "",
    judge_model: str | None = None,
) -> list[dict[str, Any]]:
    done_map = load_completed_keys(out_jsonl, retry_truncated=retry_truncated)
    tasks_spec = []
    for row in rows:
        item_id = row.get("Grading ID") or row["Problem ID"]
        for seed in seeds:
            if (item_id, seed) not in done_map:
                tasks_spec.append((item_id, seed, row))

    print(
        f"[{suite}] total={len(rows) * len(seeds)} | cached={len(done_map)} | "
        f"remaining={len(tasks_spec)} | concurrency={concurrency} | endpoints={len(base_urls)}"
    )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if retry_truncated and out_jsonl.exists():
        # Rewrite file keeping only non-truncated cached entries before appending retries
        with out_jsonl.open("w", encoding="utf-8") as f:
            for rec in done_map.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    counter = {"done": 0, "tokens": 0}
    t_start = time.perf_counter()

    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=30.0), limits=limits) as client:

        async def worker(idx: int, item_id: str, seed: int, row: dict[str, str]):
            endpoint = base_urls[idx % len(base_urls)]
            if suite == "answer":
                messages = [
                    {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": row["Problem"]},
                ]
            elif suite == "proof":
                messages = [
                    {"role": "system", "content": PROOF_SYSTEM_PROMPT},
                    {"role": "user", "content": row["Problem"]},
                ]
            elif suite == "grading":
                user_msg = (
                    f"## Problem\n{row['Problem']}\n\n"
                    f"## Reference Solution\n{row['Solution']}\n\n"
                    f"## Official Grading Guidelines\n{row['Grading guidelines']}\n\n"
                    f"## Candidate Proof to Grade\n{row['Response']}\n\n"
                    "Grade the candidate proof strictly according to the guidelines and return the JSON block."
                )
                messages = [
                    {"role": "system", "content": GRADING_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ]
            else:
                raise ValueError(suite)

            async with sem:
                res = await call_chat(
                    client, endpoint, api_key, model, messages, max_tokens, temperature, top_p, seed,
                    extra_headers, reasoning_effort, presence_penalty, top_k, enable_thinking, stream
                )

            full_out = (res["reasoning"] + "\n" + res["content"]).strip()
            rec: dict[str, Any] = {
                "suite": suite,
                "item_id": item_id,
                "problem_id": row["Problem ID"],
                "seed": seed,
                "model": model,
                "category": row.get("Category", ""),
                "level": row.get("Level", ""),
                "source": row.get("Source") or row.get("Problem Source", ""),
                "completion_tokens": res["completion_tokens"],
                "prompt_tokens": res["prompt_tokens"],
                "latency_s": res["latency_s"],
                "finish_reason": res["finish_reason"],
                "loop_detected": detect_repetition_loop(full_out),
                "error": res["error"],
                "content": res["content"],
                "reasoning": res["reasoning"],
            }

            if suite == "answer":
                pred = extract_boxed(res["content"]) or extract_boxed(full_out)
                rec["gold_answer"] = row["Short Answer"]
                rec["pred_answer"] = pred
                rec["correct"] = answers_match(pred, row["Short Answer"])
            elif suite == "grading":
                pred_pts, pred_rew = parse_grading_json(res["content"])
                if pred_pts is None:
                    pred_pts, pred_rew = parse_grading_json(full_out)
                rec["gold_points"] = int(row["Points"])
                rec["gold_reward"] = row["Reward"]
                rec["pred_points"] = pred_pts
                rec["pred_reward"] = pred_rew
                rec["exact_reward_match"] = (pred_rew == row["Reward"]) if pred_rew else False
                rec["abs_err"] = abs(pred_pts - int(row["Points"])) if pred_pts is not None else None
            elif suite == "proof" and judge_url and judge_model and not res["error"]:
                j_user = (
                    f"## Problem\n{row['Problem']}\n\n"
                    f"## Reference Solution\n{row['Solution']}\n\n"
                    f"## Official Grading Guidelines\n{row['Grading guidelines']}\n\n"
                    f"## Candidate Proof to Grade\n{res['content']}\n\n"
                    "Grade the candidate proof strictly according to the guidelines and return the JSON block."
                )
                async with sem:
                    j_res = await call_chat(
                        client,
                        judge_url,
                        judge_api_key,
                        judge_model,
                        [
                            {"role": "system", "content": GRADING_SYSTEM_PROMPT},
                            {"role": "user", "content": j_user},
                        ],
                        max_tokens=2048,
                        temperature=0.0,
                        top_p=1.0,
                        seed=seed,
                    )
                j_pts, j_rew = parse_grading_json(j_res["content"])
                rec["judge_model"] = judge_model
                rec["judge_points"] = j_pts
                rec["judge_reward"] = j_rew
                rec["judge_raw"] = j_res["content"]

            async with write_lock:
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_map[(item_id, seed)] = rec
                counter["done"] += 1
                counter["tokens"] += res["completion_tokens"]
                if counter["done"] % max(1, min(20, len(tasks_spec))) == 0 or counter["done"] == len(tasks_spec):
                    elapsed = max(time.perf_counter() - t_start, 1e-6)
                    tps = counter["tokens"] / elapsed
                    print(
                        f"  [{suite}] {counter['done']}/{len(tasks_spec)} done "
                        f"({elapsed:.1f}s, {tps:.0f} agg completion tok/s)"
                    )

        await asyncio.gather(*(worker(i, iid, sd, rw) for i, (iid, sd, rw) in enumerate(tasks_spec)))

    return list(done_map.values())


def summarize(suite: str, records: list[dict[str, Any]]) -> str:
    if not records:
        return f"### {suite}: no records\n"
    n = len(records)
    toks = [r["completion_tokens"] for r in records if r.get("completion_tokens")]
    trunc = sum(1 for r in records if r.get("finish_reason") == "length")
    loops = sum(1 for r in records if r.get("loop_detected"))
    errs = sum(1 for r in records if r.get("error"))
    mean_tok = statistics.mean(toks) if toks else 0.0
    med_tok = statistics.median(toks) if toks else 0.0

    lines = [f"### Suite: `{suite}` (n={n}, errors={errs})"]
    lines.append(
        f"- Tokens: mean={mean_tok:.0f}, median={med_tok:.0f} | "
        f"truncated={trunc} ({100*trunc/n:.1f}%) | loops={loops} ({100*loops/n:.1f}%)"
    )

    if suite == "answer":
        acc = sum(1 for r in records if r.get("correct")) / n
        lines.append(f"- **Overall Accuracy:** **{100*acc:.2f}%** ({sum(1 for r in records if r.get('correct'))}/{n})")
        by_seed = defaultdict(list)
        for r in records:
            by_seed[r["seed"]].append(1 if r.get("correct") else 0)
        seed_str = ", ".join(f"seed {s}: {100*statistics.mean(v):.2f}%" for s, v in sorted(by_seed.items()))
        lines.append(f"- By seed: {seed_str}")
        by_cat = defaultdict(list)
        for r in records:
            by_cat[r.get("category") or "Unknown"].append(1 if r.get("correct") else 0)
        cat_str = ", ".join(f"{c}: {100*statistics.mean(v):.1f}%" for c, v in sorted(by_cat.items()))
        lines.append(f"- By category: {cat_str}")

    elif suite == "grading":
        valid = [r for r in records if r.get("pred_points") is not None]
        if valid:
            mae = statistics.mean(r["abs_err"] for r in valid)
            cat_acc = sum(1 for r in valid if r.get("exact_reward_match")) / len(valid)
            corr = pearson_corr([float(r["gold_points"]) for r in valid], [float(r["pred_points"]) for r in valid])
            lines.append(
                f"- **Parsed:** {len(valid)}/{n} | **0-7 MAE:** **{mae:.3f}** | "
                f"**Pearson r:** **{corr:.3f}** | **4-Class Reward Acc:** **{100*cat_acc:.2f}%**"
            )
        else:
            lines.append("- No valid parsed grades.")

    elif suite == "proof":
        judged = [r for r in records if r.get("judge_points") is not None]
        if judged:
            basic = [r for r in judged if str(r["problem_id"]).startswith("PB-Basic")]
            adv = [r for r in judged if str(r["problem_id"]).startswith("PB-Advanced")]
            for label, grp in [("All", judged), ("Basic", basic), ("Advanced", adv)]:
                if grp:
                    avg_pts = statistics.mean(r["judge_points"] for r in grp)
                    pct = 100.0 * avg_pts / 7.0
                    full = sum(1 for r in grp if r["judge_points"] == 7)
                    lines.append(
                        f"- **{label} (n={len(grp)}):** **{pct:.2f}%** (mean {avg_pts:.2f}/7, full 7/7: {full}/{len(grp)})"
                    )
        else:
            lines.append("- Proofs generated & saved (pass `--judge-url` & `--judge-model` to autograde).")

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Fast async IMO-Bench v2 runner for vLLM on H200.")
    p.add_argument("--suite", default="answer,grading,proof", help="Comma-separated: answer,grading,proof")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--model", required=True, help="Served model ID (e.g. thinkingmachines/Inkling-2-Mini)")
    p.add_argument("--base-urls", default="http://localhost:8000/v1", help="Comma-separated OpenAI-compatible base URLs")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    p.add_argument("--prime", action="store_true", help="Use Prime Inference (~/.prime/config.json) automatically")
    p.add_argument("--seeds", default="42", help="Comma-separated seeds (use 42,43,44 for 3-seed official eval)")
    p.add_argument("--limit", type=int, default=0, help="Optional raw head limit per suite (0=all)")
    p.add_argument("--stratified-n", type=int, default=0, help="Deterministic stratified sample size per suite (0=all)")
    p.add_argument("--sample-seed", type=int, default=42, help="Seed for deterministic stratified sampling")
    p.add_argument("--concurrency", type=int, default=64, help="Max in-flight requests across endpoints")
    p.add_argument("--max-tokens", type=int, default=32768, help="Max generation tokens for answer/proof suites")
    p.add_argument("--grading-max-tokens", type=int, default=16384, help="Max generation tokens for grading suite")
    p.add_argument("--temperature", type=float, default=1.0, help="Official Inkling-2-Mini default is 1.0")
    p.add_argument("--top-p", type=float, default=1.0, help="Official Inkling-2-Mini default is 1.0")
    p.add_argument("--top-k", type=int, default=None, help="Optional top_k (e.g. 20 for Qwen3.5)")
    p.add_argument("--presence-penalty", type=float, default=None, help="Optional presence_penalty (e.g. 1.5 for Qwen3.5)")
    p.add_argument("--reasoning-effort", default=None, help="Optional reasoning_effort (e.g. high, medium, low)")
    p.add_argument("--enable-thinking", action="store_true", help="Pass chat_template_kwargs.enable_thinking=True (Qwen3.5)")
    p.add_argument("--stream", action="store_true", help="Use SSE streaming (avoids 600s proxy timeouts on 64k runs)")
    p.add_argument("--retry-truncated", action="store_true", help="Re-run only cached items with finish_reason=='length' or errors")
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--judge-url", default=None, help="Optional OpenAI-compatible judge endpoint for ProofBench")
    p.add_argument("--judge-api-key", default=os.environ.get("OPENROUTER_API_KEY", "EMPTY"))
    p.add_argument("--judge-model", default=None, help="Optional judge model ID for ProofBench")
    args = p.parse_args()

    suites = [s.strip() for s in args.suite.split(",") if s.strip()]
    base_urls = [u.strip() for u in args.base_urls.split(",") if u.strip()]
    api_key = args.api_key
    extra_headers: dict[str, str] = {}
    if args.prime:
        cfg_path = Path.home() / ".prime" / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        base_urls = [cfg.get("inference_url") or "https://api.pinference.ai/api/v1"]
        api_key = cfg.get("api_key") or os.environ.get("PRIME_API_KEY", "")
        if cfg.get("team_id"):
            extra_headers["X-Prime-Team-ID"] = cfg["team_id"]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model)
    out_dir = args.out_dir or (REPO_ROOT / "results" / f"imobench_{slug}")
    out_dir.mkdir(parents=True, exist_ok=True)

    suite_files = {
        "answer": args.data_dir / "answerbench_v2.csv",
        "grading": args.data_dir / "gradingbench.csv",
        "proof": args.data_dir / "proofbench_v2.csv",
    }

    summary_parts = [f"# IMO-Bench v2 Eval: `{args.model}`\n", f"- Seeds: `{seeds}` | temp={args.temperature} | max_tokens={args.max_tokens}\n"]

    for s in suites:
        rows = load_csv(suite_files[s])
        if args.stratified_n > 0:
            rows = stratified_sample(s, rows, args.stratified_n, args.sample_seed)
        elif args.limit > 0:
            rows = rows[: args.limit]
        max_tok = args.grading_max_tokens if s == "grading" else args.max_tokens
        records = asyncio.run(
            run_suite(
                suite=s,
                rows=rows,
                out_jsonl=out_dir / f"{s}.jsonl",
                base_urls=base_urls,
                api_key=api_key,
                model=args.model,
                seeds=seeds,
                concurrency=args.concurrency,
                max_tokens=max_tok,
                temperature=args.temperature,
                top_p=args.top_p,
                timeout_s=args.timeout,
                extra_headers=extra_headers,
                reasoning_effort=args.reasoning_effort,
                presence_penalty=args.presence_penalty,
                top_k=args.top_k,
                enable_thinking=args.enable_thinking,
                stream=args.stream,
                retry_truncated=args.retry_truncated,
                judge_url=args.judge_url,
                judge_api_key=args.judge_api_key,
                judge_model=args.judge_model,
            )
        )
        summary_parts.append(summarize(s, records))

    report = "\n".join(summary_parts)
    (out_dir / "summary.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved results to {out_dir}")


if __name__ == "__main__":
    main()
