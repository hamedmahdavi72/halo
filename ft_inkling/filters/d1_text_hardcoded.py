#!/usr/bin/env python3
"""
D1: Hardcoded $0 Dirty-Prompt Filter for Text Math Olympiad Prompts.

Clean importable API:
    check_d1_hardcoded(problem: str, answer: str = "", question_type: str = "short_answer") -> dict
    Returns: {"decision": "KEEP" | "DROP", "reasons": [...]}

CLI evaluation mode:
    python scripts/filters/d1_text_hardcoded.py \
        --eval benchmarks/filter_evals/D1_text_hardcoded_test100.jsonl \
        --out results/filter_evals/D1_report.json
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple


# =============================================================================
# 1. Missing Diagram / External Visual Reference Patterns
# =============================================================================

# Unambiguous embedded diagram code or external image references
RE_EMBEDDED_VISUAL = re.compile(
    r"(\[/?asy\]|\\includegraphics\b|!\[[^\]]*\]\([^\)]+\)|"
    r"https?://\S+\.(?:png|jpe?g|gif|svg|webp)(?:\?\S*)?|"
    r"https?://cdn\.(?:mathpix|artofproblemsolving)\.com/\S+)",
    re.I,
)

# Deictic references to an external figure/diagram/picture/illustration
RE_EXTERNAL_FIG_REF = re.compile(
    r"(?:"
    # Explicit "as shown in/on the figure/diagram/picture/graph/right/below/above"
    r"\b(?:as\s+)?(?:shown|pictured|depicted|illustrated|displayed)\s+"
    r"(?:in|on|at|to)\s+(?:the\s+)?(?:given\s+|following\s+|accompanying\s+|attached\s+|adjacent\s+)?(?:figure|diagram|picture|illustration|drawing|graph|right|left)\b"
    r"|"
    # "shown below / shown above / pictured below / pictured above / as shown,"
    r"\b(?:shown|pictured|depicted|illustrated)\s+(?:below|above|at\s+(?:the\s+)?(?:right|left)|to\s+the\s+(?:right|left)|here)\b"
    r"|"
    r"\bas\s+shown\s*[,\.\)]"
    r"|"
    # "figure below / diagram below / picture above / following figure / accompanying figure / given figure"
    r"\b(?:figure|diagram|picture|illustration|drawing|sketch)\s+(?:below|above|at\s+(?:the\s+)?(?:right|left)|to\s+the\s+(?:right|left)|shown)\b"
    r"|"
    r"\b(?:the\s+)?(?:following|accompanying|attached|given|adjacent)\s+(?:figure|diagram|picture|illustration|drawing)\b"
    r"|"
    # "in the figure / in the diagram / in the picture / on the figure"
    r"\b(?:in|on)\s+the\s+(?:figure|diagram|picture|illustration)\b"
    r"|"
    # "see (the) figure / see fig. / see diagram / see the picture"
    r"\bsee\s+(?:the\s+)?(?:fig\.?|figure|diagram|picture|illustration)\b"
    r"|"
    # Numbered figure/diagram reference: "Figure 1", "Figure 2-2", "figure 11a", "Fig. 3"
    r"\b(?:fig\.|figure|diagram)\s+\d+(?:[-.]\d+|[a-z])?\b"
    r"|"
    # "angles pictured", "points pictured", "star shown", "pieces ... shown in"
    r"\b(?:angles?|points?|lines?|region|regions|shapes?|star|grid|bricks?)\s+(?:pictured|shown\s+in)\b"
    r"|"
    # "shaded ... in the figure / shaded ... shown"
    r"\bshaded\s+(?:region|regions|area|areas|part|parts|squares?|cells?|triangles?|portion|portions)?\s*(?:in\s+the\s+(?:figure|diagram|picture)|shown|below|above)\b"
    r")",
    re.I,
)

# Deictic table reference (only triggers if NO inline table is actually present in prompt)
RE_EXTERNAL_TABLE_REF = re.compile(
    r"\b(?:table\s+(?:below|above)|following\s+table|(?:shown|given)\s+in\s+the\s+table)\b",
    re.I,
)
RE_HAS_INLINE_TABLE = re.compile(
    r"(\|\s*[-:]{2,}\s*\||\\begin\{(?:tabular|array)\})",
    re.I,
)


def check_missing_diagram(problem: str) -> List[str]:
    reasons = []
    if RE_EMBEDDED_VISUAL.search(problem):
        reasons.append("missing_diagram:embedded_visual_or_url")
    elif RE_EXTERNAL_FIG_REF.search(problem):
        reasons.append("missing_diagram:external_figure_ref")
    elif RE_EXTERNAL_TABLE_REF.search(problem) and not RE_HAS_INLINE_TABLE.search(problem):
        reasons.append("missing_diagram:external_table_ref")
    return reasons


# =============================================================================
# 2. MCQ / Exam-Header Dump Detection
# =============================================================================

# LaTeX bold/text MCQ options: \textbf{(A)} ... \textbf{(B)} ... \textbf{(C)}
RE_MCQ_TEX = re.compile(
    r"\\(?:textbf|text|mathbf)\{\s*\(A\)\s*\}.*\\(?:textbf|text|mathbf)\{\s*\(B\)\s*\}.*\\(?:textbf|text|mathbf)\{\s*\(C\)\s*\}",
    re.S,
)

# Standard MCQ options (A) <opt> ... (B) <opt> ... (C) <opt>
# Avoid prose mentions like "options: (A), (B), and (C)" by disallowing immediate comma/semicolon after (A)/(B)
RE_MCQ_PAREN = re.compile(
    r"(?:^|[\n\s])\(\s*A\s*\)\s*(?![,;])(?:\S+.*?)(?:\n|\s{2,}|\\q?quad)\s*\(\s*B\s*\)\s*(?![,;])(?:\S+.*?)(?:\n|\s{2,}|\\q?quad)\s*\(\s*C\s*\)\s*(?![,;])\S+",
    re.S,
)

# A. / B. / C. or A: / B: / C: options on separate lines or spaced out
RE_MCQ_DOT_COLON = re.compile(
    r"(?:^|\n)\s*A\s*[\.:]\s+\S+.*?\n\s*B\s*[\.:]\s+\S+.*?\n\s*C\s*[\.:]\s+\S+",
    re.S,
)

# Inline A. <val> B. <val> C. <val> D. <val>
RE_MCQ_INLINE_ABCD = re.compile(
    r"\bA[\.:]\s+\S.{1,60}?\s+B[\.:]\s+\S.{1,60}?\s+C[\.:]\s+\S.{1,60}?\s+D[\.:]\s+\S",
)

# Lowercase a) b) c) d) options when accompanied by MCQ cue
RE_MCQ_LOWER_CUE = re.compile(
    r"\b(?:choose\s+the\s+correct|which\s+of\s+the\s+following|select\s+the\s+correct|correct\s+option|correct\s+answer\s+from)\b",
    re.I,
)
RE_MCQ_LOWER_OPTS = re.compile(
    r"(?:^|\n)\s*a\)\s+\S+.*?\n\s*b\)\s+\S+.*?\n\s*c\)\s+\S+.*?\n\s*d\)\s+\S+",
    re.S,
)

# Exam-header / scraped textbook dump patterns
# Markdown headings (# / ## / ###) at start of a line
RE_MD_HEADER = re.compile(r"(?:^|\n)\s*#{1,4}\s+\S")
# Exam points annotation at start of problem (e.g. "14. (50 points)", "(30 points)", "Problem 3 [10 pts]")
# or standalone at end of problem ("Prove that ... (6 points)")
RE_EXAM_POINTS_START = re.compile(
    r"^\s*(?:(?:Problem|Question|Task|Exercise)\s+\d+\s*[\.:]?\s*|\d+\s*[\.\)]\s*)?"
    r"[\(\[]\s*\d+\s*(?:points?|pts?|marks?)\s*[\)\]]",
    re.I,
)
RE_EXAM_POINTS_END = re.compile(
    r"[\.\?\!]\s*[\(\[]\s*\d+\s*(?:points?|pts?|marks?)\s*[\)\]]\s*$",
    re.I,
)
# Scraped multi-problem / answer-key dump markers
RE_SCRAPED_DUMP = re.compile(
    r"(?:(?:^|\n)\s*(?:##\s*)?Answer\s*\n|Problem\s+\\underline\{\d+\}\s*Topics\s*:|\\section\*?\{)",
    re.I,
)


def check_mcq_or_exam_header(problem: str) -> List[str]:
    reasons = []
    if (
        RE_MCQ_TEX.search(problem)
        or RE_MCQ_PAREN.search(problem)
        or RE_MCQ_DOT_COLON.search(problem)
        or RE_MCQ_INLINE_ABCD.search(problem)
        or (RE_MCQ_LOWER_CUE.search(problem) and RE_MCQ_LOWER_OPTS.search(problem))
    ):
        reasons.append("mcq_or_exam_header:mcq_options")

    if (
        RE_MD_HEADER.search(problem)
        or RE_EXAM_POINTS_START.search(problem)
        or RE_EXAM_POINTS_END.search(problem)
        or RE_SCRAPED_DUMP.search(problem)
    ):
        reasons.append("mcq_or_exam_header:exam_header_dump")

    return reasons


# =============================================================================
# 3. Null / Bad Short Answer Check
# =============================================================================

BAD_SHORT_ANSWERS = {
    "",
    "none",
    "null",
    "nan",
    "n/a",
    "na",
    "unknown",
    "not found",
    "notfound",
    "proof",
    "prove",
    "see proof",
    "see solution",
    "no answer",
    "omitted",
    "not applicable",
    "?",
    "todo",
    "tbd",
    "missing",
}


def _strip_outer_tex_wrappers(s: str) -> str:
    s = s.strip()
    changed = True
    while changed:
        changed = False
        for pat in (
            r"^\$\$(.*)\$\$$",
            r"^\$(.*)\$$",
            r"^\\\((.*)\\\)$",
            r"^\\\[(.*)\\\]$",
            r"^\\boxed\{(.*)\}$",
            r"^\\(?:text|mathrm|textrm|mbox)\{(.*)\}$",
        ):
            m = re.match(pat, s, re.S)
            if m:
                s = m.group(1).strip()
                changed = True
    return s


def check_null_or_bad_answer(answer: str, question_type: str) -> List[str]:
    if question_type != "short_answer":
        return []
    if answer is None:
        return ["null_or_bad_answer:null"]
    norm = _strip_outer_tex_wrappers(str(answer)).strip().lower()
    norm = re.sub(r"\s+", " ", norm)
    if norm in BAD_SHORT_ANSWERS:
        return [f"null_or_bad_answer:{norm or 'empty'}"]
    return []


# =============================================================================
# 4. Broken / Truncated / Unbalanced LaTeX & Non-English Scripts
# =============================================================================

RE_NON_ENGLISH = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]")

# Currency like $5 dollars, $100 million, $12.50 each (ONLY used when raw '$' count is odd!)
RE_CURRENCY_DOLLAR = re.compile(
    r"(?<!\\)\$\d+(?:,\d{3})*(?:\.\d+)?\s*(?:million|billion|thousand|dollars?|cents?|bucks?|"
    r"(?:for|each|per|more|less|worth|cost|costs|paid|pay|spend|spent|price)\b)",
    re.I,
)


def _strip_currency_dollars_if_odd(text: str) -> str:
    # Only attempt currency disambiguation if the single-'$' count is odd
    if text.replace("$$", "").count("$") % 2 == 0:
        return text
    return RE_CURRENCY_DOLLAR.sub(lambda m: m.group(0).replace("$", "USD", 1), text)


def _check_latex_balance(text: str) -> List[str]:
    reasons = []
    # Check \begin{env} / \end{env} balance
    begins = re.findall(r"\\begin\{([^}]+)\}", text)
    ends = re.findall(r"\\end\{([^}]+)\}", text)
    if Counter(begins) != Counter(ends):
        reasons.append("broken_latex:unmatched_env")

    # Check $ balance (ignoring escaped \$)
    t_no_esc = re.sub(r"\\\$", "", text)
    # Count $$ display pairs first (ignore cases like $a$$b$? No, standard LaTeX uses $$ ... $$)
    dd_count = t_no_esc.count("$$")
    t_no_dd = t_no_esc.replace("$$", "")
    # Only strip currency $ if single-$ count is odd
    t_no_curr = _strip_currency_dollars_if_odd(t_no_dd)
    if dd_count % 2 == 1:
        reasons.append("broken_latex:unbalanced_display_dollar")
    if t_no_curr.count("$") % 2 == 1:
        reasons.append("broken_latex:unbalanced_inline_dollar")

    # Check \{ \} ignored, count { vs }
    t_braces = re.sub(r"\\[{}]", "", text)
    # Remove literal \\ before braces? No, \{ is an escaped brace; \\{ is newline followed by {
    open_b = t_braces.count("{")
    close_b = t_braces.count("}")
    if open_b != close_b:
        # Check whether it's genuinely unbalanced (allow rare single-char typo? No, in LaTeX {} must match;
        # wait: double-check if \\{ caused false count: replace \\\\ first)
        t_braces2 = re.sub(r"\\\\", " ", text)
        t_braces2 = re.sub(r"\\[{}]", "", t_braces2)
        if t_braces2.count("{") != t_braces2.count("}"):
            reasons.append("broken_latex:unbalanced_braces")

    # Check \( \) balance (taking care of \\( \\) double-escaped form)
    t_p = re.sub(r"\\\\([\(\)\[\]])", r"\\\1", text)
    open_paren = len(re.findall(r"(?<!\\)\\\(", t_p))
    close_paren = len(re.findall(r"(?<!\\)\\\)", t_p))
    if open_paren != close_paren:
        reasons.append("broken_latex:unbalanced_tex_parens")

    open_brack = len(re.findall(r"(?<!\\)\\\[", t_p))
    close_brack = len(re.findall(r"(?<!\\)\\\]", t_p))
    if open_brack != close_brack:
        reasons.append("broken_latex:unbalanced_tex_brackets")

    return reasons


def check_broken_latex_or_non_english(problem: str, answer: str, question_type: str) -> List[str]:
    reasons = []
    if RE_NON_ENGLISH.search(problem):
        reasons.append("non_english:non_latin_script_in_problem")
    elif question_type == "short_answer" and answer and RE_NON_ENGLISH.search(answer):
        reasons.append("non_english:non_latin_script_in_answer")

    # Empty or severely truncated prompt
    stripped = re.sub(r"^\s*#+\s*", "", problem.strip())
    stripped = re.sub(r"\s*#+\s*$", "", stripped).strip()
    words = re.findall(r"[A-Za-z0-9]+", stripped)
    if len(stripped) < 25 or len(words) < 5:
        reasons.append("broken_latex:empty_or_truncated_prompt")
    elif re.search(r"(?:\\(?:frac|left|right|sqrt|begin|sum|prod|int)\s*$|(?<!\\)\\\s*$)", problem.strip()):
        reasons.append("broken_latex:truncated_command_tail")

    reasons.extend(_check_latex_balance(problem))
    return reasons


# =============================================================================
# 5. Multi-Part Prompt with Single-Part Answer Mismatch
# =============================================================================

# Context cues right before a list indicating conditions/properties/statements, NOT subquestions
RE_CONDITION_LEADIN = re.compile(
    r"(?:such\s+that|satisf(?:y|ies|ying)|following\s+(?:conditions?|properties?|statements?|rules?|axioms?|equations?|system|inequalities|criteria)|"
    r"statements?\s+(?:is|are)\s+true|conditions?\s+(?:is|are)\s+met|with\s+the\s+propert(?:y|ies)|"
    r"given\s+the\s+(?:following|recurrence|system)|"
    r"choose\s+the\s+correct|which\s+of\s+the\s+following)\s*:?\s*$",
    re.I,
)

# Explicit question / task verbs indicating a genuine subquestion item
RE_SUBQUESTION_VERB = re.compile(
    r"(?:\?|\b(?:find|compute|calculate|determine|prove|show|express|evaluate|solve|"
    r"what\s+(?:is|are|does|will|can)|how\s+(?:many|much|will|can|long)|"
    r"write\s+(?:down|the)|convert|simplify|compare|identify|verify|deduce|explain|justify|sketch|plot)\b)",
    re.I,
)

# Multi-part item splitters (require two consecutive labels from the same family)
MULTIPART_FAMILIES = [
    # (a) ... (b) ...
    ("paren_alpha", re.compile(r"(?:^|\n|\s)\(\s*([a-d])\s*\)\s+")),
    # a) ... b) ... (at line start to avoid prose)
    ("close_alpha", re.compile(r"(?:^|\n)\s*([a-d])\)\s+")),
    # (1) ... (2) ...
    ("paren_num", re.compile(r"(?:^|\n|\s)\(\s*([1-4])\s*\)\s+")),
    # (i) ... (ii) ...
    ("paren_roman", re.compile(r"(?:^|\n|\s)\(\s*(i{1,3}|iv)\s*\)\s+")),
    # Part 1 ... Part 2 / Part A ... Part B
    ("part_word", re.compile(r"(?:^|\n|\s)Part\s+([1-4ABab])\s*[\.:\)]?\s+", re.I)),
]

EXPECTED_FIRST_TWO = {
    "paren_alpha": ("a", "b"),
    "close_alpha": ("a", "b"),
    "paren_num": ("1", "2"),
    "paren_roman": ("i", "ii"),
    "part_word": None,  # handled dynamically
}

# Check if the answer itself has multi-part labels corresponding to a multi-part prompt
RE_ANS_MULTIPART = re.compile(
    r"(?:\(\s*a\s*\).*\(\s*b\s*\)|"
    r"\ba\)\s*.*\bb\)|"
    r"\(\s*1\s*\).*\(\s*2\s*\)|"
    r"\(\s*i\s*\).*\(\s*ii\s*\)|"
    r"(?:^|\n)\s*1\.\s+.*\n\s*2\.\s+|"
    r"\bPart\s+[1Aa]\b.*\bPart\s+[2Bb]\b)",
    re.I | re.S,
)


def _extract_multipart_items(problem: str) -> Tuple[str, str, List[str]]:
    """
    Return (family_name, prefix_before_first_item, [item_texts]) if problem contains
    a genuine sequence of labeled parts (at least first two in order), else ("", "", []).
    """
    for fam, pat in MULTIPART_FAMILIES:
        matches = list(pat.finditer(problem))
        if len(matches) < 2:
            continue
        labels = [m.group(1).lower() for m in matches]
        if fam == "part_word":
            valid = (labels[0] == "1" and "2" in labels[1:]) or (labels[0] == "a" and "b" in labels[1:])
        else:
            first, second = EXPECTED_FIRST_TWO[fam]
            valid = (labels[0] == first and second in labels[1:])
        if not valid:
            continue
        # Ensure we only pick the first occurrence of each label in order
        ordered = []
        seen = set()
        for m in matches:
            lbl = m.group(1).lower()
            if lbl not in seen:
                seen.add(lbl)
                ordered.append(m)
        if len(ordered) < 2:
            continue
        prefix = problem[: ordered[0].start()]
        items = []
        for idx, m in enumerate(ordered):
            end = ordered[idx + 1].start() if idx + 1 < len(ordered) else len(problem)
            items.append(problem[m.end() : end].strip())
        return fam, prefix, items
    return "", "", []


def check_multipart_answer_mismatch(problem: str, answer: str, question_type: str) -> List[str]:
    if question_type != "short_answer":
        return []
    ans = (answer or "").strip()
    if not ans:
        return []  # Handled by null_or_bad_answer

    fam, prefix, items = _extract_multipart_items(problem)
    if not items or len(items) < 2:
        return []

    # Check if prefix ends with a condition/property lead-in
    prefix_tail = prefix.strip()[-160:]
    is_condition_leadin = bool(RE_CONDITION_LEADIN.search(prefix_tail))

    # Count how many items actually contain a subquestion/task verb or '?'
    # Careful: in a condition list like "(a) ... (b) ... Find the smallest n", the trailing question
    # is attached to the LAST item after a blank line! Strip any trailing paragraph after \n\n on the last item
    # before testing if the last item itself is a subquestion.
    cleaned_items = list(items)
    if "\n\n" in cleaned_items[-1]:
        first_para, rest = cleaned_items[-1].split("\n\n", 1)
        if RE_SUBQUESTION_VERB.search(rest) and not RE_SUBQUESTION_VERB.search(first_para):
            cleaned_items[-1] = first_para

    q_items = sum(1 for it in cleaned_items if RE_SUBQUESTION_VERB.search(it))

    # Require at least 2 items to be genuine subquestions/tasks (and if condition lead-in is present,
    # require ALL first two items to clearly ask questions so we never false-drop condition lists).
    if is_condition_leadin:
        if q_items < 2:
            return []
        # Double-check first item is actually asking something, not stating a condition
        if not RE_SUBQUESTION_VERB.search(cleaned_items[0]):
            return []
    else:
        if q_items < 2:
            return []

    # If answer explicitly contains multi-part labels, it matches!
    if RE_ANS_MULTIPART.search(ans):
        return []

    # Also allow short N-letter Yes/No answer strings matching N subquestions (e.g. "NYYYYN")
    if re.fullmatch(r"[YNyn]{" + str(len(items)) + r"}", ans):
        return []

    # Also allow semicolon-separated multi-part answers when there are >= len(items) distinct parts
    # AND each item doesn't ask a completely different type? Wait: semicolons inside LaTeX spacing `\;` are NOT separators!
    ans_no_tex_semi = re.sub(r"\\;", "", ans)
    semi_parts = [p.strip() for p in ans_no_tex_semi.split(";") if p.strip()]
    if len(semi_parts) >= len(items) and len(semi_parts) >= 2:
        # Check that it's not just a single equation or piece of math
        if all(len(p) >= 2 for p in semi_parts):
            return []

    return [f"multipart_answer_mismatch:{fam}_n{len(items)}_single_ans"]


# =============================================================================
# 6. Undefined Answer-Variable AST/Regex Checker
# =============================================================================

# Math constants that are always globally defined
MATH_CONSTANTS = {"e", "i"}

# Common LaTeX font/set commands whose single-letter argument is a number set or style, not a free variable
RE_MATHBB = re.compile(r"\\(?:mathbb|mathbf|mathcal|mathfrak)\s*(?:\{\s*[A-Za-z]\s*\}|[A-Za-z]\b)")

# LaTeX text/operator/unit blocks whose contents are prose or operator names, not math variables
RE_TEX_TEXT_BLOCK = re.compile(r"\\(?:text|textrm|textbf|textit|mathrm|mbox|hbox|operatorname)\s*\{([^{}]*)\}")

# Standard LaTeX commands (\frac, \sin, \pi, \alpha, etc.)
RE_TEX_CMD = re.compile(r"\\[a-zA-Z]+")

# Math-mode delimiters inside a string
RE_MATH_SPANS = re.compile(r"(\$\$.*?\$\$|\$[^$]+\$|\\\(.*?\\\)|\\\[.*?\\\])", re.S)

# Standard English words / math function names / units (2+ letters)
KNOWN_WORDS_AND_FUNCS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "coth", "sech", "csch", "asinh", "acosh", "atanh",
    "ln", "log", "lg", "exp", "min", "max", "sup", "inf", "lim", "limsup", "liminf",
    "gcd", "lcm", "mod", "det", "tr", "dim", "ker", "deg", "im", "re", "arg", "sgn", "ord",
    "cm", "mm", "km", "dm", "kg", "mg", "ml", "hr", "hrs", "sec", "sq", "ft", "yd", "mi", "rad", "deg",
    "yes", "no", "true", "false", "and", "or", "for", "all", "any", "some", "where", "with", "when",
    "if", "else", "otherwise", "then", "the", "of", "is", "are", "be", "not", "in", "on", "to", "by",
    "at", "as", "an", "from", "that", "which", "such", "there", "does", "exist", "exists", "only",
    "even", "odd", "integer", "integers", "real", "reals", "rational", "complex", "positive", "negative",
    "nonnegative", "non-negative", "prime", "primes", "natural", "constant", "arbitrary", "solution",
    "solutions", "none", "impossible", "both", "either", "neither", "unique", "infinite", "finite",
    "units", "unit", "square", "cubic", "meters", "meter", "inches", "inch", "feet", "foot", "seconds",
    "minutes", "hours", "days", "years", "degrees", "radians", "percent", "ways", "number", "numbers",
    "value", "values", "function", "functions", "polynomial", "polynomials", "sequence", "sequences",
    "set", "sets", "point", "points", "line", "lines", "circle", "triangle", "angle", "area", "volume",
    "length", "radius", "side", "sides", "root", "roots", "pair", "pairs", "triple", "triples",
    "cyclic", "permutations", "permutation", "distinct", "divisible", "equal", "equals", "greater",
    "less", "than", "most", "least", "maximum", "minimum", "largest", "smallest", "first", "second",
    "third", "no", "common", "increasing", "decreasing", "monotonic", "concave", "convex", "open",
    "closed", "continuous", "differentiable", "converges", "diverges", "bounded", "unbounded",
}


def _extract_bound_vars_in_answer(answer: str) -> Set[str]:
    """Extract variables explicitly bound or introduced inside the answer itself."""
    bound: Set[str] = set()

    # 1. Summation / product / bigop bound indices: \sum_{k=1}, \prod_{i=1}, \sum_a, \bigcup_{j \in ...}
    for m in re.finditer(
        r"\\(?:sum|prod|bigcup|bigcap|bigoplus|bigotimes|coprod|min|max|inf|sup)\s*(?:\\limits\s*)?_\{?\s*([a-zA-Z])(?:\s*(?:=|\\in|\\le|\\ge|<|>|,|\}|\s|$))",
        answer,
    ):
        bound.add(m.group(1))

    # 2. Limit bound variables: \lim_{n \to \infty}, \lim_{x \rightarrow 0}
    for m in re.finditer(r"\\lim\s*(?:\\limits\s*)?_\{?\s*([a-zA-Z])\s*\\(?:to|rightarrow)", answer):
        bound.add(m.group(1))

    # 3. Integral differential bound variables: \int ... d x / \,dx / \mathrm{d}x
    if "\\int" in answer:
        for m in re.finditer(r"(?:\\,|\\;|\\!|\s|\\mathrm\{d\}|\\text\{d\})d\s*([a-zA-Z])\b", answer):
            bound.add(m.group(1))

    # 4. Quantifier / set-builder / explicit parameter declarations inside the answer:
    #    Unwrap \text{...} / \mathrm{...} so "\text{ where } y" and "\text{ for some constant } C" are parsed cleanly.
    ans_unwrapped = RE_TEX_TEXT_BLOCK.sub(lambda m: " " + m.group(1) + " ", answer)
    for m in re.finditer(r"\\forall\s*([a-zA-Z])\b", ans_unwrapped):
        bound.add(m.group(1))
    for m in re.finditer(r"\\exists\s*([a-zA-Z])\b", ans_unwrapped):
        bound.add(m.group(1))
    for m in re.finditer(
        r"\b(?:for\s+(?:all|any|every|some)|where|with)\s+(?:(?:any|all|some|a|an|every|real|integer|positive|negative|nonnegative|non-negative|natural|odd|even|prime|arbitrary|constant|complex|rational|number|value)\s+){0,5}(?:\\\(\s*|\$\s*)?([a-zA-Z](?:\s*,\s*[a-zA-Z])*)",
        ans_unwrapped,
        re.I,
    ):
        for v in re.findall(r"[a-zA-Z]", m.group(1)):
            bound.add(v)
    # Set-builder or membership declaration: "k \in \mathbb{Z}", "a, b \in \mathbb{Q}", "C \in [0, 1]"
    for m in re.finditer(r"([a-zA-Z](?:\s*,\s*[a-zA-Z])*)\s*\\in\s*(?:\\(?:mathbb|mathbf)\s*\{?[A-Z]\}?|[\[\(])", ans_unwrapped):
        for v in re.findall(r"[a-zA-Z]", m.group(1)):
            bound.add(v)
    # Explicit parameter enumeration: "(k = 0, 1, 2, ...)" or "k = 1, 2, ..."
    for m in re.finditer(r"\b([a-zA-Z])\s*=\s*-?\d+\s*,\s*-?\d+", ans_unwrapped):
        bound.add(m.group(1))

    # 5. Function definition LHS arguments: "f(x) = ..." or "f(n) = ..." -> x / n is a bound formal argument
    for m in re.finditer(r"\b([a-zA-Z])\s*\(\s*([a-zA-Z](?:\s*,\s*[a-zA-Z])*)\s*\)\s*(?:=|\\equiv)", answer):
        for v in re.findall(r"[a-zA-Z]", m.group(2)):
            bound.add(v)

    return bound


def _extract_problem_vars(problem: str) -> Set[str]:
    """Extract all single-letter variables/symbols defined or referenced in the problem."""
    p_vars: Set[str] = set()

    # Remove LaTeX set symbols like \mathbb{R} and \text{...} prose blocks from math parsing
    # 1. Inspect math spans in problem
    for m in RE_MATH_SPANS.finditer(problem):
        span = m.group(0)
        span = RE_MATHBB.sub(" ", span)
        # Keep short 1-letter inside \mathrm{A} or \mathbf{x}, strip multi-letter words in \text{...}
        span = RE_TEX_TEXT_BLOCK.sub(
            lambda tm: " " + tm.group(1) + " " if len(tm.group(1).strip()) <= 3 else " ",
            span,
        )
        span = RE_TEX_CMD.sub(" ", span)
        # In math mode, contiguous letters like "xy", "ABC", "2n" are variables/vertices
        # Ignore known multi-letter math function names like "sin", "cos", "gcd", "max"
        for tok in re.findall(r"[A-Za-z]+", span):
            if tok.lower() in KNOWN_WORDS_AND_FUNCS:
                continue
            for ch in tok:
                p_vars.add(ch)

    # 2. Also inspect outside math mode for standalone single-letter variables (e.g., "side length n", "triangle ABC", "point P", "f(x)")
    prose = RE_MATH_SPANS.sub(" ", problem)
    # Remove any raw LaTeX commands outside $...$ (e.g. \frac if unescaped)
    prose = RE_TEX_CMD.sub(" ", prose)
    # Standalone single letters (e.g. "x", "n", "P", "S")
    for m in re.finditer(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", prose):
        ch = m.group(1)
        # Don't treat prose article 'a'/'A'/'I' as a math variable unless near math cues (=, <, >, _, ^, parentheses, commas)
        if ch in ("a", "A", "I"):
            start, end = m.start(), m.end()
            ctx = prose[max(0, start - 6) : min(len(prose), end + 6)]
            if re.search(r"[=<>_\^\(\),;]|point|vertex|angle|set|matrix|side|base|circle|line|triangle", ctx, re.I):
                p_vars.add(ch)
        else:
            p_vars.add(ch)

    # Uppercase geometric vertex tuples outside math mode: "triangle ABC", "quadrilateral ABCD", "rectangle PQRS"
    for m in re.finditer(r"\b([A-Z]{2,6})\b", prose):
        tok = m.group(1)
        # Skip obvious acronyms like IMO, USAMO, LCM, GCD, DNA, WWII
        if tok not in {"IMO", "USAMO", "AIME", "AMC", "PUTNAM", "LCM", "GCD", "DNA", "WWII", "USA", "URL", "PDF"}:
            for ch in tok:
                p_vars.add(ch)

    # Subscripted / function identifiers outside math mode like "a_1", "f(x)", "2n-gon"
    for m in re.finditer(r"\b([A-Za-z])(?:_[A-Za-z0-9]|\([A-Za-z, ]+\))", prose):
        p_vars.add(m.group(1))
    for m in re.finditer(r"\b\d+([a-zA-Z])-gon\b", prose):
        p_vars.add(m.group(1))

    # 3. Domain-implicit variables in the problem
    # Indefinite integral or differential equation -> integration constant C/c
    if re.search(r"\b(?:indefinite\s+integral|antiderivative|differential\s+equation|primitive|recurrence\s+relation)\b", problem, re.I):
        p_vars.update({"C", "c"})
    if re.search(r"\\int(?!\s*[_^])", problem):  # indefinite \int without limits
        p_vars.update({"C", "c"})
    # Coordinate-plane equation/locus questions -> x, y (and z for 3D)
    if re.search(r"\b(?:equation\s+of\s+the\s+(?:line|circle|ellipse|parabola|hyperbola|curve|tangent|family|locus)|locus\s+of|in\s+the\s+(?:xy|coordinate|Cartesian)\s+plane)\b", problem, re.I):
        p_vars.update({"x", "y"})
    if re.search(r"\b(?:equation\s+of\s+the\s+plane|3-space|three-dimensional)\b", problem, re.I):
        p_vars.update({"x", "y", "z"})
    # Polynomial example request ("example of a ... polynomial") -> x
    if re.search(r"\b(?:example\s+of\s+a.*?polynomial|give\s+an?\s+polynomial|irreducible\s+polynomial)\b", problem, re.I):
        p_vars.add("x")

    return p_vars


def _extract_answer_math_vars(answer: str) -> Tuple[Set[str], Set[str]]:
    """
    Extract (all_vars, rhs_vars) from answer.
    If answer is a prose sentence with embedded math spans, only extract from the math spans.
    Otherwise extract from the entire math expression.
    Also detects a single-symbol LHS alias like 'S = <expr>' or 'S(n) = <expr>' or 'I_{2018} = <expr>'
    so the LHS alias symbol alone is distinguished from RHS free variables.
    """
    # Strip outer wrappers first for LHS analysis
    stripped = _strip_outer_tex_wrappers(answer)
    # Remove leading/trailing LaTeX spacing tokens like \, \; \displaystyle
    stripped_clean = re.sub(r"^(?:\\[,;:! ]|\\displaystyle|\\quad|\\qquad|\s)+", "", stripped)
    stripped_clean = re.sub(r"(?:\\[,;:! ]|\\quad|\\qquad|\s)+$", "", stripped_clean)

    # Determine if answer is predominantly prose with embedded math spans
    math_spans = RE_MATH_SPANS.findall(answer)
    prose_only = RE_MATH_SPANS.sub(" ", stripped_clean)
    prose_only = RE_TEX_TEXT_BLOCK.sub(" ", prose_only)
    prose_only = RE_TEX_CMD.sub(" ", prose_only)
    prose_words = [w for w in re.findall(r"[A-Za-z]{2,}", prose_only) if w.lower() in KNOWN_WORDS_AND_FUNCS]

    # If answer is pure prose (no math operators/spans and multiple English words like "\text{not a rational number}" or "Isosceles or right-angled")
    if len(prose_words) >= 2 and not re.search(r"[=+\-*/^_\\]", stripped_clean):
        return set(), set()
    # Single proper name or word answer like "Yes", "No", "Bev", "True", "False"
    if re.fullmatch(r"[A-Za-z]{2,20}", stripped_clean):
        return set(), set()

    def vars_from_math_chunk(chunk: str) -> Set[str]:
        out: Set[str] = set()
        c = RE_MATHBB.sub(" ", chunk)
        # Strip LaTeX dimension spacing args like \\[4pt], [6pt], \hspace{2em}, \kern1pt
        c = re.sub(r"\[\s*-?\d+(?:\.\d+)?\s*(?:pt|em|ex|cm|mm|in|bp|pc|mu)\s*\]", " ", c)
        c = re.sub(r"\\(?:hspace|vspace|kern|mkern)\*?\s*\{?[^{}\s]+\}?", " ", c)
        # Strip \text{...}, \mathrm{...} (multi-letter words/units), \operatorname{...}
        c = RE_TEX_TEXT_BLOCK.sub(" ", c)
        # Strip \begin{env} and \end{env} so environment names like 'cases', 'aligned', 'pmatrix' aren't parsed as vars
        c = re.sub(r"\\(?:begin|end)\{[^}]*\}", " ", c)
        # Strip array column specs like {cc}, {cl}, {l}
        c = re.sub(r"\{[lcr| ]{1,6}\}", " ", c)
        # Strip LaTeX commands
        c = RE_TEX_CMD.sub(" ", c)
        for tok in re.findall(r"[A-Za-z]+", c):
            if tok.lower() in KNOWN_WORDS_AND_FUNCS:
                continue
            # Multi-letter English words inside un-wrapped answers (e.g. "Isosceles", "Bev")
            if len(tok) >= 3 and tok.isalpha() and tok[0].isupper() and tok[1:].islower():
                continue
            if len(tok) >= 4 and tok.islower():
                # Likely an English word rather than 4 multiplied single-letter variables
                continue
            for ch in tok:
                out.add(ch)
        return out

    if math_spans and len(prose_words) >= 2:
        # Prose answer containing explicit math spans: only inspect the math spans
        all_v: Set[str] = set()
        for sp in math_spans:
            all_v |= vars_from_math_chunk(sp)
        return all_v, all_v

    # Pure or mostly-math expression
    all_v = vars_from_math_chunk(stripped_clean)

    # Check for a single target LHS alias like "S = <rhs>", "S(n) = <rhs>", "I_{2018} = <rhs>", "S_{curved} = <rhs>"
    # Exclude if there is an actual LHS function/expression with multiple vars or if "=" is a relation like "a^2+b^2=1"
    lhs_alias_m = re.match(
        r"^(?:\\det\s+)?([A-Za-z])(?:_(?:\{[A-Za-z0-9, ]+\}|[A-Za-z0-9]))?(?:\(\s*[A-Za-z0-9,\s]+\s*\))?\s*(?:=|\\approx)\s*(.+)$",
        stripped_clean,
        re.S,
    )
    if lhs_alias_m:
        lhs_sym = lhs_alias_m.group(1)
        rhs_str = lhs_alias_m.group(2)
        rhs_v = vars_from_math_chunk(rhs_str)
        # If lhs_sym only appears on the LHS (not needed on RHS), allow it as a target alias
        if lhs_sym not in rhs_v:
            return all_v, rhs_v

    return all_v, all_v


def check_undefined_answer_vars(problem: str, answer: str, question_type: str) -> List[str]:
    if question_type != "short_answer":
        return []
    ans = (answer or "").strip()
    if not ans or _strip_outer_tex_wrappers(ans).lower() in BAD_SHORT_ANSWERS:
        return []
    # Skip very long essay/textbook paragraph answers (> 250 chars) where prose definitions abound
    if len(ans) > 250:
        return []

    prob_vars = _extract_problem_vars(problem)
    bound_vars = _extract_bound_vars_in_answer(ans)
    allowed = prob_vars | bound_vars | MATH_CONSTANTS

    _, rhs_vars = _extract_answer_math_vars(ans)
    undef = sorted(v for v in rhs_vars if v not in allowed)

    # Extra guard: if answer is a single uppercase MCQ letter 'A'-'E' (caught by MCQ check anyway)
    # don't double-report if the prompt was MCQ; otherwise if 'A'-'E' alone is an answer to a non-MCQ,
    # it's still suspicious, unless prompt mentions it.
    if undef:
        return [f"undefined_answer_var:{','.join(undef)}"]
    return []


# =============================================================================
# Public API
# =============================================================================

def check_d1_hardcoded(problem: str, answer: str = "", question_type: str = "short_answer") -> Dict[str, object]:
    """
    Run all $0 hardcoded dirty-prompt checks on a math problem/answer pair.

    Args:
        problem: The problem statement text.
        answer: The expected answer string (used when question_type == "short_answer").
        question_type: "short_answer" or "proof".

    Returns:
        {"decision": "KEEP" | "DROP", "reasons": List[str]}
    """
    problem = "" if problem is None else str(problem)
    answer = "" if answer is None else str(answer)
    question_type = (question_type or "short_answer").strip().lower()

    reasons: List[str] = []
    reasons.extend(check_missing_diagram(problem))
    reasons.extend(check_mcq_or_exam_header(problem))
    reasons.extend(check_null_or_bad_answer(answer, question_type))
    reasons.extend(check_broken_latex_or_non_english(problem, answer, question_type))
    reasons.extend(check_multipart_answer_mismatch(problem, answer, question_type))
    reasons.extend(check_undefined_answer_vars(problem, answer, question_type))

    decision = "DROP" if reasons else "KEEP"
    return {"decision": decision, "reasons": reasons}


# =============================================================================
# CLI Evaluation Harness
# =============================================================================

def evaluate_jsonl(eval_path: Path, out_path: Path) -> Dict[str, object]:
    rows = [json.loads(line) for line in eval_path.open(encoding="utf-8") if line.strip()]

    # Confusion matrix (Positive class = DROP, or track KEEP Recall & DROP Rejection explicitly)
    # Let's define clearly:
    #   gold == DROP & pred == DROP -> TP (correctly dropped dirty row)
    #   gold == DROP & pred == KEEP -> FN (missed dirty row)
    #   gold == KEEP & pred == KEEP -> TN (correctly kept clean row)
    #   gold == KEEP & pred == DROP -> FP (false drop of clean row!)
    tp = fn = tn = fp = 0
    subtype_stats = defaultdict(lambda: {"gold": "", "total": 0, "correct": 0, "keep": 0, "drop": 0})
    fps = []
    fns = []
    per_row = []

    for row in rows:
        inp = row["input"]
        res = check_d1_hardcoded(
            problem=inp.get("problem", ""),
            answer=inp.get("answer", ""),
            question_type=inp.get("question_type", "short_answer"),
        )
        gold = row["gold_label"]
        pred = res["decision"]
        sub = row["subtype"]

        st = subtype_stats[sub]
        st["gold"] = gold
        st["total"] += 1
        if pred == "KEEP":
            st["keep"] += 1
        else:
            st["drop"] += 1
        if pred == gold:
            st["correct"] += 1

        if gold == "DROP" and pred == "DROP":
            tp += 1
        elif gold == "DROP" and pred == "KEEP":
            fn += 1
            fns.append({
                "id": row["id"],
                "source_dataset": row["source_dataset"],
                "row_idx": row["row_idx"],
                "subtype": sub,
                "pred": pred,
                "reasons": res["reasons"],
                "verification_note": row.get("verification_note", ""),
            })
        elif gold == "KEEP" and pred == "KEEP":
            tn += 1
        elif gold == "KEEP" and pred == "DROP":
            fp += 1
            fps.append({
                "id": row["id"],
                "source_dataset": row["source_dataset"],
                "row_idx": row["row_idx"],
                "subtype": sub,
                "pred": pred,
                "reasons": res["reasons"],
                "verification_note": row.get("verification_note", ""),
            })

        per_row.append({
            "id": row["id"],
            "gold": gold,
            "pred": pred,
            "subtype": sub,
            "reasons": res["reasons"],
        })

    n_keep = tn + fp
    n_drop = tp + fn
    keep_recall = tn / n_keep if n_keep else 0.0
    drop_rejection = tp / n_drop if n_drop else 0.0
    accuracy = (tp + tn) / len(rows) if rows else 0.0

    sub_report = {}
    for sub, st in sorted(subtype_stats.items()):
        rate = st["correct"] / st["total"] if st["total"] else 0.0
        sub_report[sub] = {
            "gold_label": st["gold"],
            "total": st["total"],
            "correct": st["correct"],
            "rate": round(rate, 4),
            "pred_keep": st["keep"],
            "pred_drop": st["drop"],
        }

    gate_keep_pass = keep_recall >= 0.98
    gate_drop_pass = drop_rejection >= 0.75

    report = {
        "eval_file": str(eval_path),
        "total_rows": len(rows),
        "confusion_matrix": {
            "TP_drop_caught": tp,
            "FN_drop_missed": fn,
            "TN_keep_preserved": tn,
            "FP_keep_false_dropped": fp,
        },
        "metrics": {
            "keep_recall": round(keep_recall, 4),
            "drop_rejection": round(drop_rejection, 4),
            "overall_accuracy": round(accuracy, 4),
        },
        "acceptance_gate": {
            "keep_recall_target": 0.98,
            "keep_recall_pass": gate_keep_pass,
            "drop_rejection_target": 0.75,
            "drop_rejection_pass": gate_drop_pass,
            "all_pass": gate_keep_pass and gate_drop_pass,
        },
        "per_subtype": sub_report,
        "false_positives_keep_dropped": fps,
        "false_negatives_drop_missed": fns,
        "per_row": per_row,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"=== D1 Hardcoded Filter Eval ({len(rows)} rows) ===")
    print(f"Confusion Matrix (Positive=DROP): TP={tp}, FN={fn}, TN={tn}, FP={fp}")
    print(f"KEEP Recall:    {keep_recall*100:.1f}% ({tn}/{n_keep})  [Gate >= 98.0%: {'PASS' if gate_keep_pass else 'FAIL'}]")
    print(f"DROP Rejection: {drop_rejection*100:.1f}% ({tp}/{n_drop})  [Gate >= 75.0%: {'PASS' if gate_drop_pass else 'FAIL'}]")
    print("\nPer-subtype breakdown:")
    for sub, info in sub_report.items():
        metric_lbl = "Recall" if info["gold_label"] == "KEEP" else "Rejection"
        print(f"  {info['gold_label']:4s} | {sub:28s}: {info['correct']:2d}/{info['total']:2d} ({info['rate']*100:5.1f}% {metric_lbl})")
    if fps:
        print(f"\nFalse Positives (KEEP dropped, n={len(fps)}):")
        for x in fps:
            print(f"  {x['id']} ({x['subtype']}): reasons={x['reasons']}")
    if fns:
        print(f"\nFalse Negatives (DROP missed, n={len(fns)}):")
        for x in fns:
            print(f"  {x['id']} ({x['subtype']}): {x['verification_note']}")
    print(f"\nSaved report -> {out_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="D1 Hardcoded $0 Dirty-Prompt Filter Evaluator")
    parser.add_argument("--eval", required=True, help="Path to evaluation JSONL")
    parser.add_argument("--out", required=True, help="Path to output JSON report")
    args = parser.parse_args()
    evaluate_jsonl(Path(args.eval), Path(args.out))


if __name__ == "__main__":
    main()
