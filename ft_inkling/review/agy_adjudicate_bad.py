"""Second opinion on traces a first reviewer marked bad: one trace per agy call, stronger model.

Usage: python3 scripts/agy_adjudicate_bad.py <workdir> [--n 10] [--seed 0] [--model gemini-4-neon-xhigh]
Appends to data/sft_v3/review/adjudication.jsonl (skips ids already there).
"""
import argparse, concurrent.futures as cf, csv, json, random, re, subprocess, time
from pathlib import Path

REV = Path(__file__).resolve().parents[1] / "data/sft_v3/review"
PROMPT = """You are giving a second opinion on one training example for a model that solves olympiad-style mathematics.
A first reviewer skimmed it and flagged it. First reviewers are often too strict: they object to standard unstated
assumptions, to typos, or to slips in an intermediate line. Decide, by doing the mathematics yourself, whether this
example would really teach the model something wrong.

{rules}

Work it through properly: solve or check the problem independently and test the first reviewer's specific claim
(compute the counterexample they cite, check the step they object to) before deciding.

Verdicts:
- "confirmed_bad": one of the defects above is really present. Say what is wrong in your own words.
- "fine": no such defect. Use this when the first reviewer's point is technically true but harmless, and when the first
  reviewer is simply wrong.
- "unsure": you could not settle it; say what remains open.

End your reply with exactly one line of JSON and nothing after it:
{{"verdict": "confirmed_bad|fine|unsure", "kind": "{kinds}", "confidence": 0.0, {extra}"reason": "<two sentences at most>"}}

# First reviewer's flag
Verdict: {first_verdict} | Category: {category}
Reason: {reason}

# The training example
{block}
"""

RULES_MATH = """Only two things make this example bad:
1. A wrong or incomplete problem: the statement is false, self-contradictory, garbled or cut off, is missing information
   that a competent solver could not reasonably assume, or has no definite answer. A standard implicit assumption
   (positivity where obviously intended, independence, a conventional setting) does NOT make a problem bad.
2. A wrong solution: the final answer is wrong, or the proof is wrong (it does not establish the claim: a real gap, a
   false key step, a missing case, or it proves something else). A typo or slip in an intermediate line that leaves the
   argument and the conclusion correct does NOT make a solution bad. A response that is cut off before finishing is bad."""
RULES_GRADING = """This example trains a grader. The problem text contains a problem, a reference solution, grading guidelines and a
candidate proof; the response is a score from 0 to 7 with a short reason.
Work out the score the candidate proof deserves under the guidelines (0 = incorrect, 1-3 = partial, 4-6 = almost,
7 = correct). The example is bad ONLY if the assigned score is at least 3 points away from the score it deserves, for
example a correct proof given a low score, or a worthless proof given 5, 6 or 7. A difference of 1 or 2 points is fine."""
KINDS_MATH = "bad_problem|bad_solution|none"
KINDS_GRADING = "bad_grade|none"

def blocks():
    out = {}
    for p in (REV / "packets").glob("*.md"):
        for b in re.split(r"(?m)^---\n(?=## TRACE )", p.read_text(encoding="utf-8"))[1:]:
            out[re.match(r"## TRACE (\S+)", b).group(1)] = b
    return out

def run(r, B, model, cwd):
    t0 = time.time(); g = r["track"].startswith("grading")
    prompt = PROMPT.format(rules=RULES_GRADING if g else RULES_MATH, kinds=KINDS_GRADING if g else KINDS_MATH,
                           extra='"assigned_score": 0, "deserved_score": 0, ' if g else "", first_verdict=r["verdict"], category=r["category"], reason=r["reason"], block=B[r["id"]])
    o, tail = None, ""
    for attempt in range(2):
        try:
            p = subprocess.run(["agy", "--print", prompt, "--model", model, "--sandbox", "--disable-slash-commands"], cwd=cwd, capture_output=True, text=True, timeout=3600)
            tail = p.stdout[-400:]
            for line in reversed(p.stdout.strip().splitlines()):
                line = line.strip().strip("`")
                if line.startswith("{"):
                    try: o = json.loads(line); break
                    except Exception: pass
        except subprocess.TimeoutExpired: tail = "timeout"
        if o and o.get("verdict") in ("confirmed_bad", "fine", "unsure"): break
        o = None
    return {"id": r["id"], "track": r["track"], "teacher": r["teacher"], "first_verdict": r["verdict"], "first_category": r["category"], "first_confidence": r["confidence"], "first_reason": r["reason"],
            "model": model, "secs": round(time.time() - t0), **(o or {"verdict": "parse_error", "raw_tail": tail})}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cwd"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="gemini-4-neon-high"); ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    dst = REV / "adjudication.jsonl"
    done = {json.loads(l)["id"] for l in open(dst) if json.loads(l).get("verdict") in ("confirmed_bad", "fine", "minor", "false_positive")} if dst.exists() else set()
    flagged = sorted((r for r in csv.DictReader(open(REV / "verdicts_all.csv")) if r["verdict"] in ("bad", "suspect")), key=lambda r: r["id"])
    random.Random(a.seed).shuffle(flagged)
    pick = [r for r in (flagged[: a.n] if a.n else flagged) if r["id"] not in done]
    print(len(flagged), "flagged;", len(done), "already adjudicated;", len(pick), "to run", flush=True)
    B = blocks()
    with cf.ThreadPoolExecutor(a.workers) as ex, open(dst, "a") as f:
        for o in ex.map(lambda r: run(r, B, a.model, a.cwd), pick):
            f.write(json.dumps(o, ensure_ascii=False) + "\n"); f.flush()
            print(o["track"], o["id"][-10:], "|", o["first_category"], "->", o["verdict"], o.get("kind"), o.get("confidence"), f"{o['secs']}s", flush=True)
