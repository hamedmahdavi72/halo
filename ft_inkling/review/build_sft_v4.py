"""Build SFT v4 (non-Lean) from the v3 clean set plus review decisions and graded resamples.

Rules: Lean tracks excluded; review drops removed; every trace that was sent for resampling is kept only if one of
its samples (a) is complete, (b) for short answer: has a final answer the harness / adjudicator accepts and working
around the box, (c) scored >= 6/7 in the olympiad grading. The best-scoring such sample replaces the old solution.

Usage: python3 -I scripts/build_sft_v4.py [--dry]
Writes data/sft_v4/sft_v4_nolean_<N>.jsonl, data/sft_v4/sft_v4_manifest.csv, data/sft_v4/dropped_v4.jsonl
"""
import collections, csv, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; REV = ROOT / "data/sft_v3/review"; OUT = ROOT / "data/sft_v4"
TM = {"deepseek-v4-flash": "ds_v4_flash_resample", "inkling-small": "inkling_small_resample",
      "kimi-k3.1-pro": "kimi_k31_pro_resample", "deepseek-v4-pro": "ds_v4_pro_resample"}

def bare(c):
    i = c.rfind("\\boxed"); return len(re.findall(r"[A-Za-z]{3,}", c[:i] if i >= 0 else c)) < 15

def main(dry):
    T = [json.loads(l) for l in open(ROOT / "data/sft_v3/sft_raw_messages_v3_clean_2966.jsonl")]
    cs = json.load(open(REV / "current_sets.json"))
    drop = set(cs["drop"]); rs = set(cs["resample"]); rb = set(cs["resample_bare"])
    A = {a["key"]: a for a in map(json.loads, open(REV / "sa_answer_audit.jsonl"))}
    J = {o["key"]: o for o in map(json.loads, open(REV / "sa_answer_adjudication.jsonl"))}
    first = {r["id"]: r for r in csv.DictReader(open(ROOT / "data/sft_v3/sft_v3_nolean_clean_manifest.csv"))}
    v3 = {x["id"]: x for x in map(json.loads, open(ROOT / "data/sft_v3/sft_v3_nolean_clean.jsonl"))}
    G1 = {g["id"]: g for g in map(json.loads, open(REV / "replaced_grades.jsonl"))}          # grade of the round-1 pick
    G2 = {g["key"]: g for g in map(json.loads, open(REV / "resample_grades.jsonl"))}          # grades of samples >= 4
    R = collections.defaultdict(list)
    for r in map(json.loads, open(REV / "resamples.jsonl")): R[r["id"]].append(r)

    def answer_ok(r):
        k = f"{r['id']}#r{r['sample']}:{r['model'].split('/')[-1]}"; a = A.get(k)
        if a is None: return None
        return "RIGHT" in a["verdict"] or J.get(k, {}).get("verdict") == "equivalent"

    def candidates(o):
        out = []; sa = o["track"].startswith("sa")
        for r in R[o["id"]]:
            if r.get("finish") != "stop" or not r.get("content"): continue
            if r["sample"] >= 4: g = G2.get(f"{r['id']}#r{r['sample']}")
            else:  # round 1: only the sample that went into v3 was graded
                x = v3.get(o["id"]); g = G1.get(o["id"]) if x and x["messages"][2]["content"] == r["content"] else None
            if not g or (g.get("score_0_7") or 0) < 6 or g.get("answer_correct") is False: continue
            if sa and (bare(r["content"]) or "\\boxed" not in r["content"] or answer_ok(r) is not True): continue
            out.append((-g["score_0_7"], r["sample"], r, g))
        return sorted(out, key=lambda t: t[:2])

    out, man, dropped = [], [], []
    for o in T:
        i = o["id"]
        if o["track"].startswith("lean"): man.append((i, o["track"], o["teacher"], "excluded_lean", "", "")); continue
        if i in drop: man.append((i, o["track"], o["teacher"], "dropped_review", "", "")); continue
        if i in rs or i in rb:
            why = "solution_wrong_or_flawed" if i in rs else "bare_boxed_answer"; c = candidates(o)
            if not c:
                man.append((i, o["track"], o["teacher"], "dropped_no_6plus_resample", why, "")); dropped.append(o); continue
            _, _, r, g = c[0]; u = r.get("usage") or {}; n = dict(o); n["teacher"] = TM[r["model"].split("/")[-1]]
            n["messages"] = [o["messages"][0], o["messages"][1], {"role": "assistant", "reasoning_content": r["reasoning"], "content": r["content"]}]
            n["num_assistant_tokens"] = u.get("completion_tokens", o["num_assistant_tokens"]); n["num_tokens"] = u.get("prompt_tokens", 0) + n["num_assistant_tokens"]
            out.append(n); man.append((i, o["track"], o["teacher"], "resampled:" + n["teacher"], why, g["score_0_7"])); continue
        out.append(o); man.append((i, o["track"], o["teacher"], "kept", "", ""))

    c = collections.Counter(m[3].split(":")[0] for m in man); print(len(out), dict(c))
    print("by track", dict(collections.Counter(o["track"] for o in out)))
    print("resampled by teacher/score", dict(collections.Counter((m[3].split(":")[1], m[5]) for m in man if m[3].startswith("resampled"))))
    print("tokens", sum(o["num_tokens"] for o in out), "assistant", sum(o["num_assistant_tokens"] for o in out), "max", max(o["num_tokens"] for o in out))
    if dry: return
    OUT.mkdir(parents=True, exist_ok=True); p = OUT / f"sft_v4_nolean_{len(out)}.jsonl"
    with open(p, "w") as f:
        for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    with open(OUT / "dropped_v4.jsonl", "w") as f:
        for o in dropped: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    w = csv.writer(open(OUT / "sft_v4_manifest.csv", "w")); w.writerow(["id", "track", "old_teacher", "action", "resample_reason", "score_0_7"]); w.writerows(man)
    print("wrote", p)

if __name__ == "__main__":
    main("--dry" in sys.argv)
