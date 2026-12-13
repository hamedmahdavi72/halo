"""Export the non-Lean SFT traces as review packets: problem + final response only (no reasoning).

Writes data/sft_v3/review/packets/<track>_<NNN>.md (about 60k characters each), index.csv with automatic
pre-flags, and REVIEW_PROMPT.md with the rubric and the required JSONL verdict format.
"""
import csv, json, re, statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/sft_v3/sft_raw_messages_v3_clean_2966.jsonl"
OUT = ROOT / "data/sft_v3/review"
BUDGET = 60_000
VAGUE = re.compile(r"\b(good|reasonable|nice|best known) (upper |lower )?(bound|estimate)|can we conclude|what can (be|we) sa(id|y)|is it (true|possible) that .* in general|discuss\b", re.I)

def flags(row, problem, final):
    f = []
    t = row["track"]
    if t.startswith("sa"):
        boxes = re.findall(r"\\boxed\s*\{", final)
        if not boxes: f.append("no_boxed_answer")
        if len(boxes) > 1: f.append("multiple_boxed")
        if re.search(r"\\boxed\s*\{\s*\\text\{\s*(Yes|No|True|False)", final, re.I): f.append("yes_no_answer")
    if t.startswith("grading") and not re.search(r'"points"\s*:\s*[0-7]', final): f.append("no_points_json")
    if VAGUE.search(problem): f.append("vague_or_open_question")
    if len(final) < 300 and not t.startswith("grading"): f.append("very_short_final")
    if len(problem) < 60: f.append("very_short_problem")
    if not final.rstrip().endswith((".", "}", "]", ")", "$", "`", "∎", "□", "*", "■")): f.append("odd_ending")
    if re.search(r"\b(I (cannot|can't|am unable)|not enough information|problem (is|seems) (ill-posed|incorrect|flawed)|typo in the problem)\b", final, re.I): f.append("final_doubts_problem")
    return f

rows = [json.loads(l) for l in open(SRC)]
keep = [r for r in rows if not r["track"].startswith("lean")]
(OUT / "packets").mkdir(parents=True, exist_ok=True)
for p in (OUT / "packets").glob("*.md"): p.unlink()
by = defaultdict(list)
for r in keep: by[r["track"]].append(r)
index = []
for track, rs in sorted(by.items()):
    rs.sort(key=lambda r: (r["domain"], r["id"]))
    n, buf, size = 1, [], 0
    def flush():
        global n, buf, size
        if buf:
            (OUT / "packets" / f"{track}_{n:03d}.md").write_text(f"# Review packet {track}_{n:03d} ({len(buf)} traces)\n\n" + "\n".join(buf), encoding="utf-8")
            n += 1; buf, size = [], 0
    for r in rs:
        m = r["messages"]
        problem = m[1]["content"].strip(); final = (m[-1].get("content") or "").strip()
        fl = flags(r, problem, final)
        block = (f"---\n## TRACE {r['id']}\n- track: {track} | domain: {r['domain']} | teacher: {r['teacher']}\n\n"
                 f"### PROBLEM (user message)\n{problem}\n\n### FINAL RESPONSE (what the model is trained to output after its reasoning)\n{final}\n")
        if size and size + len(block) > BUDGET: flush()
        buf.append(block); size += len(block)
        index.append(dict(id=r["id"], track=track, domain=r["domain"], teacher=r["teacher"], packet=f"{track}_{n:03d}", problem_chars=len(problem), final_chars=len(final), tokens=r["num_tokens"], flags=";".join(fl)))
    flush()
with open(OUT / "index.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(index[0])); w.writeheader(); w.writerows(index)
print(len(keep), "traces;", len(list((OUT / "packets").glob("*.md"))), "packets")
print(Counter(i["packet"].rsplit("_", 1)[0] for i in index))
print("pre-flags:", Counter(x for i in index for x in i["flags"].split(";") if x).most_common())
print("flagged traces:", sum(bool(i["flags"]) for i in index))
for t in by: print(t, "median final chars", int(statistics.median(i["final_chars"] for i in index if i["track"] == t)), "median problem chars", int(statistics.median(i["problem_chars"] for i in index if i["track"] == t)))
