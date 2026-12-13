"""Merge agy verdicts: summary table, drop list, and one markdown file of the traces a human should read.

Usage: python3 scripts/merge_sft_review.py [--drop-conf 0.9]
Writes data/sft_v3/review/{verdicts_all.csv, drop_ids.txt, SUSPECTS.md, BAD.md}.
"""
import argparse, csv, json, re
from collections import Counter, defaultdict
from pathlib import Path

REV = Path(__file__).resolve().parents[1] / "data/sft_v3/review"
ap = argparse.ArgumentParser(); ap.add_argument("--drop-conf", type=float, default=0.9); a = ap.parse_args()
index = {r["id"]: r for r in csv.DictReader(open(REV / "index.csv"))}
blocks = {}
for p in (REV / "packets").glob("*.md"):
    for b in re.split(r"(?m)^---\n(?=## TRACE )", p.read_text(encoding="utf-8"))[1:]:
        blocks[re.match(r"## TRACE (\S+)", b).group(1)] = b
V = {}
for p in sorted((REV / "verdicts").glob("*.jsonl")):
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            o = json.loads(l)
            if o["id"] in index: V[o["id"]] = o
rows = []
for i, r in index.items():
    v = V.get(i, {})
    rows.append({**r, "verdict": v.get("verdict", "missing"), "category": v.get("category", ""), "confidence": v.get("confidence", ""), "reason": v.get("reason", "")})
with open(REV / "verdicts_all.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def conf(r):
    try: return float(r["confidence"])
    except Exception: return 0.0
drop = [r for r in rows if r["verdict"] == "bad" and conf(r) >= a.drop_conf]
read = [r for r in rows if r["verdict"] == "suspect" or (r["verdict"] == "bad" and conf(r) < a.drop_conf)]
(REV / "drop_ids.txt").write_text("".join(r["id"] + "\n" for r in drop))
def dump(name, rs, title):
    rs = sorted(rs, key=lambda r: (r["track"], r["category"], -conf(r)))
    out = [f"# {title} ({len(rs)} traces)\n"]
    for r in rs:
        out.append(f"\n---\n**{r['verdict'].upper()} · {r['category']} · confidence {r['confidence']}** — {r['reason']}\n\n{blocks.get(r['id'], '(trace text not found)')}")
    (REV / name).write_text("\n".join(out), encoding="utf-8")
dump("SUSPECTS.md", read, "Traces to read by hand")
dump("BAD.md", drop, f"Traces marked bad with confidence >= {a.drop_conf}")
print("reviewed", sum(r["verdict"] != "missing" for r in rows), "of", len(rows))
t = defaultdict(Counter)
for r in rows: t[r["track"]][r["verdict"]] += 1
for k, c in sorted(t.items()): print(f"{k:14}", dict(c))
print("bad by category:", Counter(r["category"] for r in rows if r["verdict"] == "bad").most_common())
print("drop list:", len(drop), "| to read by hand:", len(read))
