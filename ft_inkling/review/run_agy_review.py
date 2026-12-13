"""Run the SFT trace review with the agy CLI, one packet per call, verdicts to data/sft_v3/review/verdicts/.

Usage: python3 scripts/run_agy_review.py <workdir> [--tracks sa_v4,sa_sampled] [--workers 6] [--limit N]
Resumable: a packet whose verdict file already has one valid line per trace is skipped.
"""
import argparse, concurrent.futures as cf, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "data/sft_v3/review"
MODEL = "gemini-4-hydrogen-high"

def ids_in(text): return re.findall(r"^## TRACE (\S+)$", text, flags=re.M)

def parse(out, ids):
    got = {}
    for line in out.splitlines():
        line = line.strip().strip("`")
        if not line.startswith("{"): continue
        try: o = json.loads(line)
        except Exception: continue
        if o.get("id") in ids and o.get("verdict") in ("ok", "suspect", "bad"): got[o["id"]] = o
    return got

def run(packet, cwd):
    text = packet.read_text(encoding="utf-8"); ids = ids_in(text)
    dst = REV / "verdicts" / (packet.stem + ".jsonl")
    if dst.exists() and len(parse(dst.read_text(), set(ids))) == len(ids): return packet.stem, "cached", len(ids), 0
    brief = (REV / "REVIEW_PROMPT.md").read_text(encoding="utf-8")
    prompt = (brief + "\n\n# This run\n\nThe packet is included below; do not look for files. Reply with the JSONL lines only: "
              f"exactly {len(ids)} lines, one per trace, in packet order, no code fences and no other text. "
              "Ignore the instruction above about writing a verdicts file.\n\n" + text)
    got, err = {}, ""
    for attempt in range(2):
        t0 = time.time()
        try:
            p = subprocess.run(["agy", "--print", prompt, "--model", MODEL, "--sandbox", "--disable-slash-commands"], cwd=cwd, capture_output=True, text=True, timeout=3600)
            got.update(parse(p.stdout, set(ids))); err = (p.stderr or "")[-300:]
        except subprocess.TimeoutExpired: err = "timeout"
        if len(got) == len(ids): break
    dst.write_text("".join(json.dumps(got[i], ensure_ascii=False) + "\n" for i in ids if i in got), encoding="utf-8")
    return packet.stem, ("ok" if len(got) == len(ids) else f"PARTIAL {len(got)}/{len(ids)} {err!r}"), len(ids), round(time.time() - t0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cwd"); ap.add_argument("--tracks", default="sa_v4,sa_sampled,proof_v2,proof_sampled,grading_07")
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    (REV / "verdicts").mkdir(exist_ok=True)
    packets = [p for t in a.tracks.split(",") for p in sorted((REV / "packets").glob(f"{t}_*.md"))]
    if a.limit: packets = packets[: a.limit]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(lambda p: run(p, a.cwd), packets): print(*r, flush=True)
