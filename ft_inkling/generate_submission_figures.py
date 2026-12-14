#!/usr/bin/env python3
"""Generate publication-grade vector PDF + PNG figures (6.5 in text width, Okabe-Ito palette)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_assets/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Match report_preamble.tex Okabe-Ito palette & clean 6.5in letter-page typography
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.75,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#3B5BDB"      # Royal indigo (primary / submitted model)
TEAL = "#0D9488"      # Refined emerald-teal (positive / recall / proofs)
ORANGE = "#D97706"    # Warm muted amber (secondary / ablation)
VERM = "#DC4C46"      # Soft terracotta-coral (defects / errors)
GRAY = "#475569"      # Cool slate
LIGHT = "#E2E8F0"     # Alabaster slate (baseline)


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1_linear_probes() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(wspace=0.32)

    depths = [25, 50, 66, 75, 91, 100]
    labels = ["L08\n25%", "L16\n50%", "L21\n66%", "L24\n75%", "L29\n91%", "L32\n100%"]
    last_auroc = [0.7912, 0.8588, 0.9036, 0.9128, 0.8956, 0.9056]
    mean_auroc = [0.8080, 0.8572, 0.8796, 0.8640, 0.8504, 0.8548]

    ax1.plot(depths, last_auroc, "-o", color=BLUE, lw=1.7, ms=4.5, label="9B Linear Probe (last token)")
    ax1.plot(depths, mean_auroc, "--s", color=TEAL, lw=1.4, ms=4.0, label="9B Linear Probe (mean pool)")
    ax1.axhline(0.8656, color=ORANGE, ls=":", lw=1.4, label="9B Zero-Shot Yes/No (0.866)")
    ax1.axhline(0.8300, color=GRAY, ls="-.", lw=1.2, label="Embedding-8B Probe (0.830)")
    ax1.annotate(
        "Peak L24: 0.913\n80% subtle-flaw catch",
        xy=(75, 0.9128), xytext=(38, 0.923),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
        fontsize=6.9, fontweight="bold", color=BLUE,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0F7FC", edgecolor=BLUE, lw=0.6),
    )
    ax1.set_xticks(depths)
    ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_ylim(0.77, 0.955)
    ax1.set_ylabel("Frozen Test AUROC")
    ax1.set_title("A. Solution Correctness Probe")
    ax1.grid(True, alpha=0.8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.4)

    methods = [
        "Dual Emb.\nProbe\n(0.914)",
        "9B\nZero-Shot\n(0.921)",
        "9B L24\nProbe\n(0.956)",
        "Rule +\nAST\nScreen",
        "Probe +\nJudge\nCascade",
    ]
    drop_rej = [46.0, 46.0, 70.0, 98.0, 98.0]
    keep_rec = [100.0, 98.0, 98.0, 100.0, 98.0]
    x = np.arange(len(methods))
    w = 0.36
    b1 = ax2.bar(x - w / 2, drop_rej, w, color=BLUE, label="Dirty Rejection (%)")
    b2 = ax2.bar(x + w / 2, keep_rec, w, color=TEAL, label="Valid Recall (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=6.7)
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("Frozen Test Score (%)")
    ax2.set_title("B. Dirty-Prompt Rejection")
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            if v >= 70:
                ax2.text(b.get_x() + b.get_width() / 2, v - 3.5, f"{v:.0f}", ha="center", va="top", fontsize=6.4, fontweight="bold", color="white")
            else:
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#222")
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.5)

    _save(fig, "fig1_linear_probes")


def fig2_curation_adjudication() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.65), gridspec_kw={"width_ratios": [1.08, 1.05]})
    fig.subplots_adjust(wspace=0.38)

    stages = [
        "Initial\nPool",
        "Pass 1\nOK",
        "Pass 2\nRescued",
        "Resamp.\nVerified",
        "Final\nSubset",
    ]
    vals = [2079, 1747, 90, 93, 1925]
    colors = [GRAY, BLUE, TEAL, ORANGE, BLUE]
    bars = ax1.bar(range(len(stages)), vals, color=colors, width=0.54)
    ax1.set_xticks(range(len(stages)))
    ax1.set_xticklabels(stages, fontsize=6.6)
    ax1.set_ylabel("Traces")
    ax1.set_title("A. Two-Pass Adjudication Flow")
    ax1.set_ylim(0, 2450)
    ax1.grid(axis="y", alpha=0.8)
    ax1.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 55, f"{v:,}", ha="center", va="bottom", fontweight="bold", fontsize=7.0)
    ax1.annotate(
        "332 flagged in Pass 1\n→ 242 confirmed bad\n→ 90 rescued",
        xy=(2, 230), xytext=(1.50, 1180),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9),
        fontsize=6.6, bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDFA", edgecolor=TEAL, lw=0.6),
    )

    tracks = ["Sampled Proofs\n(n=653)", "Sampled SA\n(n=676)", "Public SA\n(n=323)", "Grading\n(n=417)"]
    bad_prob = np.array([62, 64, 17, 0])
    bad_sol = np.array([34, 32, 29, 4])
    y = np.arange(len(tracks))
    ax2.barh(y, bad_prob, color=VERM, height=0.50, label="Broken Problem (143)")
    ax2.barh(y, bad_sol, left=bad_prob, color=ORANGE, height=0.50, label="Wrong Solution / Grade (99)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(tracks, fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Confirmed-Bad Traces")
    ax2.set_title("B. Defect Root Causes")
    ax2.set_xlim(0, 140)
    ax2.grid(axis="x", alpha=0.8)
    ax2.set_axisbelow(True)
    for i, (bp, bs) in enumerate(zip(bad_prob, bad_sol)):
        tot = bp + bs
        if bp >= 15:
            ax2.text(bp / 2, i, str(bp), ha="center", va="center", color="white", fontweight="bold", fontsize=6.9)
        if bs >= 15:
            ax2.text(bp + bs / 2, i, str(bs), ha="center", va="center", color="white", fontweight="bold", fontsize=6.9)
        ax2.text(tot + 2.5, i, f"{tot} ({100*tot/[653,676,323,417][i]:.1f}%)", va="center", fontsize=6.8, fontweight="bold", color="#222")
    ax2.legend(loc="lower right", bbox_to_anchor=(1.0, 0.01), frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.1)

    _save(fig, "fig2_curation_adjudication")


def fig3_postcutoff_olympiad() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.95), gridspec_kw={"width_ratios": [1.3, 0.92]})
    fig.subplots_adjust(wspace=0.34)

    contests = [
        "Olympiad Total (57)",
        "ToT (20)",
        "USEMO (12)",
        "Baltic Way (20)",
        "Putnam (11)",
        "China MO (5)",
    ]
    base_p7 = [54.4, 57.5, 22.9, 68.8, 68.2, 60.0]
    ep1_p7 = [59.6, 66.2, 31.2, 70.0, 72.7, 60.0]
    ep2_p7 = [53.9, 57.5, 25.0, 66.2, 68.2, 60.0]
    y = np.arange(len(contests))
    h = 0.25

    ax1.barh(y - h, ep1_p7, h, color=BLUE, label="Full-Adapter Epoch-1")
    ax1.barh(y, base_p7, h, color=LIGHT, edgecolor=GRAY, lw=0.6, label="Base Model")
    ax1.barh(y + h, ep2_p7, h, color=ORANGE, alpha=0.85, label="Two-Epoch Variant")
    ax1.set_yticks(y)
    ax1.set_yticklabels(contests, fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 92)
    ax1.set_xlabel("Perfect Proof Rate P(7/7) (%)")
    ax1.set_title("A. Post-Cutoff Contests (4 Seeds)", pad=22)
    ax1.grid(axis="x", alpha=0.8)
    ax1.set_axisbelow(True)
    for i, (bv, sv) in enumerate(zip(base_p7, ep1_p7)):
        diff = sv - bv
        sign = "+" if diff > 0 else ""
        col = TEAL if diff > 0 else GRAY
        ax1.text(max(bv, sv, ep2_p7[i]) + 1.4, i - h, f"{sv:.1f}% ({sign}{diff:.1f})", va="center", fontsize=6.7, fontweight="bold", color=col)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.14), ncol=3, frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.2, handlelength=1.2, columnspacing=0.8)

    groups = ["Olympiad\n(n=57)", "All Post-\nCutoff (80)"]
    b_p4 = [66.7, 72.5]
    e1_p4 = [71.9, 77.5]
    e2_p4 = [68.4, 73.8]
    x = np.arange(len(groups))
    w = 0.25
    ax2.bar(x - w, b_p4, w, color=LIGHT, edgecolor=GRAY, lw=0.6, label="Base")
    ax2.bar(x, e1_p4, w, color=TEAL, label="Epoch-1")
    ax2.bar(x + w, e2_p4, w, color=ORANGE, alpha=0.85, label="Two-Epoch")
    for i in range(len(groups)):
        ax2.text(i - w, b_p4[i] + 0.9, f"{b_p4[i]:.1f}", ha="center", va="bottom", fontsize=6.6, color="#444")
        ax2.text(i, e1_p4[i] + 0.9, f"{e1_p4[i]:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=BLUE)
        ax2.text(i + w, e2_p4[i] + 0.9, f"{e2_p4[i]:.1f}", ha="center", va="bottom", fontsize=6.6, color="#7A4F00")
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=7.5)
    ax2.set_ylim(55, 86)
    ax2.set_ylabel("Pass@4 Solved Rate (%)")
    ax2.set_title("B. Pass@4 Generalization", pad=22)
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.2, handlelength=1.1, columnspacing=0.7)

    _save(fig, "fig3_postcutoff_olympiad")


def fig4_truncation_vs_precision() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.65), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.32)

    base_7, base_w, base_t = 0, 0, 0
    for d in ("results/eval_base_64k/proof_rubric_grades.json", "results/eval_base_64k_s7/proof_rubric_grades.json"):
        g = json.loads((ROOT / d).read_text())
        for it in g["items"]:
            if it["finish_reason"] == "length":
                base_t += 1
            elif it["points"] >= 7:
                base_7 += 1
            else:
                base_w += 1
    btot = base_7 + base_w + base_t
    models = ["Base Model\n(8 seeds)", "Full-Adapter\nEpoch-1 (4 seeds)"]
    p_7 = [100 * base_7 / btot, 100 * 44 / 80]
    p_w = [100 * base_w / btot, 100 * 2 / 80]
    p_t = [100 * base_t / btot, 100 * 34 / 80]

    x = np.arange(len(models))
    ax1.bar(x, p_7, 0.46, color=TEAL, label="Finished & Perfect (7/7)")
    ax1.bar(x, p_w, 0.46, bottom=p_7, color=VERM, label="Finished & Flawed (<7)")
    ax1.bar(x, p_t, 0.46, bottom=np.array(p_7) + np.array(p_w), color=LIGHT, edgecolor=GRAY, lw=0.6, label="Hit 64k Cap")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=7.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Share of Attempts (%)")
    ax1.set_title("A. ProofBench Failure Modes")
    ax1.grid(axis="y", alpha=0.8)
    ax1.set_axisbelow(True)
    for i in range(len(models)):
        fin_prec = 100 * p_7[i] / (p_7[i] + p_w[i])
        ax1.text(i, p_7[i] / 2, f"{p_7[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.6)
        ax1.text(i, p_7[i] + p_w[i] + p_t[i] / 2, f"{p_t[i]:.1f}%\ntrunc", ha="center", va="center", color="#333", fontsize=7.0)
        ax1.text(i, 103, f"Fin. Prec: {fin_prec:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=BLUE)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2, frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.4)

    # Panel B: Full IMO-Bench Short-Answer (400) & Grading (1000) + Stratified Geometry
    tracks = ["Answer\n(n=400)", "Grading\n(n=1,000)", "Strat. Proof\n(n=20)", "Geometry\n(score %)"]
    b_vals = [77.25, 60.46, 55.0, 40.0]
    s_vals = [80.00, 64.67, 70.0, 50.0]
    x2 = np.arange(len(tracks))
    w = 0.36
    ax2.bar(x2 - w / 2, b_vals, w, color=LIGHT, edgecolor=GRAY, lw=0.6, label="Base Model")
    ax2.bar(x2 + w / 2, s_vals, w, color=BLUE, label="Full-Adapter Epoch-1")
    for i, (bv, sv) in enumerate(zip(b_vals, s_vals)):
        ax2.text(i - w / 2, bv - 3.5, f"{bv:.1f}", ha="center", va="top", fontsize=6.1, color="#222", fontweight="bold")
        ax2.text(i + w / 2, sv + 1.5, f"{sv:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=BLUE)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tracks, fontsize=6.9)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Score / Accuracy (%)")
    ax2.set_title("B. IMO-Bench Gains Across Tracks")
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2, frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.6)

    _save(fig, "fig4_truncation_vs_precision")


def fig5_val_bpb_curves() -> None:
    log_p = ROOT / "training/logs/sft_v3_clean_metrics.jsonl"
    rows = [json.loads(l) for l in log_p.read_text().splitlines() if l.strip()]
    vals = [r for r in rows if r.get("kind") == "val" or "proof_bpb" in r]
    vals.sort(key=lambda r: r.get("step", 0))
    steps = [r["step"] for r in vals]
    proof_bpb = [r["proof_bpb"] for r in vals]
    sa_bpb = [r["sa_bpb"] for r in vals]
    grad_bpb = [r["grading_bpb"] for r in vals]

    fig, ax = plt.subplots(figsize=(6.5, 2.55))
    ax.plot(steps, sa_bpb, "-o", color=BLUE, lw=1.7, ms=4.2, label=f"Short-Answer ({sa_bpb[0]:.4f} → {sa_bpb[-1]:.4f})")
    ax.plot(steps, proof_bpb, "-s", color=TEAL, lw=1.7, ms=4.2, label=f"Olympiad Proofs ({proof_bpb[0]:.4f} → {proof_bpb[-1]:.4f})")
    ax.plot(steps, grad_bpb, "-^", color=ORANGE, lw=1.7, ms=4.2, label=f"Proof Grading ({grad_bpb[0]:.4f} → {grad_bpb[-1]:.4f})")
    ax.axvline(54, color=GRAY, ls="--", lw=1.0, alpha=0.85)
    ax.text(55.5, max(sa_bpb) - 0.004, "Submitted Epoch-1 Checkpoint", fontsize=7.4, color=GRAY, fontweight="bold")
    ax.set_xlabel("Optimizer Step (64k Packed Sequences, ~1.05M Tokens per Step)")
    ax.set_ylabel("Held-Out Validation BPB")
    ax.set_title("Monotonic Held-Out Validation BPB Across Informal Math Tracks")
    ax.grid(True, alpha=0.8)
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.42), frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=7.3)
    _save(fig, "fig5_val_bpb_curves")


if __name__ == "__main__":
    fig1_linear_probes()
    fig2_curation_adjudication()
    fig3_postcutoff_olympiad()
    fig4_truncation_vs_precision()
    fig5_val_bpb_curves()
    print("Generated 5 vector PDF + PNG figures in", OUT)
