#!/usr/bin/env python3
"""Generate publication-quality figures for the White Circle Halo ft-inkling writeup."""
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

# Clean academic typography & muted colorblind-safe palette
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.9,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1F4E79"
TEAL = "#2A9D8F"
AMBER = "#E08E2B"
CORAL = "#C84B31"
SLATE = "#6B7280"
LIGHT_SLATE = "#CBD5E1"
PURPLE = "#6D597A"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1_curation_adjudication() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.15, 1.05]})
    fig.subplots_adjust(wspace=0.34)

    # Panel A: Two-pass adjudication & resampling flow
    stages = [
        "Non-Lean\nSFT v3\n(leak-purged)",
        "Pass 1 OK\n(Hydrogen\nHigh)",
        "Pass 2\nRescued\n(Neon High)",
        "Resampled\n& Verified\nTraces",
        "Final\nSFT v4\n(Clean)",
    ]
    vals = [2079, 1747, 90, 93, 1925]
    colors = [SLATE, NAVY, TEAL, AMBER, NAVY]
    bars = ax1.bar(range(len(stages)), vals, color=colors, width=0.56, edgecolor="none")
    ax1.set_xticks(range(len(stages)))
    ax1.set_xticklabels(stages, fontsize=8.6)
    ax1.set_ylabel("Number of Traces")
    ax1.set_title("A. Two-Pass Mathematical Adjudication Pipeline")
    ax1.set_ylim(0, 2450)
    ax1.grid(axis="y", alpha=0.8)
    ax1.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 45, f"{v:,}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax1.annotate(
        "332 flagged in Pass 1\n→ 242 confirmed bad\n→ 90 false positives rescued",
        xy=(2, 90), xytext=(1.75, 1180),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3),
        fontsize=8.8, bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0FDFA", edgecolor=TEAL, lw=0.9),
    )

    # Panel B: Confirmed-bad breakdown (bad_problem vs bad_solution/grade)
    tracks = ["Sampled Proofs\n(n=653)", "Sampled Short-Ans\n(n=676)", "Upstream SA v4\n(n=323)", "Grading 0–7\n(n=417)"]
    bad_prob = np.array([62, 64, 17, 0])
    bad_sol = np.array([34, 32, 29, 4])  # includes unspecified/bad_grade
    y = np.arange(len(tracks))
    ax2.barh(y, bad_prob, color=CORAL, height=0.52, label="Broken / Incomplete Problem (143)")
    ax2.barh(y, bad_sol, left=bad_prob, color=AMBER, height=0.52, label="Wrong Solution / Grade (99)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(tracks, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Confirmed-Bad Traces (Neon High Single-Trace Audit)")
    ax2.set_title("B. Defect Root Causes Across Non-Lean Tracks")
    ax2.set_xlim(0, 118)
    ax2.grid(axis="x", alpha=0.8)
    ax2.set_axisbelow(True)
    for i, (bp, bs) in enumerate(zip(bad_prob, bad_sol)):
        tot = bp + bs
        if bp >= 15:
            ax2.text(bp / 2, i, str(bp), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if bs >= 15:
            ax2.text(bp + bs / 2, i, str(bs), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax2.text(tot + 2.2, i, f"{tot} ({100*tot/[653,676,323,417][i]:.1f}%)", va="center", fontsize=9, fontweight="bold", color="#222")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.8)

    _save(fig, "fig1_curation_adjudication")


def fig2_linear_probes() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    # Panel A: D3a Layer-depth AUROC curve (ProcessBench solution correctness)
    depths = [25, 50, 66, 75, 91, 100]
    labels = ["L08\n(25%)", "L16\n(50%)", "L21\n(66%)", "L24\n(75%)", "L29\n(91%)", "L32\n(100%)"]
    last_auroc = [0.7912, 0.8588, 0.9036, 0.9128, 0.8956, 0.9056]
    mean_auroc = [0.8080, 0.8572, 0.8796, 0.8640, 0.8504, 0.8548]

    ax1.plot(depths, last_auroc, "-o", color=NAVY, lw=2.3, ms=6.5, label="Qwen3.5-9B Probe (last token)")
    ax1.plot(depths, mean_auroc, "--s", color=TEAL, lw=1.9, ms=5.5, label="Qwen3.5-9B Probe (mean pool)")
    ax1.axhline(0.8656, color=AMBER, ls=":", lw=1.7, label="Qwen3.5-9B Zero-Shot Yes/No (0.866)")
    ax1.axhline(0.8300, color=SLATE, ls="-.", lw=1.5, label="Qwen3-Embedding-8B Probe (0.830)")
    ax1.annotate(
        "Peak L24: 0.913 AUROC\n80% subtle-flaw catch",
        xy=(75, 0.9128), xytext=(44, 0.922),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
        fontsize=8.8, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor=NAVY, lw=0.8),
    )
    ax1.set_xticks(depths)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0.77, 0.955)
    ax1.set_ylabel("Frozen Test AUROC (ProcessBench, n=100)")
    ax1.set_title("A. Solution Correctness Probe Across Layer Depth (D3a)")
    ax1.grid(True, alpha=0.8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.3)

    # Panel B: Dirty-Prompt Rejection @ 98-100% KEEP Recall (D1, D2, D3b)
    methods = [
        "D2 L1\nDual Emb\n(0.914)",
        "D3b\nZero-Shot\n(0.921)",
        "D3b L24\nProbe\n(0.956)",
        "D1\nRegex+AST\n(Test100)",
        "D2 Full\nCascade\n(Prec 98%)",
    ]
    drop_rej = [46.0, 46.0, 70.0, 98.0, 98.0]
    keep_rec = [100.0, 98.0, 98.0, 100.0, 98.0]
    x = np.arange(len(methods))
    w = 0.36
    b1 = ax2.bar(x - w / 2, drop_rej, w, color=NAVY, label="Dirty-Prompt Rejection (%)")
    b2 = ax2.bar(x + w / 2, keep_rec, w, color=TEAL, label="Valid-Prompt KEEP Recall (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=8.5)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Frozen Test100 Score (%)")
    ax2.set_title("B. Dirty-Prompt Filtering at High KEEP Recall (D1–D3b)")
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.2)

    _save(fig, "fig2_linear_probes")


def fig3_postcutoff_olympiad() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.25, 0.95]})
    fig.subplots_adjust(wspace=0.32)

    contests = [
        "On-Target Total (69)",
        "Olympiad Contests (57)",
        "Tournament of Towns (20)",
        "USEMO (12)",
        "Baltic Way (20)",
        "Putnam Olympiad-Type (11)",
        "China MO (5)",
    ]
    base_p7 = [58.0, 54.4, 57.5, 22.9, 68.8, 68.2, 60.0]
    sft_p7 = [62.7, 59.6, 66.2, 31.2, 70.0, 72.7, 60.0]
    y = np.arange(len(contests))
    h = 0.35

    ax1.barh(y + h / 2, base_p7, h, color=LIGHT_SLATE, edgecolor=SLATE, lw=0.7, label="Base Inkling-2-Mini")
    ax1.barh(y - h / 2, sft_p7, h, color=NAVY, label="Halo SFT v3 Ep 1")
    ax1.set_yticks(y)
    ax1.set_yticklabels(contests, fontsize=9.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 94)
    ax1.set_xlabel("Perfect Proof Rate P(7/7) Across 4 Seeds (%)")
    ax1.set_title("A. Post-Cutoff 2026 Olympiad P(7/7) (Sept 26+ Contests)", pad=26)
    ax1.grid(axis="x", alpha=0.8)
    ax1.set_axisbelow(True)
    for i, (bv, sv) in enumerate(zip(base_p7, sft_p7)):
        diff = sv - bv
        sign = "+" if diff > 0 else ""
        col = TEAL if diff > 0 else SLATE
        ax1.text(max(bv, sv) + 1.4, i, f"{sv:.1f}% ({sign}{diff:.1f}pp)", va="center", fontsize=8.6, fontweight="bold", color=col)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.11), ncol=2, frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.6)

    # Panel B: Pass@4 & Mean Score on On-Target 69 + All 80
    groups = ["Olympiad\nContests\n(n=57)", "On-Target\nTotal\n(n=69)", "All Post-Cutoff\nContests\n(n=80)"]
    base_p4 = [66.7, 69.6, 72.5]
    sft_p4 = [71.9, 75.4, 77.5]
    x = np.arange(len(groups))
    w = 0.34
    b1 = ax2.bar(x - w / 2, base_p4, w, color=LIGHT_SLATE, edgecolor=SLATE, lw=0.7, label="Base Inkling-2-Mini")
    b2 = ax2.bar(x + w / 2, sft_p4, w, color=TEAL, label="Halo SFT v3 Ep 1")
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=9.2)
    ax2.set_ylim(50, 88)
    ax2.set_ylabel("Pass@4 Solved Rate (%)")
    ax2.set_title("B. Post-Cutoff Pass@4 Generalization")
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.8, color="#444")
    for b, bv in zip(b2, base_p4):
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%\n(+{v-bv:.1f})", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.8)

    _save(fig, "fig3_postcutoff_olympiad")


def fig4_truncation_vs_precision() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    # Panel A: Stratified ProofBench v2 outcome decomposition (finished 7/7 vs finished wrong vs truncated)
    models = ["Base\n(8 seeds)", "SFT v3 Ep 1\n(4 seeds)", "SFT v3 Ep 2\n(4 seeds)"]
    # Verified from evals: Base 11/20 solved, ~97.7% finished precision; Ep1: 44/80 7/7, 2/80 wrong, 34/80 trunc; Ep2: 45/80 7/7, 1/80 wrong, 34/80 trunc
    # Let's compute Base exact percentages from 160 attempts (base_64k + base_64k_s7)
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
    p_7 = [100 * base_7 / btot, 100 * 44 / 80, 100 * 45 / 80]
    p_w = [100 * base_w / btot, 100 * 2 / 80, 100 * 1 / 80]
    p_t = [100 * base_t / btot, 100 * 34 / 80, 100 * 34 / 80]

    x = np.arange(len(models))
    ax1.bar(x, p_7, 0.52, color=TEAL, label="Finished & Perfect (7/7)")
    ax1.bar(x, p_w, 0.52, bottom=p_7, color=CORAL, label="Finished & Flawed (<7)")
    ax1.bar(x, p_t, 0.52, bottom=np.array(p_7) + np.array(p_w), color=LIGHT_SLATE, edgecolor=SLATE, lw=0.7, label="Hit 64k Cap (Truncated)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.5)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Share of All Proof Attempts (%)")
    ax1.set_title("A. ProofBench v2 Failure Decomposition (64k Budget)")
    ax1.grid(axis="y", alpha=0.8)
    ax1.set_axisbelow(True)
    for i in range(len(models)):
        fin_prec = 100 * p_7[i] / (p_7[i] + p_w[i])
        ax1.text(i, p_7[i] / 2, f"{p_7[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        ax1.text(i, p_7[i] + p_w[i] + p_t[i] / 2, f"{p_t[i]:.1f}%\ntrunc", ha="center", va="center", color="#333", fontsize=8.8)
        ax1.text(i, 102.5, f"Fin. Prec: {fin_prec:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.3)

    # Panel B: Frontier problems opened (Stratified ProofBench 20 problems)
    metrics = ["Solved Set\n(of 20)", "Best-of-4\nMean (/7)", "Geometry\nMean (/7)"]
    # Base (4-seed equiv / 8-seed), Ep1, Ep2
    base_v = [11 / 20 * 100, 3.85 / 7 * 100, 2.80 / 7 * 100]
    ep1_v = [14 / 20 * 100, 4.90 / 7 * 100, 3.50 / 7 * 100]
    ep2_v = [13 / 20 * 100, 4.55 / 7 * 100, 3.50 / 7 * 100]
    x2 = np.arange(len(metrics))
    w = 0.25
    ax2.bar(x2 - w, [55.0, 55.0, 40.0], w, color=LIGHT_SLATE, edgecolor=SLATE, lw=0.7, label="Base")
    ax2.bar(x2, [70.0, 70.0, 50.0], w, color=NAVY, label="SFT v3 Ep 1")
    ax2.bar(x2 + w, [65.0, 65.0, 50.0], w, color=TEAL, label="SFT v3 Ep 2")
    raw_lbls = [
        ("11/20", "14/20", "13/20"),
        ("3.85", "4.90", "4.55"),
        ("2.80", "3.50", "3.50"),
    ]
    for i, (l0, l1, l2) in enumerate(raw_lbls):
        ax2.text(i - w, [55.0, 55.0, 40.0][i] + 1.5, l0, ha="center", va="bottom", fontsize=8.3, color="#444")
        ax2.text(i, [70.0, 70.0, 50.0][i] + 1.5, l1, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
        ax2.text(i + w, [65.0, 65.0, 50.0][i] + 1.5, l2, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=TEAL)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=9.5)
    ax2.set_ylim(0, 86)
    ax2.set_ylabel("Percent of Maximum Score (%)")
    ax2.set_title("B. Frontier ProofBench Gains (Geometry +0.70 / 7)")
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.5)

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

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.plot(steps, sa_bpb, "-o", color=NAVY, lw=2.3, ms=5.5, label=f"Short-Answer ({sa_bpb[0]:.4f} → {sa_bpb[-1]:.4f})")
    ax.plot(steps, proof_bpb, "-s", color=TEAL, lw=2.3, ms=5.5, label=f"Olympiad Proofs ({proof_bpb[0]:.4f} → {proof_bpb[-1]:.4f})")
    ax.plot(steps, grad_bpb, "-^", color=AMBER, lw=2.3, ms=5.5, label=f"Proof Grading ({grad_bpb[0]:.4f} → {grad_bpb[-1]:.4f})")
    ax.axvline(54, color=SLATE, ls="--", lw=1.1, alpha=0.8)
    ax.text(55.5, max(sa_bpb) - 0.004, "Epoch 1 (ckpt-54)", fontsize=8.8, color=SLATE, fontweight="bold")
    ax.set_xlabel("Optimizer Step (64k Packed, ~1.05M Tokens / Step on 4× B200)")
    ax.set_ylabel("Held-Out Validation BPB (lower is better)")
    ax.set_title("Monotonic Held-Out Validation BPB Across All Three Informal Math Tracks")
    ax.grid(True, alpha=0.8)
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.42), frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=9.2)
    _save(fig, "fig5_val_bpb_curves")


if __name__ == "__main__":
    fig1_curation_adjudication()
    fig2_linear_probes()
    fig3_postcutoff_olympiad()
    fig4_truncation_vs_precision()
    fig5_val_bpb_curves()
    print("Generated 5 figures in", OUT)
