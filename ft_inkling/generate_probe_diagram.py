#!/usr/bin/env python3
"""Generate crisp vector diagram of the filtering cascade and internal-representation linear probe."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_assets/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#0072B2"
TEAL = "#009E73"
ORANGE = "#E69F00"
VERM = "#D55E00"
GRAY = "#555555"
BG_BLUE = "#EEF6FB"
BG_TEAL = "#EDF8F4"
BG_ORANGE = "#FEF7E6"
BG_VERM = "#FDF0EA"
BG_GRAY = "#F4F5F7"


def box(ax, x, y, w, h, title, body="", fc=BG_GRAY, ec=GRAY, lw=1.1, title_col="#111", title_sz=9.0, body_sz=7.6, title_y=0.72, body_y=0.33):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=title_sz, fontweight="bold", color=title_col, zorder=4)
        ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center",
                fontsize=body_sz, color="#333333", linespacing=1.25, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_sz, fontweight="bold", color=title_col, zorder=4)


def arrow(ax, x0, y0, x1, y1, col=GRAY, lw=1.4, label="", lx=None, ly=None, lcol=None, lsz=7.2):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=col, linewidth=lw, zorder=4,
    )
    ax.add_patch(a)
    if label:
        ax.text(lx if lx is not None else (x0 + x1) / 2,
                ly if ly is not None else (y0 + y1) / 2,
                label, ha="center", va="center", fontsize=lsz,
                fontweight="bold", color=lcol or col,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
                zorder=5)


def make_diagram() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # PANEL A: End-to-End Cleaning Cascade (y in [0.565, 0.985])
    # =========================================================================
    panel_a = FancyBboxPatch((0.012, 0.565), 0.976, 0.420,
                             boxstyle="round,pad=0.006,rounding_size=0.016",
                             facecolor="#FAFBFD", edgecolor="#CBD5E1", linewidth=1.0, zorder=1)
    ax.add_patch(panel_a)
    ax.text(0.030, 0.955, "A. End-to-End Dirty-Data Filtering Cascade (Zero-Cost Local Gates Before Generative Judging)",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color="#111111", zorder=4)

    box(ax, 0.028, 0.725, 0.140, 0.185, "Raw Pool", "Public Olympiad\n& synthetic items", fc=BG_GRAY, ec=GRAY)
    box(ax, 0.205, 0.725, 0.175, 0.185, "1. Rule + AST", "Missing figs, LaTeX,\nundef. answer vars\n($0 | 98% reject)", fc=BG_BLUE, ec=BLUE, title_col=BLUE)
    box(ax, 0.418, 0.725, 0.185, 0.185, "2. Linear Probe", "9B single prefill (L24)\nno decoding, 4.8/s\n($0 | 70% subtle rej.)", fc=BG_TEAL, ec=TEAL, lw=1.8, title_col=TEAL)
    box(ax, 0.642, 0.725, 0.168, 0.185, "3. Fast Judge", "Strict rubric only\non survivors\n(98% prec & rec)", fc=BG_ORANGE, ec=ORANGE, title_col="#8A5A00")
    box(ax, 0.848, 0.725, 0.124, 0.185, "Clean Pool", "High-signal\nSFT & eval\ncandidates", fc=BG_TEAL, ec=TEAL, title_col=TEAL)

    arrow(ax, 0.176, 0.818, 0.197, 0.818, col=GRAY)
    arrow(ax, 0.388, 0.818, 0.410, 0.818, col=BLUE)
    arrow(ax, 0.611, 0.818, 0.634, 0.818, col=TEAL)
    arrow(ax, 0.818, 0.818, 0.840, 0.818, col=ORANGE)

    box(ax, 0.165, 0.588, 0.675, 0.068,
        "Discarded Early: Structural Dirt, OCR Noise, Bad Ground Truth, Flawed Proofs",
        fc=BG_VERM, ec=VERM, lw=1.0, title_col=VERM, title_sz=7.8)
    arrow(ax, 0.292, 0.717, 0.292, 0.664, col=VERM, lw=1.2, label="structural", ly=0.692, lsz=7.0)
    arrow(ax, 0.510, 0.717, 0.510, 0.664, col=VERM, lw=1.2, label=r"$p < \tau_{95}$ (70% subtle)", ly=0.692, lsz=7.0)
    arrow(ax, 0.726, 0.717, 0.726, 0.664, col=VERM, lw=1.2, label="subtle GT / gap", ly=0.692, lsz=7.0)

    # =========================================================================
    # PANEL B: Zoom-In on Single-Prefill Linear Probing (y in [0.015, 0.525])
    # =========================================================================
    panel_b = FancyBboxPatch((0.012, 0.015), 0.976, 0.510,
                             boxstyle="round,pad=0.006,rounding_size=0.016",
                             facecolor="#FAFBFD", edgecolor=TEAL, linewidth=1.3, zorder=1)
    ax.add_patch(panel_b)
    ax.text(0.030, 0.495, "B. Zoom-In: Single-Prefill Internal-Representation Linear Probing (Zero Decoding)",
            ha="left", va="center", fontsize=9.5, fontweight="bold", color=TEAL, zorder=4)

    # Subtle zoom connectors from Stage 2 to Panel B top edge
    ax.plot([0.418, 0.06], [0.717, 0.528], ls="--", color=TEAL, lw=0.9, alpha=0.55, zorder=2)
    ax.plot([0.603, 0.94], [0.717, 0.528], ls="--", color=TEAL, lw=0.9, alpha=0.55, zorder=2)

    # Step 1: Audit prompt + candidate
    box(ax, 0.028, 0.195, 0.155, 0.235,
        "Audit Prompt\n+ Candidate",
        "Problem (+ answer\nor full proof)\nformatted once",
        fc=BG_GRAY, ec=GRAY, title_y=0.73, body_y=0.31)

    # Step 2: 9B backbone stack
    sx, sy, sw, sh = 0.215, 0.145, 0.200, 0.315
    p_stack = FancyBboxPatch((sx, sy), sw, sh,
                             boxstyle="round,pad=0.008,rounding_size=0.016",
                             facecolor="white", edgecolor=BLUE, linewidth=1.2, zorder=3)
    ax.add_patch(p_stack)
    ax.text(sx + sw / 2, sy + sh - 0.028, "9B Model Prefill (4-bit)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=BLUE, zorder=4)
    ax.text(sx + sw / 2, sy + sh - 0.062, "1 forward pass, 0 decoded tokens", ha="center", va="center",
            fontsize=7.0, color=GRAY, zorder=4)

    layer_specs = [
        (0.160, "L08  (25%)  surface", BG_GRAY, "#9CA3AF", "#555555", False),
        (0.212, "L16  (50%)  mid",     BG_GRAY, "#9CA3AF", "#555555", False),
        (0.264, "L24  (75% FullAttn)", BG_TEAL, TEAL,      TEAL,      True),
        (0.316, "L32 (100%) final",    BG_GRAY, "#9CA3AF", "#555555", False),
    ]
    for ly, ltxt, lfc, lec, ltc, bold in layer_specs:
        lp = FancyBboxPatch((sx + 0.012, ly), sw - 0.024, 0.038,
                            boxstyle="round,pad=0.003,rounding_size=0.008",
                            facecolor=lfc, edgecolor=lec, linewidth=1.3 if bold else 0.75, zorder=4)
        ax.add_patch(lp)
        ax.text(sx + sw / 2, ly + 0.019, ltxt, ha="center", va="center",
                fontsize=7.3, fontweight="bold" if bold else "normal", color=ltc, zorder=5)

    # Step 3: Hidden vector tap
    box(ax, 0.470, 0.195, 0.155, 0.235,
        "Last-Token\nHidden State",
        r"$h_{24} \in \mathbb{R}^{4096}$" + "\naggregates full\nprompt or proof",
        fc=BG_TEAL, ec=TEAL, lw=1.3, title_col=TEAL, title_y=0.73, body_y=0.30)

    # Step 4: Calibrated linear probe
    box(ax, 0.658, 0.195, 0.155, 0.235,
        "Calibrated\nLinear Probe",
        r"$s = w^\top h_{24} + b$" + "\nL2 logistic + OOF\nPlatt scaling",
        fc=BG_BLUE, ec=BLUE, lw=1.3, title_col=BLUE, title_y=0.73, body_y=0.30)

    # Step 5: Outputs
    box(ax, 0.850, 0.330, 0.122, 0.105,
        "KEEP / ROUTE", r"$p \geq \tau_{95}$ (98% rec)",
        fc=BG_TEAL, ec=TEAL, title_col=TEAL, title_sz=8.0, body_sz=7.0, title_y=0.68, body_y=0.30)
    box(ax, 0.850, 0.190, 0.122, 0.105,
        "DROP ($0)", r"$p < \tau_{95}$ (70% rej)",
        fc=BG_VERM, ec=VERM, title_col=VERM, title_sz=8.0, body_sz=7.0, title_y=0.68, body_y=0.30)

    # Arrows across Panel B
    arrow(ax, 0.191, 0.312, 0.207, 0.312, col=GRAY)
    arrow(ax, 0.423, 0.283, 0.462, 0.305, col=TEAL, lw=1.6, label="tap L24", lx=0.443, ly=0.252, lsz=7.0)
    arrow(ax, 0.633, 0.312, 0.650, 0.312, col=BLUE, lw=1.4)
    arrow(ax, 0.821, 0.352, 0.842, 0.378, col=TEAL, lw=1.3)
    arrow(ax, 0.821, 0.272, 0.842, 0.245, col=VERM, lw=1.3)

    # Clean 2-line footer ribbon strictly inside Panel B
    ax.text(0.50, 0.072,
            r"Conformal threshold $\tau_{95} = \mathrm{Quantile}_{0.05}$ on held-out valid calibration rows (0% test leakage)" + "\n"
            "Dirty prompts: 0.956 AUROC (10/10 OCR, 70% drop @ 98% recall)  |  "
            "Proof flaws: 0.913 AUROC (80% subtle-flaw, 85.2% late-error catch)",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color="#222222", linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", lw=0.8), zorder=4)

    fig.savefig(OUT / "fig_pipeline_probes.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig_pipeline_probes.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Generated clean fig_pipeline_probes.{pdf,png}")


if __name__ == "__main__":
    make_diagram()
