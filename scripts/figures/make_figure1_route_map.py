"""Thesis Figure 1: route map of the supervised Korean panel.

Redrawn because the generator used for the 2026-10-08 version was not kept, and
three things in that version are now wrong:

  * it showed KG5 as "KG5 / 6"; KG6 was an internal subdivision and does not
    exist in the published grouping
  * it carried the code identifiers wild_like and KG3_like, which are prose
    elsewhere in the thesis
  * it quoted dN/dS values that have since been recomputed, and quoted them
    next to panel counts from a different denominator

Counts are the 211-isolate modelling panel, which is what Section 2.1 and
Table 1 describe. dN/dS is left to Figure 3 so that the two denominators (211
modelling isolates, 194 full genomes) are never mixed inside one panel.

Usage:
    python make_figure1_route_map.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

INK = "#1A1A1A"
MUTE = "#555555"
C_IL = "#2E6B9E"
C_KG3 = "#C9792C"
C_NEW = "#B04A2A"
C_MILD = "#3F7F55"

# title, strain class, route label, n, note, colour
BOXES = [
    ("KG1-2", "TYLCV-IL", "wild-like", 50,
     "wild-like reference\nTy-1 remains effective", C_IL),
    ("KG3", "TYLCV-IL", "KG3-like", 33,
     "IR / V1-weighted\nnoncoding route", C_KG3),
    ("KG4 + REC", "neither class", "escape side", 66,
     "C4-led coding route\nrecombinant Rep region", C_NEW),
    ("KG5", "TYLCV-Mild", "escape side", 62,
     "Mild lineage background\nno C4 selection signal", C_MILD),
]

# Hard-wrapped: matplotlib does not wrap text, so every line break here is
# load-bearing.  Lines are kept under ~105 characters, which is what fits the
# footer box at fontsize 11.2; fit() below checks this rather than trusting it.
INTERP = "\n".join([
    "A single global escape boundary was not sufficient, especially around KG3, so the framework",
    "separates wild-like, KG3-like and the escape side while preserving an explicit unresolved state.",
    "Lineage placement against 95 reference genomes then resolved the escape side further: KG5 sits",
    "inside the TYLCV-Mild cluster, whereas KG4 and REC are assignable to neither reference class",
    "and carry a replication-associated region of non-TYLCV origin together with the C4 signal.",
])


def main():
    fig = plt.figure(figsize=(14.5, 8.4), facecolor="white", dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.5, 0.955, "Korean TYLCV resistance-breaking routes in the "
            "supervised panel", ha="center", va="center", fontsize=20,
            fontweight="bold", color=INK)
    ax.text(0.5, 0.915, "Sequence-first hierarchical route-calling, with the "
            "escape side resolved by lineage placement   (n = 211)",
            ha="center", va="center", fontsize=11.5, color=MUTE)

    top = FancyBboxPatch((0.30, 0.805), 0.40, 0.075,
                         boxstyle="round,pad=0.012,rounding_size=0.025",
                         fc="#F5F7FA", ec="#C8D0D8", lw=1.6)
    ax.add_patch(top)
    ax.text(0.50, 0.858, "Supervised Korean panel", ha="center", va="center",
            fontsize=15, fontweight="bold", color=INK)
    ax.text(0.50, 0.826, "phenotype-linked internal framework only",
            ha="center", va="center", fontsize=10, color=MUTE)

    xs = [0.145, 0.382, 0.618, 0.855]
    w = 0.200
    for x, (title, cls, route, n, note, col) in zip(xs, BOXES):
        ax.add_patch(FancyArrowPatch((0.50, 0.800), (x, 0.716),
                                     arrowstyle="-|>", mutation_scale=16,
                                     lw=1.8, color=col))
        ax.add_patch(FancyBboxPatch((x - w / 2, 0.565), w, 0.145,
                                    boxstyle="round,pad=0.014,rounding_size=0.025",
                                    fc=col + "1A", ec=col, lw=2))
        ax.text(x, 0.678, cls, ha="center", va="center", fontsize=11,
                fontweight="bold", style="italic", color=col)
        ax.text(x, 0.638, title, ha="center", va="center", fontsize=18,
                fontweight="bold", color=INK)
        ax.text(x, 0.597, f"{route}     n = {n}", ha="center", va="center",
                fontsize=11, color=MUTE)
        ax.text(x, 0.505, note, ha="center", va="center", fontsize=12,
                color=INK, linespacing=1.5)

    # the two right-hand boxes were one branch before lineage placement
    ax.plot([xs[2] - w / 2, xs[3] + w / 2], [0.432, 0.432], color="#9A9A9A",
            lw=1.3)
    for xx in (xs[2] - w / 2, xs[3] + w / 2):
        ax.plot([xx, xx], [0.432, 0.445], color="#9A9A9A", lw=1.3)
    ax.text((xs[2] + xs[3]) / 2, 0.408,
            "previously reported as one branch (KG4,5/REC)", ha="center",
            va="center", fontsize=10.5, style="italic", color="#8A8A8A")

    fx, fy, fw, fh = 0.085, 0.112, 0.83, 0.232
    foot = FancyBboxPatch((fx, fy), fw, fh,
                          boxstyle="round,pad=0.016,rounding_size=0.02",
                          fc="#FAFBFC", ec="#D9E0E6", lw=1.2)
    ax.add_patch(foot)
    ax.text(0.5, 0.311, "Interpretation", ha="center", va="center",
            fontsize=13, fontweight="bold", color=INK)
    body = ax.text(0.5, 0.203, INTERP, ha="center", va="center", fontsize=11.2,
                   color=INK, linespacing=1.6)

    # The interpretation text used to run past the box edge, because
    # matplotlib clips nothing and wraps nothing.  Measure it instead.
    fig.canvas.draw()
    bb = body.get_window_extent(fig.canvas.get_renderer()).transformed(
        ax.transAxes.inverted())
    pad = 0.016
    slack = min(bb.x0 - (fx - pad), (fx + fw + pad) - bb.x1,
                bb.y0 - (fy - pad), 0.311 - 0.014 - bb.y1)
    print(f"  interpretation box slack: {slack:+.4f} axes units")
    if slack < 0:
        raise SystemExit("interpretation text overflows its box; shorten "
                         "INTERP lines or enlarge the footer box")

    for ext in ("png", "svg"):
        fig.savefig(OUT / f"figure1_route_map_submission.{ext}",
                    bbox_inches="tight", facecolor="white")
    print("figure 1 (route map) regenerated")


if __name__ == "__main__":
    main()
