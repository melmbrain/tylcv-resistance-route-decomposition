# -*- coding: utf-8 -*-
"""Redraw thesis Figure 9 (route-space view) from the saved coordinate tables.

The figure shipped with the thesis was rendered by a script that no longer exists in
the project; `scripts/legacy_archive/build_route_space_visualizations.py` produces a
different panel B (different axis label, different palette, corner annotations that
the thesis render lacks).  This script reproduces the submitted figure from the two
coordinate tables that run left behind, so Figure 9 is reproducible again, and fixes
panel B, which could not be read as drawn:

  * The y axis was labelled "escape-side probability axis".  It is not escape
    probability: it is P(escape) x P(subtype is not KG3).  A KG3 isolate is an escape
    isolate and still sits at y = 0, so the old label invited the reader to conclude
    that KG3 does not break resistance.  Relabelled to what is plotted.
  * The grey y = x diagonal reads as a parity or calibration line and is neither.
    The real constraint is x + y = P(escape side), so the anti-diagonal is drawn and
    labelled instead.
  * The 0.80 route-call lines carried no label.
  * 128 of the 212 points are stacked at (0.00, 0.99) and read as three markers, so
    the legend now carries the counts.

Writes into figures/ at the repository root.  Pass --out <dir> to write elsewhere.
Inputs are the two coordinate tables under results/route_space_2026-06-02/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

plt.rcParams.update({"svg.fonttype": "none"})

REPO = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else REPO / "figures"

SRC = REPO / "results" / "route_space_2026-06-02"
COORD_TSV = SRC / "route_space_pca_coordinates.tsv"
PROB_TSV = SRC / "route_probability_map_points.tsv"

# Palette sampled from the submitted figure so panel A is unchanged.
GROUP_COLORS = {
    "KG1/2": "#4A7FB5",
    "KG3": "#E08A3C",
    "KG4": "#C0563A",
    "REC": "#D98E6A",
    "KG5": "#4F8A62",
}
GROUP_ORDER = ["KG1/2", "KG3", "KG4", "REC", "KG5"]
GROUP_LINEAGE = {
    "KG1/2": "(TYLCV-IL)",
    "KG3": "(TYLCV-IL)",
    "KG4": "(neither lineage)",
    "REC": "(neither lineage)",
    "KG5": "(TYLCV-Mild)",
}
# Panel B keeps wild-like blue, but the two escape routes are pulled apart in hue:
# as submitted they were #E08A3C and #C0563A, two warm tones that are hard to tell
# apart at print size in a panel where the clusters nearly touch.
ROUTE_COLORS = {"wild-like": "#4A7FB5", "KG3-like": "#E08A3C", "KG4/5/REC-like": "#7D4E9B"}
ROUTE_ORDER = ["wild-like", "KG3-like", "KG4/5/REC-like"]

PC1_VAR, PC2_VAR = 17.7, 13.9
CUT = 0.80


def draw_pca(ax: plt.Axes, coord: pd.DataFrame) -> None:
    for group in GROUP_ORDER:
        sub = coord[coord["pca_group_publication"] == group]
        ax.scatter(sub["PC1"], sub["PC2"], s=34, color=GROUP_COLORS[group],
                   edgecolor="white", linewidth=0.4, alpha=0.85, zorder=3)

    label_offset = {"KG1/2": (4.6, -0.6), "KG3": (-2.6, 2.3), "KG4": (0, 2.6),
                    "REC": (0, 2.4), "KG5": (0, 2.4)}
    for group in GROUP_ORDER:
        sub = coord[coord["pca_group_publication"] == group]
        dx, dy = label_offset[group]
        ax.text(sub["PC1"].median() + dx, sub["PC2"].median() + dy, group,
                color=GROUP_COLORS[group], fontsize=11, fontweight="bold",
                ha="center", va="center", zorder=4)

    ax.axhline(0, color="#D7DCE2", linewidth=0.8, zorder=0)
    ax.axvline(0, color="#D7DCE2", linewidth=0.8, zorder=0)
    ax.margins(0.10)
    ax.set_xlabel("PC1 (%.1f%% variance)" % PC1_VAR)
    ax.set_ylabel("PC2 (%.1f%% variance)" % PC2_VAR)
    ax.set_title("A. PCA projection of sequence-feature geometry", loc="left",
                 fontsize=13, fontweight="bold")
    ax.grid(alpha=0.16)

    ax.legend(handles=[Line2D([0], [0], marker="o", color="none",
                              markerfacecolor=GROUP_COLORS[g], markersize=7,
                              label="%s  %s" % (g, GROUP_LINEAGE[g]))
                       for g in GROUP_ORDER],
              frameon=False, loc="upper center", fontsize=8.5)

    ax.text(0.01, -0.145,
            "The escape side previously drawn as one envelope (KG4,5/REC) spans three separated clusters.\n"
            "Lineage placement assigns KG5 to TYLCV-Mild and leaves KG4 and REC in neither reference lineage.",
            transform=ax.transAxes, color="#626B76", fontsize=8.2, va="top")


def draw_probability_map(ax: plt.Axes, prob: pd.DataFrame) -> None:
    current = prob[prob["cohort"] == "current_194_oof"]
    update = prob[prob["cohort"] == "kg_211_not_exact"]

    # x + y = 1 - P(wild-like), so the anti-diagonal is the "certain escape" edge.
    ax.plot([0, 1], [1, 0], color="#A8B0BA", linewidth=1, linestyle="--",
            alpha=0.8, zorder=1)
    ax.text(0.45, 0.55, "x + y = P(escape side)", color="#8A939E", fontsize=8.6,
            rotation=-45, rotation_mode="anchor", ha="center", va="bottom", zorder=1)

    ax.axvline(CUT, color=ROUTE_COLORS["KG3-like"], linestyle=":", linewidth=1.2,
               alpha=0.8, zorder=1)
    ax.axhline(CUT, color=ROUTE_COLORS["KG4/5/REC-like"], linestyle=":", linewidth=1.2,
               alpha=0.8, zorder=1)
    ax.text(CUT - 0.016, 0.30, "0.80 route-call cut", color=ROUTE_COLORS["KG3-like"],
            fontsize=8.2, rotation=90, va="bottom", ha="right", zorder=1)
    ax.text(0.0, CUT + 0.016, "0.80 route-call cut",
            color=ROUTE_COLORS["KG4/5/REC-like"], fontsize=8.2, va="bottom",
            ha="left", zorder=1)

    for route in ROUTE_ORDER:
        sub = current[current["route_publication"] == route]
        ax.scatter(sub["prob_KG3_like"], sub["prob_KG46_REC_like"], s=42,
                   color=ROUTE_COLORS[route], edgecolor="white", linewidth=0.5,
                   alpha=0.62, zorder=3)
    for route in ROUTE_ORDER:
        sub = update[update["route_publication"] == route]
        if sub.empty:
            continue
        ax.scatter(sub["prob_KG3_like"], sub["prob_KG46_REC_like"], s=105,
                   color=ROUTE_COLORS[route], marker="X", edgecolor="#20252B",
                   linewidth=0.85, alpha=0.96, zorder=4)

    ax.text(0.185, 1.005, "KG4,5/REC-like\nhigh-confidence corner",
            color=ROUTE_COLORS["KG4/5/REC-like"], fontsize=9.0, weight="bold",
            ha="left", va="top", zorder=5)
    ax.text(0.995, 0.105, "KG3-like\nhigh-confidence corner",
            color=ROUTE_COLORS["KG3-like"], fontsize=9.0, weight="bold",
            ha="right", va="bottom", zorder=5)
    ax.text(0.015, 0.115, "wild-like /\nlow escape", color=ROUTE_COLORS["wild-like"],
            fontsize=9.0, weight="bold", va="bottom", zorder=5)

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("KG3-like route probability\nP(escape) $\\times$ P(subtype is KG3)")
    ax.set_ylabel("KG4,5/REC-like route probability\nP(escape) $\\times$ P(subtype is not KG3)")
    ax.set_title("B. Model-probability view, not a validation metric", loc="left",
                 fontsize=13, fontweight="bold")
    ax.grid(alpha=0.16)

    counts = prob["route_publication"].value_counts()
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#777",
               markeredgecolor="white", markersize=7, label="194 OOF panel"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#777",
               markeredgecolor="#20252B", markersize=8, label="211 update, not exact"),
    ]
    handles.extend(
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ROUTE_COLORS[r],
               markersize=7, label="%s  (n = %d)" % (r, counts.get(r, 0)))
        for r in ROUTE_ORDER
    )
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=8.5)

    ax.text(0.01, -0.145,
            "Colour is the assigned route, position is what the model gave it. Points stack: the KG4,5/REC-like corner holds "
            "%d isolates.\nX markers: 211-panel accessions that are not exact matches to the 194 OOF set."
            % int(counts.get("KG4/5/REC-like", 0)),
            transform=ax.transAxes, color="#626B76", fontsize=8.2, va="top")


def main() -> None:
    coord = pd.read_csv(COORD_TSV, sep="\t")
    prob = pd.read_csv(PROB_TSV, sep="\t")

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 8.05), facecolor="white")
    draw_pca(axes[0], coord)
    draw_probability_map(axes[1], prob)
    fig.suptitle("Exploratory route-space view (not classifier performance)",
                 fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0.045, 1, 0.965])

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "Figure9_route_space.png", dpi=225)
    fig.savefig(OUT / "Figure9_route_space.svg")
    plt.close(fig)
    print("wrote figure 9 to", OUT)


if __name__ == "__main__":
    main()
