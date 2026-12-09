"""Thesis Figure 5: strain-level groups formed without using the KG labels.

(A) average-linkage dendrogram of 330 genomes -- the 194-isolate Korean panel,
    every library genome carrying an IL or Mild strain label, and the two
    Japanese TYLCV-Mld by HYVV recombinants -- cut at the 94 % begomovirus
    strain threshold. Labels are attached after clustering, never used to form
    it.

(B) within-cluster and between-cluster pairwise identity for the three groups
    the cut produces, against the same threshold.

Inputs are written by scripts/run_unsupervised_strain_clustering.py.

Usage:
    python make_figure5_unsupervised_clusters.py
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parent
RES = (HERE.parent.parent / "01_RdRp_TYLCV_Project_Korea" / "results"
       / "unsupervised_strain_clusters_2026-10")
OUT = HERE / "figure5_unsupervised_clusters.png"

CUT = 0.94
C_IL = "#2E6B9E"
C_MD = "#C98A3C"
C_NEW = "#7B4EA3"
C_CUT = "#B23A48"
INK = "#1A1A1A"
MUTE = "#6E6E6E"

NAMES = {1: "TYLCV-IL group", 2: "TYLCV-Mild group",
         3: "HYVV-type group"}
SHORT = {1: "IL", 2: "Mild", 3: "HYVV-type"}
COLS = {1: C_IL, 2: C_MD, 3: C_NEW}


def main():
    meta = json.loads((RES / "names.json").read_text(encoding="utf8"))
    names, tag = meta["names"], meta["tag"]
    D = np.load(RES / "distance_matrix.npy")
    cond = squareform(D, checks=False)
    Z = linkage(cond, method="average")
    lab = fcluster(Z, t=1 - CUT, criterion="distance")

    cnt = collections.Counter(lab)
    order = {c: r for r, (c, _) in enumerate(cnt.most_common(), 1)}
    rank = np.array([order[c] for c in lab])
    idx_of = {n: i for i, n in enumerate(names)}

    link_cols = {}
    n = len(names)
    for i, row in enumerate(Z):
        a, b = int(row[0]), int(row[1])
        ca = rank[a] if a < n else link_cols.get(a)
        cb = rank[b] if b < n else link_cols.get(b)
        link_cols[n + i] = ca if ca == cb else 0

    fig = plt.figure(figsize=(13.2, 6.6), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.26,
                          left=0.055, right=0.985, top=0.88, bottom=0.22)

    # ---------------- A: dendrogram ----------------
    ax = fig.add_subplot(gs[0, 0])
    dendrogram(
        Z, ax=ax, no_labels=True, color_threshold=1 - CUT,
        above_threshold_color="#BBBBBB",
        link_color_func=lambda k: COLS.get(link_cols.get(k, 0), "#BBBBBB"))
    ax.axhline(1 - CUT, color=C_CUT, ls="--", lw=1.4)
    ax.text(0.995, 1 - CUT + 0.0015, "94 % strain threshold", color=C_CUT,
            fontsize=8.5, ha="right", va="bottom", transform=ax.get_yaxis_transform())
    yt = [0.0, 0.02, 0.04, 0.06, 0.08]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{100 * (1 - v):.0f}" for v in yt], fontsize=8.5)
    ax.set_ylabel("pairwise identity (%)", fontsize=9.5)
    ax.set_title("A. Average-linkage clustering on sequence alone",
                 fontsize=11, fontweight="bold", loc="left", pad=10, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # cluster annotations under the dendrogram
    leaves = dendrogram(Z, no_plot=True)["leaves"]
    pos = {}
    for j, leaf in enumerate(leaves):
        pos.setdefault(rank[leaf], []).append(j)
    for c, js in sorted(pos.items()):
        x0, x1 = (min(js) + 0.5) * 10, (max(js) + 0.5) * 10
        comp = collections.Counter(
            tag[names[l]] for l in leaves if rank[l] == c)
        kr = sum(v for k, v in comp.items() if k.startswith("KR"))
        jp = sum(v for k, v in comp.items() if k.startswith("JP"))
        ref = sum(v for k, v in comp.items() if k.startswith("ref"))
        ax.plot([x0, x1], [-0.0075, -0.0075], color=COLS[c], lw=3.4,
                solid_capstyle="butt", clip_on=False)
        ax.text((x0 + x1) / 2, -0.0098, f"{NAMES[c]}\nn = {len(js)}",
                ha="center", va="top", fontsize=8.4, color=COLS[c],
                fontweight="bold", clip_on=False, linespacing=1.4)
        ax.text((x0 + x1) / 2, -0.0172,
                f"KR {kr} / ref {ref}" + (f" / JP {jp}" if jp else ""),
                ha="center", va="top", fontsize=7.6, color=MUTE, clip_on=False)
    ax.set_ylim(-0.004, max(Z[:, 2]) * 1.02)

    # ---------------- B: cohesion ----------------
    axb = fig.add_subplot(gs[0, 1])
    groups = {c: [idx_of[names[i]] for i in range(n) if rank[i] == c]
              for c in sorted(pos)}
    data, labels, colours = [], [], []
    for c in sorted(groups):
        ii = groups[c]
        sub = D[np.ix_(ii, ii)]
        tri = sub[np.triu_indices(len(ii), 1)]
        data.append(100 * (1 - tri))
        labels.append("within\n" + SHORT[c])
        colours.append(COLS[c])
    pairs = [(1, 2), (1, 3), (2, 3)]
    for a, b in pairs:
        sub = D[np.ix_(groups[a], groups[b])]
        data.append(100 * (1 - sub.ravel()))
        labels.append(SHORT[a] + " vs\n" + SHORT[b])
        colours.append("#9A9A9A")

    bp = axb.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                     medianprops=dict(color="white", lw=1.6),
                     whiskerprops=dict(color="#777777"),
                     capprops=dict(color="#777777"))
    for patch, col in zip(bp["boxes"], colours):
        patch.set_facecolor(col)
        patch.set_edgecolor("white")
    axb.axhline(100 * CUT, color=C_CUT, ls="--", lw=1.4)
    axb.text(0.5, 100 * CUT - 0.25, "94 %", color=C_CUT, fontsize=8.5,
             ha="left", va="top")
    axb.set_xticklabels(labels, fontsize=8.2, linespacing=1.4)
    axb.set_ylabel("pairwise identity (%)", fontsize=9.5)
    axb.set_ylim(88.5, 100.4)
    axb.tick_params(axis="y", labelsize=8.5)
    axb.set_title("B. The new group is as coherent as TYLCV-IL",
                  fontsize=11, fontweight="bold", loc="left", pad=10, color=INK)
    axb.grid(axis="y", color="#EDEDED", lw=0.7)
    axb.set_axisbelow(True)
    for s in ("top", "right"):
        axb.spines[s].set_visible(False)

    fig.text(0.055, 0.035,
             "330 genomes; labels attached after clustering, never used to "
             "form it.  Identity by pairwise gap deletion on origin-rotated "
             "genomes.\nAverage linkage; single linkage merges all 330 into "
             "one cluster and complete linkage splits TYLCV-IL in two.",
             fontsize=7.6, color=MUTE, linespacing=1.5)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
