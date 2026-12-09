"""Thesis Figure 6 / slide figure: the same label-free clustering on the whole
public library.

(A) average-linkage dendrogram of the 1,199 dereplicated genomes -- every
    rotatable library genome plus the Korean panel and the two Japanese
    recombinants -- cut at the 94 % strain threshold. The three groups that
    carry Korean or Japanese members are coloured; the other 29 are grey.

(B) group size against the number of countries each group draws on. G3 is the
    only group above 40 members that is not geographically mixed.

Inputs are written by scripts/run_global_strain_clustering.py and
scripts/summarise_global_clusters.py.

Usage:
    python make_figure6_global_clusters.py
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
       / "global_strain_clusters_2026-10")
OUT = HERE / "figure6_global_clusters.png"

CUT = 0.94
DEREP = 0.999
C_IL = "#2E6B9E"
C_MD = "#C98A3C"
C_NEW = "#7B4EA3"
C_CUT = "#B23A48"
GREY = "#B4B4B4"
INK = "#1A1A1A"
MUTE = "#6E6E6E"

LABEL = {1: "G1  TYLCV-IL", 2: "G2  TYLCV-Mild", 3: "G3  HYVV-type"}
COLS = {1: C_IL, 2: C_MD, 3: C_NEW}


def main():
    meta = json.loads((RES / "names.json").read_text(encoding="utf8"))
    names, tag = meta["names"], meta["tag"]
    D = np.load(RES / "distance_matrix.npy")
    idx = {n: i for i, n in enumerate(names)}
    country = json.loads((RES / "country_cache.json").read_text(encoding="utf8"))
    alias = {"Korea (panel)": "South Korea", "Korea": "South Korea",
             "Republic of Korea": "South Korea", "USA": "United States",
             "Viet Nam": "Vietnam"}
    country = {k: alias.get(v, v) for k, v in country.items()}

    keep = []
    for n in sorted(names, key=lambda x: (0 if tag[x].startswith("KR") else 1, x)):
        i = idx[n]
        if not any(1 - D[i, idx[k]] >= DEREP for k in keep):
            keep.append(n)
    ki = [idx[k] for k in keep]
    Dk = D[np.ix_(ki, ki)].astype(float)
    Z = linkage(squareform(Dk, checks=False), method="average")
    lab = fcluster(Z, t=1 - CUT, criterion="distance")
    cnt = collections.Counter(lab)
    order = {c: r for r, (c, _) in enumerate(cnt.most_common(), 1)}
    rank = np.array([order[c] for c in lab])
    print(f"{len(names)} -> {len(keep)} representatives, "
          f"{len(cnt)} groups", flush=True)

    n = len(keep)
    link_cols = {}
    for i, row in enumerate(Z):
        a, b = int(row[0]), int(row[1])
        ca = rank[a] if a < n else link_cols.get(a)
        cb = rank[b] if b < n else link_cols.get(b)
        link_cols[n + i] = ca if ca == cb else 0

    # The deepest joins are a handful of far-diverged library entries -- the
    # worst pair is 54.6 % -- and letting them set the y range squashes every
    # group into the bottom tenth of the panel. 1,189 of the 1,198 merges
    # happen above 90 % identity, so the axis stops there and the nine deeper
    # joins are clipped, which the caption states.
    YTOP = 0.105

    fig = plt.figure(figsize=(19.0, 6.8), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1.0], wspace=0.16,
                          left=0.042, right=0.988, top=0.88, bottom=0.22)

    # ---------------- A ----------------
    ax = fig.add_subplot(gs[0, 0])
    dendrogram(Z, ax=ax, no_labels=True, color_threshold=1 - CUT,
               above_threshold_color="#CCCCCC",
               link_color_func=lambda k: COLS.get(link_cols.get(k, 0), GREY))
    ax.axhline(1 - CUT, color=C_CUT, ls="--", lw=1.4)
    ax.text(0.995, 1 - CUT + 0.0015, "94 % strain threshold", color=C_CUT,
            fontsize=8.5, ha="right", va="bottom",
            transform=ax.get_yaxis_transform())
    yt = [v / 100 for v in range(0, 11, 2)]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{100 * (1 - v):.0f}" for v in yt], fontsize=8.5)
    ax.set_ylabel("pairwise identity (%)", fontsize=9.5)
    ax.set_title("A. The whole library, clustered on sequence alone",
                 fontsize=11, fontweight="bold", loc="left", pad=10, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    leaves = dendrogram(Z, no_plot=True)["leaves"]
    pos = collections.defaultdict(list)
    for j, leaf in enumerate(leaves):
        pos[rank[leaf]].append(j)
    # annotations sit in axes fraction on y so they do not move with the ylim
    tr = ax.get_xaxis_transform()
    for c in (1, 2, 3):
        js = pos[c]
        x0, x1 = (min(js) + 0.5) * 10, (max(js) + 0.5) * 10
        ax.plot([x0, x1], [-0.035, -0.035], transform=tr, color=COLS[c],
                lw=3.6, solid_capstyle="butt", clip_on=False)
        ax.text((x0 + x1) / 2, -0.055, f"{LABEL[c]}\nn = {len(js)}",
                transform=tr, ha="center", va="top", fontsize=9, color=COLS[c],
                fontweight="bold", clip_on=False, linespacing=1.4)
    rest = sum(len(v) for k, v in pos.items() if k > 3)
    ax.text(0.008, -0.125, f"grey:  29 further groups,  n = {rest} in total",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=8.6, color=MUTE)
    ax.set_ylim(-0.002, YTOP)

    # ---------------- B ----------------
    axb = fig.add_subplot(gs[0, 1])
    for c in sorted(pos):
        mem = [keep[i] for i in range(n) if rank[i] == c]
        cs = {country.get(m, "unknown") for m in mem}
        cs.discard("unknown")
        x, y = max(len(cs), 1), len(mem)
        if c <= 3:
            axb.scatter(x, y, s=130, color=COLS[c], zorder=3,
                        edgecolor="white", linewidth=1.2)
            dx, ha = (-1.6, "right") if c == 1 else (1.6, "left")
            axb.annotate(LABEL[c].split()[0], (x, y), xytext=(x + dx, y),
                         fontsize=10, fontweight="bold", color=COLS[c],
                         va="center", ha=ha)
        else:
            axb.scatter(x, y, s=42, color=GREY, zorder=2, alpha=0.85,
                        edgecolor="white", linewidth=0.8)
    axb.set_xscale("linear")
    axb.set_yscale("log")
    axb.set_xlabel("number of countries the group draws on", fontsize=9.5)
    axb.set_ylabel("genomes in group", fontsize=9.5)
    axb.set_xlim(0, 36)
    axb.set_ylim(0.7, 1800)
    axb.axhline(40, color="#999999", ls=":", lw=1.1)
    axb.text(35.4, 44, "40 genomes", fontsize=8, color="#888888", ha="right")
    axb.tick_params(labelsize=8.5)
    axb.grid(color="#EDEDED", lw=0.7)
    axb.set_axisbelow(True)
    for s in ("top", "right"):
        axb.spines[s].set_visible(False)
    axb.set_title("B. Size against geographic spread",
                  fontsize=11, fontweight="bold", loc="left", pad=10, color=INK)
    axb.annotate("only large group\nconfined to one region\n(Korea and Japan)",
                 xy=(2, 63), xytext=(9.5, 7.5), fontsize=8.6, color=C_NEW,
                 linespacing=1.5,
                 arrowprops=dict(arrowstyle="->", color=C_NEW, lw=1.2,
                                 connectionstyle="arc3,rad=-0.25"))

    fig.text(0.042, 0.030,
             "1,199 genomes after dereplication at 99.9 %, which removes 58 "
             "GenBank re-deposits of panel isolates.  Identities from a "
             "reference-anchored projection validated against exact pairwise "
             "alignment\n(mean absolute error 0.091 pp, 99.52 % agreement on "
             "the threshold call).  Labels attached after clustering.  Panel A "
             "is cut at 90 %: 1,189 of the 1,198 joins fall above it, and the "
             "nine deeper ones are clipped.",
             fontsize=8, color=MUTE, linespacing=1.5)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
