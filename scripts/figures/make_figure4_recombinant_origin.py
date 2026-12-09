"""Thesis Figure 4: KG4 and REC carry a recombinant replication-associated region that is
shared with the Japanese TYLCV-Mld x HYVV recombinants.

(A) and (B) windowed nucleotide identity of the KG4 and REC consensus genomes
    against the putative major parent (TYLCV-Mild), the other reference strain
    (TYLCV-IL) and the putative minor parent (honeysuckle yellow vein virus),
    plotted on query coordinates after rotation to the nonanucleotide origin.
    The shaded span is the replication-associated region (C1/Rep 5-prime two thirds plus
    the whole of C4).

(C) whole-genome identity of every KG group to the two Japanese recombinants
    Rec71 and Rec103, against the 94 % begomovirus strain threshold.

Inputs are written by scripts/run_recombinant_origin_vs_japan.py.

Usage:
    python make_figure4_recombinant_origin.py
"""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
KOR = HERE.parent.parent / "01_RdRp_TYLCV_Project_Korea" / "results"
RES = KOR / "strain_demarcation_2026-10"
MERGED = KOR / "kg_placement_merged_2026-10"
OUT = HERE / "figure4_recombinant_origin.png"

C_IL = "#2E6B9E"      # TYLCV-IL
C_MD = "#C98A3C"      # TYLCV-Mild
C_HY = "#7B4EA3"      # HYVV
C_R71 = "#3F7F72"     # Rec71
C_R103 = "#8FC0B4"    # Rec103
C_CUT = "#B23A48"     # threshold

BLOCK = (1950, 2650)
CUT = 94.0
GROUPS = ["KG1", "KG2", "KG3", "KG4", "KG5", "REC"]

REFSTYLE = {
    "TYLCV-Mild": (C_MD, "-"),
    "TYLCV-IL": (C_IL, "-"),
    "HYVV (AB178945)": (C_HY, "-"),
}


def load_profiles():
    prof = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(RES / "window_profile_vs_donors.tsv", encoding="utf8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["reference"] in REFSTYLE:
                prof[r["group"]][r["reference"]].append(
                    (int(r["position"]), float(r["identity"]) * 100))
    return prof


def load_table():
    out = collections.defaultdict(dict)
    with open(MERGED / "table7_vs_japanese.tsv", encoding="utf8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out[r["group"]]["Rec71"] = float(r["Rec71"])
            out[r["group"]]["Rec103"] = float(r["Rec103"])
    return out


def panel_profile(ax, series, title, letter):
    ax.axvspan(BLOCK[0], BLOCK[1], color="#D9D9D9", alpha=0.55, zorder=0, lw=0)
    for ref, (col, ls) in REFSTYLE.items():
        pts = sorted(series.get(ref, []))
        if pts:
            ax.plot([p for p, _ in pts], [v for _, v in pts],
                    color=col, ls=ls, lw=1.7, label=ref, zorder=3)
    ax.set_xlim(0, max(p for s in series.values() for p, _ in s) + 100)
    ax.set_ylim(55, 102)
    ax.set_xlabel("position in rotated genome (nt)", fontsize=9)
    ax.set_ylabel("windowed identity (%)", fontsize=9)
    ax.set_title(title, fontsize=10, loc="left", pad=16)
    ax.text(-0.09, 1.10, letter, transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top")
    ax.text((BLOCK[0] + BLOCK[1]) / 2, 58.5, "replication-associated region",
            ha="center", va="bottom", fontsize=8, color="#444444")
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E8E8E8", lw=0.7, zorder=0)
    ax.set_axisbelow(True)


def panel_bars(ax, tab):
    x = range(len(GROUPS))
    w = 0.38
    r71 = [tab[g]["Rec71"] for g in GROUPS]
    r103 = [tab[g]["Rec103"] for g in GROUPS]
    ax.bar([i - w / 2 for i in x], r71, w, color=C_R71, edgecolor="white",
           label="identity to Rec71 (LC917502)", zorder=3)
    ax.bar([i + w / 2 for i in x], r103, w, color=C_R103, edgecolor="white",
           label="identity to Rec103 (LC917503)", zorder=3)
    ax.axhline(CUT, color=C_CUT, ls="--", lw=1.4, zorder=4)
    for i, g in enumerate(GROUPS):
        if max(r71[i], r103[i]) >= CUT:
            ax.text(i, max(r71[i], r103[i]) + 0.28, "same strain",
                    ha="center", fontsize=8, color="#1B5E4A", fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(GROUPS, fontsize=9)
    ax.set_ylim(90.5, 98.0)
    ax.set_ylabel("whole-genome identity (%)", fontsize=9)
    ax.set_title("Whole-genome identity to the Japanese TYLCV-Mld x HYVV "
                 "recombinants", fontsize=10, loc="left", pad=16)
    ax.text(-0.045, 1.10, "C", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top")
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E8E8E8", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    _cut_handle = Line2D([0], [0], color=C_CUT, ls="--", lw=1.4,
                         label="94 % begomovirus strain threshold")
    _h, _l = ax.get_legend_handles_labels()
    ax.legend(_h + [_cut_handle], _l + [_cut_handle.get_label()],
              fontsize=8.5, frameon=False, loc="upper left", ncol=3,
              columnspacing=1.6, handlelength=1.8)


def main():
    prof = load_profiles()
    tab = load_table()

    fig = plt.figure(figsize=(11.0, 7.4), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05],
                          hspace=0.52, wspace=0.22,
                          left=0.075, right=0.985, top=0.9, bottom=0.095)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, :])

    panel_profile(axa, prof["KG4"], "KG4 consensus against candidate parents",
                  "A")
    panel_profile(axb, prof["REC"], "REC consensus against candidate parents",
                  "B")
    axa.legend(fontsize=8.5, frameon=False, loc="lower left", ncol=1)
    panel_bars(axc, tab)

    fig.text(0.075, 0.018,
             "200 nt windows, 25 nt step, identity by pairwise gap deletion; "
             "genomes rotated to the TAATATTAC origin.  "
             "Rec71 and Rec103 from Nakajima et al., Phytopathology 2026;116:1508-1518.",
             fontsize=7.6, color="#555555")
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")

    # standalone panels for the slide deck
    f2 = plt.figure(figsize=(11.2, 4.3), dpi=300)
    g2 = f2.add_gridspec(1, 2, wspace=0.2, left=0.07, right=0.985,
                         top=0.84, bottom=0.14)
    a1, a2 = f2.add_subplot(g2[0, 0]), f2.add_subplot(g2[0, 1])
    panel_profile(a1, prof["KG4"], "KG4 consensus against candidate parents", "A")
    panel_profile(a2, prof["REC"], "REC consensus against candidate parents", "B")
    a1.legend(fontsize=8.5, frameon=False, loc="lower left")
    p1 = OUT.with_name("figure4_slide_panelsAB.png")
    f2.savefig(p1, bbox_inches="tight", facecolor="white")
    print(f"wrote {p1}")

    f3 = plt.figure(figsize=(11.2, 4.1), dpi=300)
    a3 = f3.add_subplot(111)
    panel_bars(a3, tab)
    a3.set_title("Whole-genome identity to the Japanese TYLCV-Mld x HYVV "
                 "recombinants", fontsize=11, loc="left", pad=16)
    p2 = OUT.with_name("figure4_slide_panelC.png")
    f3.savefig(p2, bbox_inches="tight", facecolor="white")
    print(f"wrote {p2}")


if __name__ == "__main__":
    main()
