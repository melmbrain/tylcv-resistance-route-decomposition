"""Thesis Figure 3 - lineage placement (A) and C4 dN/dS on the resolved split (B).

Panel A uses exactly two colours, one per reference class, so the only thing the
colour encodes is "which class is this bar measured against". Group identity is
carried by the x axis, and the membership band under the axis states the reading.

Numbers come from results/kg_placement_merged_2026-10 (KG6 merged back into KG5)
and results/dnds_decomposition_2026-10, so this figure cannot drift from Tables
4, 5 and 8.

Outputs figure7_lineage_selection_submission.{png,svg} (file name kept for the
docx image swap; the thesis numbers it Figure 3).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300,
                     "axes.edgecolor": "#444444", "axes.linewidth": 0.8})

INK = "#1A1A1A"
MUTE = "#6E6E6E"
WARN = "#B04A2A"
BLUE = "#4A7FB5"
GREEN = "#4F8A62"
C_IL = "#2E6B9E"     # identity to TYLCV-IL
C_MD = "#C98A3C"     # identity to TYLCV-Mild

BASELINE = 0.9238    # mean IL-to-Mild distance

OUT = os.path.dirname(os.path.abspath(__file__))

fig = plt.figure(figsize=(14.0, 6.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.32, top=0.80)
fig.suptitle("Lineage placement resolves the escape side, and C4 selection follows the split",
             fontsize=14, fontweight="bold", y=0.98, color=INK)

# ---------------- A ----------------
ax = fig.add_subplot(gs[0, 0])
ax.set_title("A. Mean identity to reference strain classes", fontsize=11.5,
             fontweight="bold", loc="left", color=INK, pad=26)
grp = ["KG1", "KG2", "KG3", "KG4", "REC", "KG5"]
il = [0.9771, 0.9785, 0.9803, 0.9309, 0.9209, 0.9224]
md = [0.9228, 0.9234, 0.9258, 0.9149, 0.9176, 0.9779]
x = np.arange(len(grp))
w = 0.36
ax.bar(x - w / 2, il, w, color=C_IL, edgecolor="white", label="identity to TYLCV-IL")
ax.bar(x + w / 2, md, w, color=C_MD, edgecolor="white", label="identity to TYLCV-Mild")
ax.axhline(BASELINE, color="#999999", ls="--", lw=1.1)
for xx, a, b in zip(x, il, md):
    ax.text(xx - w / 2, a + 0.0025, "%.3f" % a, ha="center", fontsize=7.2, color=C_IL)
    ax.text(xx + w / 2, b + 0.0025, "%.3f" % b, ha="center", fontsize=7.2, color=C_MD)
ax.set_xticks(x)
ax.set_xticklabels(grp, fontsize=10)
for lab in ax.get_xticklabels():
    lab.set_color(INK)
ax.set_ylim(0.900, 1.0)
ax.set_ylabel("mean pairwise identity", fontsize=9.5)
ax.grid(axis="y", color="#EDEDED", lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
_baseline_handle = Line2D([0], [0], color="#999999", ls="--", lw=1.1,
                         label="IL-to-Mild baseline 0.9238")
_h, _l = ax.get_legend_handles_labels()
ax.legend(_h + [_baseline_handle], _l + [_baseline_handle.get_label()],
          fontsize=8.3, frameon=False, loc="lower center", ncol=3,
          bbox_to_anchor=(0.5, 1.005), columnspacing=1.6, handlelength=1.8)
for x0, x1, lab, cc in [(-0.45, 2.45, "inside TYLCV-IL", C_IL),
                        (2.55, 4.45, "neither class", WARN),
                        (4.55, 5.45, "inside TYLCV-Mild", C_MD)]:
    ax.plot([x0, x1], [-0.085, -0.085], transform=ax.get_xaxis_transform(),
            color=cc, lw=3.2, solid_capstyle="butt", clip_on=False)
    ax.text((x0 + x1) / 2, -0.105, lab, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8.4, color=cc, fontweight="bold")
ax.text(0.0, -0.235,
        "KG1-KG3 sit inside TYLCV-IL and KG5 inside TYLCV-Mild.\n"
        "KG4 and REC are at the between-class baseline for both (Section 3.10).",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.2, color=MUTE,
        linespacing=1.6)

# ---------------- B ----------------
axd = fig.add_subplot(gs[0, 1])
axd.set_title("B. C4 dN/dS on the resolved three-way split", fontsize=11.5,
              fontweight="bold", loc="left", color=INK, pad=10)
arms = ["Mild\n(KG5)\nn = 61", "IL wild\n(KG1 + KG2 + KG3)\nn = 75",
        "KG4 + REC\nn = 58"]
val = [0.635, 0.730, 1.272]
lo = [0.470, 0.597, 1.209]
hi = [0.799, 0.865, 1.339]
cc = [GREEN, BLUE, WARN]
yv = np.arange(len(arms))
for i in range(len(arms)):
    axd.plot([lo[i], hi[i]], [yv[i], yv[i]], color=cc[i], lw=3.0,
             solid_capstyle="round")
    axd.plot(val[i], yv[i], "o", color=cc[i], ms=11, markeredgecolor="white",
             mew=1.4, zorder=3)
    axd.text(hi[i] + 0.045, yv[i], "%.3f" % val[i], va="center", fontsize=10,
             fontweight="bold", color=cc[i])
axd.axvline(1.0, color="#999999", ls="--", lw=1.1)
axd.set_ylim(-0.75, 2.75)
axd.text(1.015, 2.62, "neutral  dN/dS = 1", fontsize=8.2, color="#777777", va="top")
axd.set_yticks(yv)
axd.set_yticklabels(arms, fontsize=9, linespacing=1.5)
axd.set_xlim(0.33, 1.56)
axd.set_xlabel("dN/dS  (95% bootstrap CI)", fontsize=9.5)
axd.text(0.0, -0.115,
         "Nei-Gojobori (NG86), Jukes-Cantor corrected, pairwise;  CI by bootstrap over pairs",
         transform=axd.transAxes, fontsize=7.8, color=MUTE)
axd.grid(axis="x", color="#EDEDED", lw=0.7)
axd.set_axisbelow(True)
for s in ("top", "right", "left"):
    axd.spines[s].set_visible(False)
axd.text(0.0, -0.235,
         "Only KG4 + REC exceeds neutrality at arm level.\n"
         "Decomposed, that value is carried by KG4 x REC cross pairs (Table 8).",
         transform=axd.transAxes, ha="left", va="top", fontsize=8.2, color=MUTE,
         linespacing=1.6)

for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, "figure7_lineage_selection_submission." + ext),
                bbox_inches="tight", facecolor="white")
print("figure 3 (file: figure7_lineage_selection_submission) regenerated")
