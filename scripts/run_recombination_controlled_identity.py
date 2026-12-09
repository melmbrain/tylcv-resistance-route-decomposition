"""Is the sub-94% identity of KG4/REC caused by recombination, or by divergence?

The question
------------
KG4 and REC fall below the 94 % begomovirus strain threshold against every named
strain. That would make them a new strain - unless the shortfall is produced by a
few recombinant blocks rather than by genome-wide divergence. Recombination is the
main route by which begomoviruses accumulate enough change to cross demarcation
thresholds (cassava mosaic macroevolution, J Virol 2021), and Korean TYLCV is
already reported as an interspecies recombinant, so this has to be tested before
any taxonomic claim.

The test
--------
For a query/reference pair, take one global alignment and walk it in windows.

  recombination  -> identity is high over most of the genome and collapses in a
                    small number of contiguous blocks
  divergence     -> identity sits near the genome-wide mean everywhere

Then recompute whole-genome identity with the low-outlier windows removed. If
removing them lifts the pair above 94 %, the sub-threshold value was driven by
those blocks and the strain claim is not safe. If identity stays below 94 %, the
shortfall is distributed and the claim survives.

Outlier windows are those more than OUTLIER_SD standard deviations below the
window mean, which is deliberately crude: the point is a sensitivity bound, not a
breakpoint reconstruction. GARD would be the proper tool and is not available here.

Usage:
    python scripts/run_recombination_controlled_identity.py
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import statistics
from pathlib import Path

from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
GLOBAL_FASTA = (ROOT.parent / "02_RdRp_TYLCV_Project_Global" / "data"
                / "raw_global_1691" / "TYLCV_sequence_1691.fasta")
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
OUT_DIR = ROOT / "results" / "strain_demarcation_2026-10"

NONA = "TAATATTAC"
WIN = 200
STEP = 50
OUTLIER_SD = 1.5
STRAIN_CUT = 0.94

_COMP = str.maketrans("ACGTN", "TGCAN")


def rc(s):
    return s.translate(_COMP)[::-1]


def rotate(seq):
    s = seq.upper().replace("U", "T")
    for cand in (s, rc(s)):
        dbl = cand + cand
        i = dbl.find(NONA)
        if 0 <= i < len(cand):
            return dbl[i:i + len(cand)]
    return None


def aligned_columns(a, b, aligner):
    """Return the two gapped strings of the best global alignment."""
    aln = aligner.align(a, b)[0]
    return str(aln[0]), str(aln[1])


def window_profile(ga, gb, win=WIN, step=STEP):
    """Identity per window over alignment columns, ignoring double-gap columns."""
    out = []
    for s in range(0, len(ga) - win + 1, step):
        x, y = ga[s:s + win], gb[s:s + win]
        both = match = 0
        for p, q in zip(x, y):
            if p == "-" and q == "-":
                continue
            if p != "-" and q != "-":
                both += 1
                if p == q:
                    match += 1
        if both >= win * 0.5:
            out.append((s, match / both))
    return out


def overall(ga, gb, skip=()):
    """ICTV identity (pairwise gap deletion), optionally skipping column ranges."""
    bad = set()
    for s, e in skip:
        bad.update(range(s, e))
    both = match = 0
    for i, (p, q) in enumerate(zip(ga, gb)):
        if i in bad or p == "-" or q == "-":
            continue
        both += 1
        if p == q:
            match += 1
    return match / both if both else 0.0


def consensus(seqs):
    L = collections.Counter(len(s) for s in seqs).most_common(1)[0][0]
    seqs = [s for s in seqs if len(s) == L]
    return "".join(collections.Counter(s[i] for s in seqs).most_common(1)[0][0]
                   for i in range(L))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aligner = Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=-1,
                                    open_gap_score=-5, extend_gap_score=-0.5)

    refs, desc = {}, {}
    for r in SeqIO.parse(str(GLOBAL_FASTA), "fasta"):
        a = r.id.split()[0]
        if a in refs:
            continue
        rot = rotate(str(r.seq))
        if rot and len(rot) > 2600:
            refs[a] = rot
            desc[a] = r.description
    print(f"references: {len(refs)}", flush=True)

    groups = collections.defaultdict(list)
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        g = f.stem.split("__")[0]
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if rot:
            groups[g].append(rot)
    cons = {g: consensus(v) for g, v in groups.items()}
    print("group consensus built:", {g: len(v) for g, v in groups.items()}, flush=True)

    # query x reference pairs that decide the strain question
    PAIRS = [
        ("KG4", "LC202091.1", "closest neighbour, Mld-labelled, Japan"),
        ("KG4", "AF105975.1", "classical TYLCV-Mild"),
        ("KG4", "MH680950.1", "classical TYLCV-IL"),
        ("REC", "LC202091.1", "closest neighbour, Mld-labelled, Japan"),
        ("REC", "AF105975.1", "classical TYLCV-Mild"),
        ("REC", "MH680950.1", "classical TYLCV-IL"),
        ("KG5", "AF105975.1", "control - known Mild member"),
        ("KG1", "MH680950.1", "control - known IL member"),
    ]

    rows, prof_rows = [], []
    for g, acc, note in PAIRS:
        if g not in cons or acc not in refs:
            print(f"  skip {g} vs {acc}")
            continue
        ga, gb = aligned_columns(cons[g], refs[acc], aligner)
        prof = window_profile(ga, gb)
        vals = [v for _, v in prof]
        mu, sd = statistics.mean(vals), (statistics.pstdev(vals) or 1e-9)
        cut = mu - OUTLIER_SD * sd
        low = [(s, s + WIN) for s, v in prof if v < cut]
        # merge overlapping outlier windows
        merged = []
        for s, e in sorted(low):
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        full = overall(ga, gb)
        trimmed = overall(ga, gb, skip=merged)
        removed = sum(e - s for s, e in merged)
        rows.append({
            "group": g, "reference": acc, "note": note,
            "identity_full": round(full, 5),
            "identity_outliers_removed": round(trimmed, 5),
            "window_mean": round(mu, 5), "window_sd": round(sd, 5),
            "window_min": round(min(vals), 5), "window_max": round(max(vals), 5),
            "n_outlier_blocks": len(merged),
            "columns_removed": removed,
            "pct_removed": round(100 * removed / len(ga), 2),
            "crosses_94_after_trim": int(full < STRAIN_CUT <= trimmed),
        })
        for s, v in prof:
            prof_rows.append({"group": g, "reference": acc,
                              "aln_start": s, "identity": round(v, 5)})
        print(f"  {g:4s} vs {acc:12s} full {full*100:6.2f}%  "
              f"trimmed {trimmed*100:6.2f}%  "
              f"windows {min(vals)*100:.1f}-{max(vals)*100:.1f}%  "
              f"outlier blocks {len(merged)} ({removed} cols)", flush=True)

    with open(OUT_DIR / "recombination_controlled_identity.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    with open(OUT_DIR / "window_identity_profiles.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prof_rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(prof_rows)

    (OUT_DIR / "recombination_control_summary.json").write_text(json.dumps({
        "window": WIN, "step": STEP, "outlier_rule": f"mean - {OUTLIER_SD} SD",
        "strain_cut": STRAIN_CUT,
        "caveat": "crude outlier trimming, not a breakpoint reconstruction; GARD unavailable",
        "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
