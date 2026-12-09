"""How far apart are KG4's two tied donor candidates, and where?

KG4's exchanged core is 96.61 % identical to two genomes at once,
AB178945.1 and HM164541.1.  Those two are only 89.69 % identical over the
whole genome, which is below the 91 % species line, and one of them sits at
94.75 % to the REC donor while the other sits at 87.76 %.

That raises the question this script answers: are the two candidates also
far apart INSIDE the exchanged core, or do they diverge only outside it?
The answer decides what KG4's tie actually leaves unresolved.

Usage:
    python run_kg4_tie_resolution.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from Bio import Align

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DELIM = ROOT / "results" / "hyvv_tblcv_delimitation_2026-10"

from run_donor_search_begomovirus import REGION, rotate  # noqa: E402

KG4_A, KG4_B, REC_D = "AB178945.1", "HM164541.1", "NC_029994.1"
LABEL = {KG4_A: "AB178945 (HYVV 표기)",
         KG4_B: "HM164541 (TbLCV-Korea-IS4)",
         REC_D: "NC_029994 (TbLCV KH6, REC 공여체)"}


def identity(a, b, aligner):
    aln = aligner.align(a, b)[0]
    m = n = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        n += e1 - s1
        m += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return 100.0 * m / n if n else 0.0


def main():
    genomes = json.loads((DELIM / "genomes.json").read_text(encoding="utf8"))
    seqs = {acc: g["seq"] for acc, g in genomes.items()}
    for a in (KG4_A, KG4_B, REC_D):
        if a not in seqs:
            raise SystemExit(f"{a} not in the clade set")

    aligner = Align.PairwiseAligner(
        mode="global", match_score=1, mismatch_score=-1,
        open_gap_score=-5, extend_gap_score=-0.5,
        target_end_gap_score=0.0, query_end_gap_score=0.0)

    rot = {a: rotate(seqs[a]) for a in (KG4_A, KG4_B, REC_D)}
    lo, hi = REGION
    core = {a: s[lo:hi] for a, s in rot.items()}
    outside = {a: s[:lo] + s[hi:] for a, s in rot.items()}

    print(f"exchanged core = rotated {lo}-{hi} "
          f"({hi - lo} nt); outside = the rest\n")
    pairs = [(KG4_A, KG4_B, "KG4의 공동 1위끼리"),
             (KG4_B, REC_D, "HM164541 x REC 공여체"),
             (KG4_A, REC_D, "AB178945 x REC 공여체")]
    print(f"{'pair':34s}{'whole':>9s}{'core':>9s}{'outside':>9s}")
    for x, y, what in pairs:
        w = identity(rot[x], rot[y], aligner)
        c = identity(core[x], core[y], aligner)
        o = identity(outside[x], outside[y], aligner)
        print(f"{what:34s}{w:8.2f} {c:8.2f} {o:8.2f}")

    print("\nlabels")
    for a in (KG4_A, KG4_B, REC_D):
        print(f"  {a:14s} {LABEL[a]}  len {len(seqs[a])}")


if __name__ == "__main__":
    main()
