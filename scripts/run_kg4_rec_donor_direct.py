"""Did KG4 and REC draw their region from the same donor sequence?

The earlier re-score answered this through 94 % strain groups, which are
defined on WHOLE-GENOME identity.  KG4 tied across two groups there, and the
thesis concluded that the donor could not be used to argue separate
acquisitions.

But the strain groups are the wrong ruler for this question.  What was
transferred is the exchanged core, so the comparison that settles it is
core against core: KG4's core, REC's core, and the cores of the candidate
genomes, all against each other.

Usage:
    python run_kg4_rec_donor_direct.py
"""
from __future__ import annotations

import json
from pathlib import Path

from Bio import Align

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DELIM = ROOT / "results" / "hyvv_tblcv_delimitation_2026-10"

from run_donor_search_begomovirus import (  # noqa: E402
    MERGE, PANEL_DIR, REGION, consensus, rotate,
)

CAND = {
    "AB178945.1": "AB178945  KG4 tie A",
    "HM164541.1": "HM164541  KG4 tie B",
    "NC_029994.1": "NC_029994  REC donor (KH6)",
}


def identity(a, b, aligner):
    aln = aligner.align(a, b)[0]
    m = n = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        n += e1 - s1
        m += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return 100.0 * m / n if n else 0.0


def panel_consensus(group):
    """Consensus of the panel isolates of one KG group, rotated."""
    seqs = []
    for fa in sorted(PANEL_DIR.glob("*.fasta")):
        name = fa.stem
        g = name.split("_")[0]
        g = MERGE.get(g, g)
        if g != group:
            continue
        body = "".join(l.strip() for l in fa.read_text().splitlines()
                       if not l.startswith(">"))
        seqs.append(rotate(body.upper()))
    if not seqs:
        raise SystemExit(f"no panel genomes for {group}")
    return consensus(seqs), len(seqs)


def main():
    lo, hi = REGION
    aligner = Align.PairwiseAligner(
        mode="global", match_score=1, mismatch_score=-1,
        open_gap_score=-5, extend_gap_score=-0.5,
        target_end_gap_score=0.0, query_end_gap_score=0.0)

    genomes = json.loads((DELIM / "genomes.json").read_text(encoding="utf8"))
    core = {}
    for acc in CAND:
        core[acc] = rotate(genomes[acc]["seq"])[lo:hi]

    for g in ("KG4", "REC"):
        cons, n = panel_consensus(g)
        core[g] = cons[lo:hi]
        print(f"{g} consensus from {n} panel genomes")
    print(f"\nexchanged core, rotated {lo}-{hi} ({hi - lo} nt), "
          f"identity in %\n")

    keys = ["KG4", "REC"] + list(CAND)
    head = "".join(f"{k.split()[0][:11]:>13s}" for k in keys)
    print(f"{'':28s}{head}")
    for a in keys:
        label = CAND.get(a, a + " consensus")
        row = "".join(f"{identity(core[a], core[b], aligner):13.2f}"
                      if a != b else f"{'-':>13s}" for b in keys)
        print(f"{label:28s}{row}")

    print("\nthe question, stated directly")
    kr = identity(core["KG4"], core["REC"], aligner)
    print(f"  KG4 core x REC core                    {kr:6.2f} %")
    for acc in CAND:
        print(f"  KG4 x {CAND[acc]:26s} "
              f"{identity(core['KG4'], core[acc], aligner):6.2f} %")
    for acc in CAND:
        print(f"  REC x {CAND[acc]:26s} "
              f"{identity(core['REC'], core[acc], aligner):6.2f} %")


if __name__ == "__main__":
    main()
