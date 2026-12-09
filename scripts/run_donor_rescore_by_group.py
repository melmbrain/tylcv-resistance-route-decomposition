"""Re-score the KG4 and REC donors against strain groups, not species names.

run_hyvv_tblcv_delimitation.py showed that the five names used in this clade
cut across its sequence groups arbitrarily, so the thesis sentence "KG4's
donor is HYVV and REC's is TbLCV" says nothing.

NOTE 2026-10-28: an earlier version of this docstring also called the clade
a single species under the 91 % rule.  That was wrong - it came from single
linkage, which chains - and the claim has been withdrawn here and in the
thesis.  The 94 % strain grouping this script uses is unaffected: single and
complete linkage give 14 and 15 groups.

NOTE 2026-10-28: grouping by whole-genome identity is also the wrong ruler
for asking which donor sequence was acquired; see run_kg4_rec_donor_direct.py,
which compares the exchanged cores directly.

This re-runs the donor assignment over the exchanged core against every
genome in that clade, and reports the answer by 94 % strain group instead.

Usage:
    python run_donor_rescore_by_group.py
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
from Bio import Align

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DELIM = ROOT / "results" / "hyvv_tblcv_delimitation_2026-10"
OUT = ROOT / "results" / "donor_rescore_2026-10"
OUT.mkdir(parents=True, exist_ok=True)

from run_donor_search_begomovirus import (  # noqa: E402
    MERGE, PANEL_DIR, REGION, consensus, rotate,
)


def identity(a, b, aligner):
    aln = aligner.align(a, b)[0]
    m = n = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        n += e1 - s1
        m += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return 100.0 * m / n if n else 0.0


def strain_groups(D, names, cut=94.0):
    p = {n: n for n in names}

    def f(x):
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if D[i, j] >= cut:
                a, b = f(names[i]), f(names[j])
                if a != b:
                    p[a] = b
    g = {}
    for n in names:
        g.setdefault(f(n), []).append(n)
    ordered = sorted(g.values(), key=len, reverse=True)
    return {a: f"G{i}" for i, grp in enumerate(ordered, 1) for a in grp}


def main():
    meta = json.loads((DELIM / "names.json").read_text(encoding="utf8"))
    D = np.load(DELIM / "identity_matrix.npy")
    names = [m["acc"] for m in meta]
    tag = {m["acc"]: m["tag"] for m in meta}
    seqs = json.loads((DELIM / "genomes.json").read_text(encoding="utf8"))
    gid = strain_groups(D, names)

    aligner = Align.PairwiseAligner(mode="global", match_score=1,
                                    mismatch_score=-1, open_gap_score=-5,
                                    extend_gap_score=-0.5)

    panel = collections.defaultdict(list)
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        g = MERGE.get(f.stem.split("__")[0], f.stem.split("__")[0])
        rot = rotate("".join(l.strip() for l in open(f)
                             if not l.startswith(">")))
        if rot and len(rot) > REGION[1]:
            panel[g].append(rot)
    q = {g: consensus(v)[REGION[0]:REGION[1]] for g, v in panel.items()}
    print(f"queries {sorted(q)}, region {REGION[0]}-{REGION[1]}")

    rows = []
    for g in ("KG1", "KG4", "KG5", "REC"):
        if g not in q:
            continue
        for acc in names:
            rot = rotate(seqs[acc]["seq"])
            if rot is None or len(rot) <= REGION[1]:
                continue
            v = identity(q[g], rot[REGION[0]:REGION[1]], aligner)
            rows.append((g, acc, tag[acc], gid[acc], v))

    with open(OUT / "donor_rescore.tsv", "w", encoding="utf8") as fh:
        fh.write("query\taccession\tname_tag\tstrain_group\tidentity\n")
        for r in rows:
            fh.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]:.3f}\n")

    for g in ("KG4", "REC", "KG1", "KG5"):
        sub = sorted([r for r in rows if r[0] == g], key=lambda r: -r[4])
        if not sub:
            continue
        print(f"\n=== {g}  exchanged core {REGION[0]}-{REGION[1]}")
        print("  top 6 genomes")
        for r in sub[:6]:
            print(f"    {r[4]:6.2f}  {r[1]:14s} name={r[2]:8s} {r[3]}")
        best = collections.defaultdict(float)
        for r in sub:
            best[r[3]] = max(best[r[3]], r[4])
        print("  best per strain group")
        for grp, v in sorted(best.items(), key=lambda x: -x[1])[:5]:
            print(f"    {v:6.2f}  {grp}")

    print(f"\nwrote {OUT / 'donor_rescore.tsv'}")


if __name__ == "__main__":
    main()
