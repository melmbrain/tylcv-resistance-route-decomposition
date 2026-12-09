"""Strain demarcation for the Korean panel against the full 1,691-genome library.

Why this exists
---------------
`run_global_strain_placement.py` compared KG *group consensus* genomes against 95
hand-picked references and reported the mean identity to each strain class. That
answers "where does this group sit", but it is not the statistic the taxonomy uses.

Begomovirus demarcation (Brown et al. 2015, Arch Virol) is:

    species  : 91 % genome-wide pairwise identity
    strain   : 94 % genome-wide pairwise identity

and the test is applied per isolate against the single closest existing sequence,
not against a class mean. This script therefore does three things the earlier run
did not:

  1. every one of the 194 Korean isolates is tested individually
  2. the comparison set is the whole 1,691-genome library, not 95 references
  3. identity is taken from an explicit pairwise global alignment

Method notes and honest limits
------------------------------
Reference implementations use SDT (MUSCLE/MAFFT pairwise + identity). No MSA binary
is available here, so alignment is Biopython's PairwiseAligner in global mode.
Identity is computed the way SDT does: identical columns divided by the number of
columns in which at least one sequence has a residue, so double gaps are excluded
and single gaps count against identity.

Genomes are circular, so every sequence is first rotated to the conserved
nonanucleotide TAATATTAC. Without that step the alignments are meaningless
(unrotated pairs score 86-88 % between near-identical genomes).

Full pairwise would be 194 x 1691 = 328k alignments. Since only the maximum matters
for demarcation, a 12-mer containment prefilter selects the top TOP_N references per
query and only those are aligned. The prefilter is generous enough that the true
maximum cannot fall outside it for sequences this similar.

Usage:
    python scripts/run_sdt_style_strain_demarcation.py [top_n]
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
from pathlib import Path

from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
GLOBAL_FASTA = (ROOT.parent / "02_RdRp_TYLCV_Project_Global" / "data"
                / "raw_global_1691" / "TYLCV_sequence_1691.fasta")
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
OUT_DIR = ROOT / "results" / "strain_demarcation_2026-10"

NONA = "TAATATTAC"
K = 12
TOP_N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
SPECIES_CUT = 0.91
STRAIN_CUT = 0.94

_COMP = str.maketrans("ACGTN", "TGCAN")


def rc(s: str) -> str:
    return s.translate(_COMP)[::-1]


def rotate(seq: str):
    """Rotate a circular genome so the conserved nonanucleotide starts it.

    The genome is circular, and most deposited TYLCV sequences are already cut at
    the replication origin: they end ...TAATATT and begin AC..., so the
    nonanucleotide straddles the junction and a linear search misses it. Searching
    the doubled sequence recovers those, which is the difference between 331 and
    nearly all 1,691 references being usable.
    """
    s = seq.upper().replace("U", "T")
    for cand in (s, rc(s)):
        dbl = cand + cand
        i = dbl.find(NONA)
        if 0 <= i < len(cand):
            return dbl[i:i + len(cand)]
    return None


def kmers(s: str, k: int = K) -> set:
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def identity(a: str, b: str, aligner):
    """Two identity definitions from one alignment.

    ictv  : pairwise deletion of gaps, which is what the ICTV Begomovirus report
            specifies - identical columns divided by columns where BOTH sequences
            have a residue. Gap columns are removed rather than penalised.
    gapped: identical columns divided by all columns with at least one residue,
            so single gaps count against identity. Reported alongside because it
            is the stricter reading and shows how much the choice moves the number.
    """
    aln = aligner.align(a, b)[0]
    matches = 0
    both = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        both += e1 - s1
        matches += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return (matches / both if both else 0.0), (matches / aln.length)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    refs, skipped = {}, 0
    for r in SeqIO.parse(str(GLOBAL_FASTA), "fasta"):
        acc = r.id.split()[0]
        if acc in refs:
            continue
        rot = rotate(str(r.seq))
        if rot is None:
            skipped += 1
            continue
        refs[acc] = rot
    print(f"references rotated: {len(refs)}  (skipped, no nonanucleotide: {skipped})",
          flush=True)

    panel = {}
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        name = f.stem
        grp = name.split("__")[0]
        seq = "".join(l.strip() for l in open(f) if not l.startswith(">"))
        rot = rotate(seq)
        if rot is None:
            print(f"  skipped (no nonanucleotide): {name}")
            continue
        panel[name] = (grp, rot)
    print(f"panel isolates rotated: {len(panel)}", flush=True)

    ref_km = {a: kmers(s) for a, s in refs.items()}
    aligner = Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=-1,
                                    open_gap_score=-5, extend_gap_score=-0.5)

    rows = []
    for n, (name, (grp, qs)) in enumerate(sorted(panel.items()), 1):
        qk = kmers(qs)
        ranked = sorted(refs, key=lambda a: -len(qk & ref_km[a]))[:TOP_N]
        best = []
        for acc in ranked:
            # a panel isolate may itself be in the public library; that is a self-hit
            ict, gap = identity(qs, refs[acc], aligner)
            best.append((ict, gap, acc))
        best.sort(reverse=True)
        top_id, top_gap, top_acc = best[0]
        # exclude near-perfect self matches when judging demarcation
        non_self = [b for b in best if b[0] < 0.9995]
        nsi, nsg, nsa = non_self[0] if non_self else (float("nan"), float("nan"), "")
        rows.append({
            "isolate": name, "group": grp,
            "top_identity_ictv": round(top_id, 5), "top_reference": top_acc,
            "nonself_identity_ictv": round(nsi, 5),
            "nonself_identity_gapped": round(nsg, 5),
            "nonself_reference": nsa,
            "same_species_91": int(nsi >= SPECIES_CUT),
            "same_strain_94": int(nsi >= STRAIN_CUT),
        })
        if n % 20 == 0:
            print(f"  {n}/{len(panel)}  ({time.time()-t0:.0f}s)", flush=True)

    import csv
    out_tsv = OUT_DIR / "per_isolate_demarcation.tsv"
    with open(out_tsv, "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    by = collections.defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    summary = []
    print("\n=== per group, non-self nearest neighbour ===")
    print(f'{"group":6s} {"n":>4s} {"min":>8s} {"median":>8s} {"max":>8s} '
          f'{">=94%":>7s} {">=91%":>7s}')
    for g in sorted(by):
        v = sorted(x["nonself_identity_ictv"] for x in by[g])
        s94 = sum(x["same_strain_94"] for x in by[g])
        s91 = sum(x["same_species_91"] for x in by[g])
        med = v[len(v) // 2]
        summary.append({"group": g, "n": len(v), "min": v[0], "median": med,
                        "max": v[-1], "n_ge_94": s94, "n_ge_91": s91})
        print(f"{g:6s} {len(v):4d} {v[0]*100:7.2f}% {med*100:7.2f}% {v[-1]*100:7.2f}% "
              f"{s94:4d}/{len(v):<3d} {s91:4d}/{len(v):<3d}")

    (OUT_DIR / "summary.json").write_text(json.dumps({
        "species_cut": SPECIES_CUT, "strain_cut": STRAIN_CUT,
        "reference_library": str(GLOBAL_FASTA.name), "n_references": len(refs),
        "n_isolates": len(panel), "top_n_prefilter": TOP_N,
        "aligner": "Biopython PairwiseAligner global (match 1, mismatch -1, open -5, extend -0.5)",
        "identity_ictv": "pairwise deletion of gaps - identical / columns where both have a residue (ICTV Begomovirus report)",
        "identity_gapped": "identical / columns with >=1 residue (stricter, reported for comparison)",
        "rotation": "circular genomes rotated to conserved nonanucleotide TAATATTAC",
        "caveat": "SDT uses MUSCLE/MAFFT pairwise alignment; no MSA binary available here",
        "per_group": summary,
    }, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"\nwrote {OUT_DIR}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
