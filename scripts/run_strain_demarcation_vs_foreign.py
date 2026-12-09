"""Strain demarcation against the non-Korean reference pool.

Why a second script
-------------------
`run_sdt_style_strain_demarcation.py` found every Korean isolate at >=98 % to its
nearest neighbour in the 1,691-genome library, which looked like a clean "no new
strain" answer. Inspecting the hits showed why: the nearest neighbours are the
project's own isolates deposited in GenBank. OR644904/905 are IPET38/IPET39,
PP179264 is clone TK26-3, and others are Haenam, Iksan and Hadong isolates. Those
comparisons are self-matches in all but name and say nothing about strain status.

Demarcation asks whether an isolate is >=94 % identical to a member of an already
named strain. So this script does two things the first one could not:

  1. flags every reference that is Korean-panel-derived and removes it, leaving
     the foreign reference pool
  2. scores each panel isolate against the five named strain classes
     (TYLCV-IL, -Mild, -Oman, -Iran, -KISR) separately

Korean-derived references are identified by k-mer containment against the panel
rather than by description text, because only 1 of the 1,691 descriptions
mentions Korea at all.

Usage:
    python scripts/run_strain_demarcation_vs_foreign.py [top_n]
"""
from __future__ import annotations

import csv
import collections
import json
import sys
import time
from pathlib import Path

from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
GLOBAL_FASTA = (ROOT.parent / "02_RdRp_TYLCV_Project_Global" / "data"
                / "raw_global_1691" / "TYLCV_sequence_1691.fasta")
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
PLACEMENT = ROOT / "results" / "global_strain_placement_2026-08" / "summary.json"
OUT_DIR = ROOT / "results" / "strain_demarcation_2026-10"

NONA = "TAATATTAC"
K = 12
TOP_N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SPECIES_CUT = 0.91
STRAIN_CUT = 0.94
KOREAN_KMER_CUT = 0.90   # containment above this means panel-derived

_COMP = str.maketrans("ACGTN", "TGCAN")


def rc(s: str) -> str:
    return s.translate(_COMP)[::-1]


def rotate(seq: str):
    s = seq.upper().replace("U", "T")
    for cand in (s, rc(s)):
        dbl = cand + cand
        i = dbl.find(NONA)
        if 0 <= i < len(cand):
            return dbl[i:i + len(cand)]
    return None


def kmers(s: str, k: int = K) -> set:
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def identity(a: str, b: str, aligner) -> float:
    """ICTV method: pairwise deletion of gaps."""
    aln = aligner.align(a, b)[0]
    matches = both = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        both += e1 - s1
        matches += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return matches / both if both else 0.0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    aligner = Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=-1,
                                    open_gap_score=-5, extend_gap_score=-0.5)

    refs, desc = {}, {}
    for r in SeqIO.parse(str(GLOBAL_FASTA), "fasta"):
        acc = r.id.split()[0]
        if acc in refs:
            continue
        rot = rotate(str(r.seq))
        if rot is not None:
            refs[acc] = rot
            desc[acc] = r.description
    print(f"references rotated: {len(refs)}", flush=True)

    panel = {}
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        seq = "".join(l.strip() for l in open(f) if not l.startswith(">"))
        rot = rotate(seq)
        if rot is not None:
            panel[f.stem] = (f.stem.split("__")[0], rot)
    print(f"panel isolates rotated: {len(panel)}", flush=True)

    named = {}
    if PLACEMENT.exists():
        rc_ = json.loads(PLACEMENT.read_text(encoding="utf8"))["reference_classes"]
        named = {k: [a for a in v if a in refs]
                 for k, v in rc_.items() if not k.startswith("geo:")}
        print("named strain classes:",
              {k: len(v) for k, v in named.items()}, flush=True)

    # ---- flag Korean-panel-derived references by k-mer containment ----
    panel_km = [kmers(s) for _, s in panel.values()]
    korean = set()
    for acc, s in refs.items():
        rk = kmers(s)
        if not rk:
            continue
        if max(len(rk & pk) / len(rk) for pk in panel_km) >= KOREAN_KMER_CUT:
            korean.add(acc)
    foreign = {a: s for a, s in refs.items() if a not in korean}
    print(f"Korean-panel-derived references removed: {len(korean)}", flush=True)
    print(f"foreign reference pool: {len(foreign)}", flush=True)
    (OUT_DIR / "korean_derived_references.txt").write_text(
        "\n".join("%s\t%s" % (a, desc[a]) for a in sorted(korean)), encoding="utf8")

    foreign_km = {a: kmers(s) for a, s in foreign.items()}

    rows = []
    for n, (name, (grp, qs)) in enumerate(sorted(panel.items()), 1):
        qk = kmers(qs)
        ranked = sorted(foreign, key=lambda a: -len(qk & foreign_km[a]))[:TOP_N]
        scored = sorted(((identity(qs, foreign[a], aligner), a) for a in ranked),
                        reverse=True)
        fi, fa = scored[0]
        row = {"isolate": name, "group": grp,
               "foreign_identity": round(fi, 5), "foreign_reference": fa,
               "foreign_desc": desc[fa][:70],
               "same_species_91": int(fi >= SPECIES_CUT),
               "same_strain_94": int(fi >= STRAIN_CUT)}
        for cls, accs in named.items():
            if not accs:
                continue
            best = max(identity(qs, refs[a], aligner) for a in accs)
            row["vs_" + cls] = round(best, 5)
        rows.append(row)
        if n % 20 == 0:
            print(f"  {n}/{len(panel)}  ({time.time()-t0:.0f}s)", flush=True)

    with open(OUT_DIR / "per_isolate_vs_foreign.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    by = collections.defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    print("\n=== nearest FOREIGN reference, per group ===")
    print(f'{"group":6s} {"n":>4s} {"min":>8s} {"median":>8s} {"max":>8s} '
          f'{">=94%":>8s} {">=91%":>8s}')
    summary = []
    for g in sorted(by):
        v = sorted(x["foreign_identity"] for x in by[g])
        s94 = sum(x["same_strain_94"] for x in by[g])
        s91 = sum(x["same_species_91"] for x in by[g])
        summary.append({"group": g, "n": len(v), "min": v[0],
                        "median": v[len(v) // 2], "max": v[-1],
                        "n_ge_94": s94, "n_ge_91": s91})
        print(f"{g:6s} {len(v):4d} {v[0]*100:7.2f}% {v[len(v)//2]*100:7.2f}% "
              f"{v[-1]*100:7.2f}% {s94:4d}/{len(v):<3d} {s91:4d}/{len(v):<3d}")

    cls_cols = [c for c in rows[0] if c.startswith("vs_")]
    if cls_cols:
        print("\n=== max identity to each NAMED strain class, per group ===")
        print(f'{"group":6s} ' + " ".join(f"{c[3:]:>12s}" for c in cls_cols))
        for g in sorted(by):
            vals = [max(x[c] for x in by[g]) for c in cls_cols]
            print(f"{g:6s} " + " ".join(f"{v*100:11.2f}%" for v in vals))

    (OUT_DIR / "summary_vs_foreign.json").write_text(json.dumps({
        "species_cut": SPECIES_CUT, "strain_cut": STRAIN_CUT,
        "n_references_rotated": len(refs),
        "n_korean_derived_removed": len(korean),
        "n_foreign_pool": len(foreign),
        "korean_flag_rule": f"12-mer containment vs any panel isolate >= {KOREAN_KMER_CUT}",
        "identity": "ICTV pairwise deletion of gaps",
        "aligner": "Biopython PairwiseAligner global (1/-1/-5/-0.5); SDT uses MUSCLE/MAFFT",
        "per_group": summary,
    }, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"\nwrote {OUT_DIR}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
