"""Does any TYLCV genome in the world share the KG4/REC replication module?

The isolate-level clustering used 194 panel genomes plus 95 hand-picked
references, and found that the KG4 + REC replication module (C1/REP - C4 - IR)
formed a cluster with no reference member. That only rules out those 95.

This script asks the same question against the whole 1,648-genome library. It
compares the module region alone, so that a genome which carries the same module
on a different backbone - the exact situation a recombinant produces - is still
found. A whole-genome prefilter would miss those, so none is used: every
reference is aligned over the block.

The block is taken by coordinate from the origin-rotated genome, which assumes no
large indel shifts the region. Panel and reference lengths run 2639-2798 nt, so
small shifts are possible; this is a screen, and any hit is re-checked on the
whole genome.

Usage:
    python scripts/run_block_search_all_references.py
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import statistics
from pathlib import Path

from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
GLOBAL_FASTA = (ROOT.parent / "02_RdRp_TYLCV_Project_Global" / "data"
                / "raw_global_1691" / "TYLCV_sequence_1691.fasta")
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
OUT_DIR = ROOT / "results" / "isolate_clustering_2026-10"

NONA = "TAATATTAC"
BLOCK = (1950, 2650)
CUT = 0.94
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


def ident(a, b, aligner):
    aln = aligner.align(a, b)[0]
    m = n = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        n += e1 - s1
        m += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return m / n if n else 0.0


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
        if rot and len(rot) > BLOCK[1]:
            refs[a] = rot[BLOCK[0]:BLOCK[1]]
            desc[a] = r.description
    print(f"reference blocks: {len(refs)}", flush=True)

    panel = collections.defaultdict(list)
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if rot and len(rot) > BLOCK[1]:
            panel[f.stem.split("__")[0]].append((f.stem, rot[BLOCK[0]:BLOCK[1]]))
    print("panel blocks:", {g: len(v) for g, v in panel.items()}, flush=True)

    # queries: the module types we want to place
    QUERIES = {
        "KG4+REC": panel["KG4"][:3] + panel["REC"][:2],
        "KG1-3 (IL-type)": panel["KG1"][:2] + panel["KG3"][:1],
        "KG5-6 (Mild-type)": panel["KG5"][:2] + panel["KG6"][:1],
    }

    rows = []
    for qname, qs in QUERIES.items():
        best = collections.defaultdict(list)
        for acc, rb in refs.items():
            vals = [ident(q, rb, aligner) for _, q in qs]
            best[acc] = statistics.median(vals)
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        n94 = sum(1 for _, v in ranked if v >= CUT)
        print(f"\n=== {qname} module vs all {len(refs)} references ===")
        print(f"  references at >= {CUT:.0%}: {n94}")
        for acc, v in ranked[:8]:
            mark = "  <-- same module" if v >= CUT else ""
            print(f"    {v*100:6.2f}%  {acc:13s} {desc[acc][:62]}{mark}")
        for acc, v in ranked:
            rows.append({"query_module": qname, "reference": acc,
                         "block_identity": round(v, 5),
                         "same_module_94": int(v >= CUT),
                         "desc": desc[acc][:80]})

    with open(OUT_DIR / "block_vs_all_references.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows([r for r in rows if r["block_identity"] >= 0.80])

    summary = {}
    for qname in QUERIES:
        sel = [r for r in rows if r["query_module"] == qname]
        summary[qname] = {
            "n_refs_ge_94": sum(r["same_module_94"] for r in sel),
            "max_identity": max(r["block_identity"] for r in sel),
            "top_reference": max(sel, key=lambda r: r["block_identity"])["reference"],
        }
    (OUT_DIR / "block_vs_all_summary.json").write_text(
        json.dumps({"block": BLOCK, "cut": CUT, "n_references": len(refs),
                    "summary": summary}, indent=2, ensure_ascii=False),
        encoding="utf8")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
