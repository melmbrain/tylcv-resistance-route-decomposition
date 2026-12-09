"""Isolate-level clustering at the 94 % strain threshold, with and without the
recombinant replication module.

Background
----------
Group-level analysis split the Korean panel into {KG1,KG2,KG3} / {KG5,KG6} /
{KG4,REC} at the 94 % begomovirus strain threshold. Removing the C1/REP - C4 - IR
block (alignment columns ~1950-2650) collapsed all of that: every sub-94 % pair
rose above the threshold and the whole panel became one cluster.

That was computed on group consensus sequences, which hides within-group
structure. This script repeats it per isolate and adds the reference set, so the
question becomes: once the recombinant module is removed, do any clusters survive
that are not TYLCV-IL and not TYLCV-Mild?

Three identities are taken from each pairwise alignment:

    full      whole genome
    backbone  alignment columns outside the block  (recombination-reduced)
    block     the block only                       (the module itself)

Clusters are single-linkage at 94 %, which is the transitive reading of the
demarcation rule. Single linkage is deliberately permissive: it merges on any one
link above threshold, so clusters that stay separate under it are separated
robustly.

Usage:
    python scripts/run_isolate_level_clustering.py [max_refs]
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import sys
from pathlib import Path

from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
GLOBAL_FASTA = (ROOT.parent / "02_RdRp_TYLCV_Project_Global" / "data"
                / "raw_global_1691" / "TYLCV_sequence_1691.fasta")
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
PLACEMENT = ROOT / "results" / "global_strain_placement_2026-08" / "summary.json"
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


def three_identities(a, b, aligner):
    aln = aligner.align(a, b)[0]
    ga, gb = str(aln[0]), str(aln[1])
    fm = fb = om = ob = bm = bb = 0
    for i, (p, q) in enumerate(zip(ga, gb)):
        if p == "-" or q == "-":
            continue
        eq = p == q
        fb += 1
        fm += eq
        if BLOCK[0] <= i < BLOCK[1]:
            bb += 1
            bm += eq
        else:
            ob += 1
            om += eq
    return (fm / fb if fb else 0,
            om / ob if ob else 0,
            bm / bb if bb else 0)


def single_linkage(names, pairs, cut):
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (i, j), v in pairs.items():
        if v >= cut:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    out = collections.defaultdict(list)
    for n in names:
        out[find(n)].append(n)
    return sorted(out.values(), key=len, reverse=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    max_refs = int(sys.argv[1]) if len(sys.argv) > 1 else 95
    aligner = Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=-1,
                                    open_gap_score=-5, extend_gap_score=-0.5)

    seqs, label = {}, {}
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if rot:
            seqs[f.stem] = rot
            label[f.stem] = f.stem.split("__")[0]

    classes = {}
    if PLACEMENT.exists():
        classes = json.loads(PLACEMENT.read_text(encoding="utf8"))["reference_classes"]
    wanted, cls_of = [], {}
    for cls, accs in classes.items():
        for a in accs:
            if a not in cls_of:
                cls_of[a] = cls
                wanted.append(a)
    wanted.append("LC202091.1")
    cls_of.setdefault("LC202091.1", "ref:LC202091-Mld")
    wanted = wanted[:max_refs]

    for r in SeqIO.parse(str(GLOBAL_FASTA), "fasta"):
        a = r.id.split()[0]
        if a in wanted and a not in seqs:
            rot = rotate(str(r.seq))
            if rot:
                seqs[a] = rot
                label[a] = cls_of.get(a, "ref")
    names = sorted(seqs)
    print(f"sequences: {len(names)} "
          f"(panel {sum(1 for n in names if '__' in n)}, "
          f"refs {sum(1 for n in names if '__' not in n)})", flush=True)

    full, back, blk = {}, {}, {}
    tot = len(names) * (len(names) - 1) // 2
    done = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            f, o, k = three_identities(seqs[a], seqs[b], aligner)
            full[(a, b)] = f
            back[(a, b)] = o
            blk[(a, b)] = k
            done += 1
            if done % 2000 == 0:
                print(f"  {done}/{tot}", flush=True)

    with open(OUT_DIR / "pairwise_identities.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["a", "b", "group_a", "group_b", "full", "backbone", "block"])
        for (a, b) in full:
            w.writerow([a, b, label[a], label[b],
                        round(full[(a, b)], 5), round(back[(a, b)], 5),
                        round(blk[(a, b)], 5)])

    report = []
    for tag, pairs in [("full", full), ("backbone", back), ("block", blk)]:
        cl = single_linkage(names, pairs, CUT)
        print(f"\n=== {tag}: single-linkage clusters at {CUT:.0%} -> {len(cl)} ===")
        for c in cl:
            comp = collections.Counter(label[n] for n in c)
            head = ", ".join(f"{k}:{v}" for k, v in comp.most_common())
            print(f"  n={len(c):3d}  {head[:110]}")
            report.append({"view": tag, "size": len(c), "composition": dict(comp)})
    (OUT_DIR / "clusters.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
