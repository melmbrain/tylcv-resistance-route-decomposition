"""Do strain-level groups form without using the KG labels at all?

Everything so far has asked "where does group X sit", which presupposes the
groups. This asks the opposite: pool the Korean isolates with the labelled
reference genomes, cluster on sequence alone, and only afterwards look at what
each cluster turned out to contain.

Two linkages are reported because they answer different questions:

    complete   every pair inside a cluster is >= 94 % identical.
               This is the strict reading of a strain as a closed set, and it
               is the one the demarcation rule actually states.
    single     one link above threshold is enough to merge.
               Maximally permissive, and the reason earlier runs collapsed the
               whole panel into one cluster.

Input set: the 211-isolate Korean panel (KG6 merged into KG5), every library
genome carrying an IL or Mild strain label, and the two Japanese TYLCV-Mld by
HYVV recombinants, which postdate the library snapshot.

Labels are attached to the output only, never used to form the clusters.

Usage:
    python scripts/run_unsupervised_strain_clustering.py
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
from Bio import Align, SeqIO
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parent.parent
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
GLOBAL_FASTA = (ROOT.parent / "02_RdRp_TYLCV_Project_Global" / "data"
                / "raw_global_1691" / "TYLCV_sequence_1691.fasta")
EXTRA = ROOT / "results" / "strain_demarcation_2026-10" / "external_refs.fasta"
OUT_DIR = ROOT / "results" / "unsupervised_strain_clusters_2026-10"

NONA = "TAATATTAC"
CUT = 0.94
MERGE = {"KG6": "KG5"}
JP_REC = {"LC917502.1": "Rec71", "LC917503.1": "Rec103"}

RE_IL = re.compile(r"(Israel|-\s*IL\b|\bIL\[)", re.I)
RE_MD = re.compile(r"(Mild|Mld)", re.I)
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


def identity(a, b, aligner):
    aln = aligner.align(a, b)[0]
    m = n = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        n += e1 - s1
        m += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return m / n if n else 0.0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aligner = Align.PairwiseAligner(mode="global", match_score=1,
                                    mismatch_score=-1, open_gap_score=-5,
                                    extend_gap_score=-0.5)

    seqs, tag = {}, {}

    for f in sorted(PANEL_DIR.glob("*.fasta")):
        g = f.stem.split("__")[0]
        g = MERGE.get(g, g)
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if rot:
            seqs[f.stem] = rot
            tag[f.stem] = f"KR:{g}"

    for r in SeqIO.parse(str(GLOBAL_FASTA), "fasta"):
        acc = r.id.split()[0]
        d = r.description
        is_il, is_md = bool(RE_IL.search(d)), bool(RE_MD.search(d))
        if is_il == is_md:
            continue
        rot = rotate(str(r.seq))
        if rot:
            seqs[acc] = rot
            tag[acc] = "ref:IL" if is_il else "ref:Mild"

    for r in SeqIO.parse(str(EXTRA), "fasta"):
        acc = r.id.split()[0]
        if acc in JP_REC and acc not in seqs:
            rot = rotate(str(r.seq))
            if rot:
                seqs[acc] = rot
                tag[acc] = f"JP:{JP_REC[acc]}"

    names = sorted(seqs)
    N = len(names)
    print(f"sequences: {N}  "
          f"({sum(1 for n in names if tag[n].startswith('KR'))} Korean, "
          f"{sum(1 for n in names if tag[n].startswith('ref'))} labelled refs, "
          f"{sum(1 for n in names if tag[n].startswith('JP'))} Japanese "
          f"recombinants)", flush=True)
    print(f"pairs to align: {N * (N - 1) // 2}", flush=True)

    D = np.zeros((N, N))
    done, total = 0, N * (N - 1) // 2
    for i in range(N):
        for j in range(i + 1, N):
            v = identity(seqs[names[i]], seqs[names[j]], aligner)
            D[i, j] = D[j, i] = 1.0 - v
            done += 1
            if done % 2000 == 0:
                print(f"  {done}/{total}", flush=True)

    np.save(OUT_DIR / "distance_matrix.npy", D)
    (OUT_DIR / "names.json").write_text(
        json.dumps({"names": names, "tag": tag}, indent=2, ensure_ascii=False),
        encoding="utf8")

    cond = squareform(D, checks=False)
    report = {}
    for method in ("complete", "single", "average"):
        Z = linkage(cond, method=method)
        lab = fcluster(Z, t=1.0 - CUT, criterion="distance")
        groups = collections.defaultdict(list)
        for n, c in zip(names, lab):
            groups[c].append(n)
        ordered = sorted(groups.values(), key=len, reverse=True)
        print(f"\n=== {method} linkage at {CUT:.0%} -> {len(ordered)} clusters ===")
        rows = []
        for k, members in enumerate(ordered, 1):
            comp = collections.Counter(tag[m] for m in members)
            head = ", ".join(f"{a}:{b}" for a, b in comp.most_common())
            if len(members) >= 2 or k <= 25:
                print(f"  C{k:<3d} n={len(members):4d}  {head[:112]}")
            rows.append({"cluster": k, "n": len(members),
                         "composition": dict(comp), "members": members})
        report[method] = {"n_clusters": len(ordered), "clusters": rows}

    (OUT_DIR / "clusters.json").write_text(
        json.dumps({"cut": CUT, "n_sequences": N, "methods": report},
                   indent=2, ensure_ascii=False), encoding="utf8")

    with open(OUT_DIR / "membership.tsv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["name", "tag"] + [f"cluster_{m}" for m in report])
        assign = {}
        for m in report:
            for c in report[m]["clusters"]:
                for mem in c["members"]:
                    if mem != "...":
                        assign.setdefault(mem, {})[m] = c["cluster"]
        for n in names:
            w.writerow([n, tag[n]] + [assign.get(n, {}).get(m, "") for m in report])

    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
