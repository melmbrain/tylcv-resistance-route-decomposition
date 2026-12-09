"""Does the three-group structure hold on the whole public library?

run_unsupervised_strain_clustering.py answered the clustering question on 330
genomes, which is all that exact all-against-all pairwise alignment allows:
the full library needs 1.7 million alignments, about 33 hours.

This scales it by changing how the identities are obtained, not what they mean.
Every genome is aligned once to a single reference and projected onto reference
coordinates, giving a reference-anchored alignment matrix. Pairwise identity
with gap deletion is then a vectorised comparison of two rows, microseconds
instead of 70 milliseconds.

The approximation drops insertions that are absent from the reference, so it is
validated first against the exact 330 x 330 matrix already computed. The script
refuses to continue if the agreement is not tight.

Usage:
    python scripts/run_global_strain_clustering.py
"""
from __future__ import annotations

import collections
import csv
import json
import re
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
EXACT = ROOT / "results" / "unsupervised_strain_clusters_2026-10"
OUT_DIR = ROOT / "results" / "global_strain_clusters_2026-10"

NONA = "TAATATTAC"
CUT = 0.94
REF_ACC = "MH680950.1"
MERGE = {"KG6": "KG5"}
JP_REC = {"LC917502.1": "Rec71", "LC917503.1": "Rec103"}
MAX_MAE = 0.004          # mean absolute error allowed against the exact matrix
MIN_CALL_AGREE = 0.99    # agreement on the >= 94 % call

RE_IL = re.compile(r"(Israel|-\s*IL\b|\bIL\[)", re.I)
RE_MD = re.compile(r"(Mild|Mld)", re.I)
_COMP = str.maketrans("ACGTN", "TGCAN")

GAP, AMB = 0, 1          # codes in the projection matrix
CODE = {"A": 2, "C": 3, "G": 4, "T": 5}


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


def geo(desc):
    m = re.search(r"\[([A-Za-z ]+?)[:\]]", desc)
    if m:
        return m.group(1).strip()
    m = re.search(r"isolate[: ]+([A-Za-z ]+?)[:\d]", desc)
    return m.group(1).strip() if m else "?"


def project(ref, seq, aligner):
    """Row of reference length: the base of seq aligned to each ref position."""
    row = np.zeros(len(ref), dtype=np.uint8)
    aln = aligner.align(ref, seq)[0]
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        row[s1:e1] = [CODE.get(c, AMB) for c in seq[s2:e2]]
    return row


def identity_rows(M, i, js):
    """Pairwise-gap-deleted identity of row i against rows js, vectorised."""
    a = M[i]
    b = M[js]
    both = (a >= 2) & (b >= 2)
    n = both.sum(axis=1)
    m = ((a == b) & both).sum(axis=1)
    return np.where(n > 0, m / np.maximum(n, 1), 0.0)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aligner = Align.PairwiseAligner(mode="global", match_score=1,
                                    mismatch_score=-1, open_gap_score=-5,
                                    extend_gap_score=-0.5)

    seqs, tag, desc = {}, {}, {}
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        g = MERGE.get(f.stem.split("__")[0], f.stem.split("__")[0])
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if rot:
            seqs[f.stem] = rot
            tag[f.stem] = f"KR:{g}"
            desc[f.stem] = f"Korean panel {g}"

    for r in SeqIO.parse(str(GLOBAL_FASTA), "fasta"):
        acc = r.id.split()[0]
        if acc in seqs:
            continue
        rot = rotate(str(r.seq))
        if not rot:
            continue
        d = r.description
        is_il, is_md = bool(RE_IL.search(d)), bool(RE_MD.search(d))
        seqs[acc] = rot
        tag[acc] = ("ref:IL" if is_il and not is_md else
                    "ref:Mild" if is_md and not is_il else "ref:unlabelled")
        desc[acc] = d

    for r in SeqIO.parse(str(EXTRA), "fasta"):
        acc = r.id.split()[0]
        if acc in JP_REC and acc not in seqs:
            rot = rotate(str(r.seq))
            if rot:
                seqs[acc] = rot
                tag[acc] = f"JP:{JP_REC[acc]}"
                desc[acc] = f"Japanese recombinant {JP_REC[acc]}"

    names = sorted(seqs)
    N = len(names)
    comp = collections.Counter(tag[n].split(":")[0] for n in names)
    print(f"genomes: {N}  {dict(comp)}", flush=True)

    ref = seqs.get(REF_ACC)
    if ref is None:
        raise SystemExit(f"reference {REF_ACC} not available")
    L = len(ref)
    print(f"reference {REF_ACC}, {L} nt; projecting", flush=True)

    M = np.zeros((N, L), dtype=np.uint8)
    for i, n in enumerate(names):
        M[i] = project(ref, seqs[n], aligner)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{N}", flush=True)
    np.save(OUT_DIR / "projection.npy", M)

    # ---- validate against the exact pairwise matrix ----------------------
    meta = json.loads((EXACT / "names.json").read_text(encoding="utf8"))
    ex_names = meta["names"]
    Dex = np.load(EXACT / "distance_matrix.npy")
    pos = {n: i for i, n in enumerate(names)}
    keep = [(k, pos[n]) for k, n in enumerate(ex_names) if n in pos]
    print(f"\nvalidation on {len(keep)} shared genomes", flush=True)
    ia = np.array([a for a, _ in keep])
    ib = np.array([b for _, b in keep])
    approx = np.vstack([identity_rows(M, b, ib) for b in ib])
    exact = 1.0 - Dex[np.ix_(ia, ia)]
    iu = np.triu_indices(len(keep), 1)
    da, de = approx[iu], exact[iu]
    mae = float(np.abs(da - de).mean())
    bias = float((da - de).mean())
    agree = float(((da >= CUT) == (de >= CUT)).mean())
    print(f"  mean abs error {mae * 100:.3f} %   bias {bias * 100:+.3f} %   "
          f"max {np.abs(da - de).max() * 100:.3f} %")
    print(f"  agreement on the 94 % call: {agree * 100:.2f} %")
    if mae > MAX_MAE or agree < MIN_CALL_AGREE:
        raise SystemExit("approximation not tight enough; stopping")
    print("  validation passed", flush=True)

    # ---- full pairwise ----------------------------------------------------
    print(f"\nfull pairwise on {N} genomes", flush=True)
    D = np.zeros((N, N), dtype=np.float32)
    allj = np.arange(N)
    for i in range(N):
        D[i] = 1.0 - identity_rows(M, i, allj)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{N}", flush=True)
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    np.save(OUT_DIR / "distance_matrix.npy", D)

    (OUT_DIR / "names.json").write_text(json.dumps(
        {"names": names, "tag": tag, "reference": REF_ACC,
         "validation": {"mae": mae, "bias": bias, "call_agreement": agree}},
        indent=2, ensure_ascii=False), encoding="utf8")

    # ---- cluster ----------------------------------------------------------
    cond = squareform(D.astype(np.float64), checks=False)
    report = {}
    for method in ("average", "complete"):
        lab = fcluster(linkage(cond, method=method), t=1 - CUT,
                       criterion="distance")
        cnt = collections.Counter(lab)
        order = {c: r for r, (c, _) in enumerate(cnt.most_common(), 1)}
        groups = collections.defaultdict(list)
        for n, c in zip(names, lab):
            groups[order[c]].append(n)
        print(f"\n=== {method} linkage at {CUT:.0%} -> {len(groups)} clusters ===")
        rows = []
        for c in sorted(groups):
            members = groups[c]
            comp = collections.Counter(tag[m] for m in members)
            geos = collections.Counter(geo(desc[m]) for m in members
                                       if tag[m].startswith("ref"))
            if len(members) >= 3:
                print(f"  C{c:<3d} n={len(members):5d}  "
                      + ", ".join(f"{k}:{v}" for k, v in comp.most_common(5))
                      + "  | geo " + ", ".join(f"{k}:{v}" for k, v
                                               in geos.most_common(5)))
            rows.append({"cluster": c, "n": len(members),
                         "composition": dict(comp), "geography": dict(geos),
                         "members": members})
        singles = sum(1 for c in groups if len(groups[c]) == 1)
        print(f"  (clusters of size 1: {singles})")
        report[method] = {"n_clusters": len(groups), "n_singletons": singles,
                          "clusters": rows}

    (OUT_DIR / "clusters.json").write_text(
        json.dumps({"cut": CUT, "n": N, "methods": report}, indent=2,
                   ensure_ascii=False), encoding="utf8")
    with open(OUT_DIR / "membership.tsv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["name", "tag", "average", "complete", "description"])
        assign = {m: {} for m in names}
        for meth in report:
            for c in report[meth]["clusters"]:
                for mem in c["members"]:
                    assign[mem][meth] = c["cluster"]
        for n in names:
            w.writerow([n, tag[n], assign[n].get("average", ""),
                        assign[n].get("complete", ""), desc[n][:110]])
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
