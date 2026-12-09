"""Per-ORF neighbour-joining trees with bootstrap support.

The existing ORF "phylogenetic support" analysis reports pairwise identity,
silhouette and nearest-neighbour accuracy, plus a UPGMA dendrogram over six group
medoids. That is a distance summary, not a phylogeny, and it carries no support
values - so the claim that C1/REP and C4 (and not V1/V2/C2/C3) separate KG1-3 from
KG4/5/REC has no statistical backing.

This adds the missing piece: a neighbour-joining tree per ORF over all isolates,
with support estimated by resampling alignment columns. The number that matters is
how often the escape-side supergroup comes out as a clade, which is exactly the
reported pattern restated as a testable quantity.

Two ORFs (C1/REP, C4) carry length polymorphism - C4 is 291 nt everywhere except
KG5/KG6, which are 300 - so sequences are first aligned to the modal-length
consensus rather than assumed to be aligned.

Usage:
    python scripts/run_orf_bootstrap_phylogeny.py [n_bootstrap]
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
from Bio import SeqIO
from Bio.Align import PairwiseAligner
from Bio.Phylo.BaseTree import Tree
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CDS_DIR = PROJECT_ROOT / "results" / "orf_cds_phylogenetic_support" / "cds_fasta"
OUT_DIR = PROJECT_ROOT / "results" / "orf_bootstrap_phylogeny_2026-08"

# publication-facing labels: KG6 is an unpublished internal split of KG5
WILD_SIDE = {"KG1", "KG2", "KG3"}
ESCAPE_SIDE = {"KG4", "KG5", "KG6", "REC"}

SEED = 42
BASES = {"A": 0, "C": 1, "G": 2, "T": 3}


def parse_records(path: Path):
    ids, groups, seqs = [], [], []
    for rec in SeqIO.parse(path, "fasta"):
        parts = rec.id.split("|")
        groups.append(parts[0])
        ids.append(parts[1] if len(parts) > 1 else rec.id)
        seqs.append(str(rec.seq).upper())
    return ids, groups, seqs


def align_to_consensus(seqs: list[str]) -> list[str]:
    """Reference-guided alignment onto the modal-length sequence."""
    lengths = collections.Counter(len(s) for s in seqs)
    if len(lengths) == 1:
        return seqs
    modal_len = lengths.most_common(1)[0][0]
    ref = next(s for s in seqs if len(s) == modal_len)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5

    out = []
    for s in seqs:
        if len(s) == modal_len:
            out.append(s)
            continue
        aln = aligner.align(ref, s)[0]
        # keep only the columns where the reference has a base, so every sequence
        # ends up on the reference coordinate system
        ref_row, qry_row = str(aln[0]), str(aln[1])
        out.append("".join(q for r, q in zip(ref_row, qry_row) if r != "-"))
    return out


def encode(seqs: list[str]) -> np.ndarray:
    n, L = len(seqs), len(seqs[0])
    arr = np.full((n, L), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            arr[i, j] = BASES.get(ch, -1)
    return arr


def p_distance(arr: np.ndarray) -> np.ndarray:
    n = arr.shape[0]
    d = np.zeros((n, n))
    valid = arr >= 0
    for i in range(n):
        both = valid[i] & valid
        diff = (arr[i] != arr) & both
        counts = both.sum(axis=1)
        d[i] = np.where(counts > 0, diff.sum(axis=1) / np.maximum(counts, 1), 0.0)
    np.fill_diagonal(d, 0.0)
    return (d + d.T) / 2


def nj_tree(dist: np.ndarray, names: list[str]) -> Tree:
    lower = [[float(dist[i][j]) for j in range(i + 1)] for i in range(len(names))]
    return DistanceTreeConstructor().nj(DistanceMatrix(names, lower))


def escape_clade_support(tree: Tree, escape_names: set[str], all_names: set[str]) -> bool:
    """True when some clade of the tree is exactly the escape-side set.

    NJ trees are unrooted, so the escape side may appear as a clade or as its
    complement; both count as recovering the split.
    """
    wild_names = all_names - escape_names
    for clade in tree.get_nonterminals():
        tips = {t.name for t in clade.get_terminals()}
        if tips == escape_names or tips == wild_names:
            return True
    return False


def split_distance(dist: np.ndarray, groups: list[str]) -> dict:
    """How separated the two supergroups are, independent of tree topology."""
    g = np.array([0 if x in WILD_SIDE else 1 for x in groups])
    within = np.concatenate([
        dist[np.ix_(g == 0, g == 0)][np.triu_indices((g == 0).sum(), 1)],
        dist[np.ix_(g == 1, g == 1)][np.triu_indices((g == 1).sum(), 1)],
    ])
    between = dist[np.ix_(g == 0, g == 1)].ravel()
    return {
        "within_mean": float(within.mean()),
        "between_mean": float(between.mean()),
        "separation": float(between.mean() - within.mean()),
    }


def main() -> None:
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []

    for path in sorted(CDS_DIR.glob("*.fasta")):
        orf = path.stem.replace("_cds", "")
        ids, groups, seqs = parse_records(path)
        seqs = align_to_consensus(seqs)
        arr = encode(seqs)

        names = [f"{g}__{i}" for g, i in zip(groups, ids)]
        escape_names = {n for n, g in zip(names, groups) if g in ESCAPE_SIDE}
        all_names = set(names)

        base_dist = p_distance(arr)
        base_tree = nj_tree(base_dist, names)
        observed = escape_clade_support(base_tree, escape_names, all_names)
        sep = split_distance(base_dist, groups)

        hits = 0
        L = arr.shape[1]
        for _ in range(n_boot):
            cols = rng.integers(0, L, size=L)
            d = p_distance(arr[:, cols])
            if escape_clade_support(nj_tree(d, names), escape_names, all_names):
                hits += 1
        support = hits / n_boot

        lengths = collections.Counter(len(s) for s in parse_records(path)[2])
        rows.append({
            "orf": orf,
            "n_isolates": len(ids),
            "aligned_length": L,
            "length_classes": len(lengths),
            "escape_clade_in_observed_tree": observed,
            "bootstrap_support": round(support, 3),
            "n_bootstrap": n_boot,
            **{k: round(v, 4) for k, v in sep.items()},
        })
        print(f"{orf:8s} n={len(ids):4d} L={L:5d}  observed_clade={observed!s:5s} "
              f"bootstrap={support:.2f}  separation={sep['separation']:+.4f}", flush=True)

        with (OUT_DIR / f"{orf}_nj.nwk").open("w", encoding="utf-8") as fh:
            from Bio import Phylo
            Phylo.write(base_tree, fh, "newick")

    import pandas as pd
    out = pd.DataFrame(rows).sort_values("bootstrap_support", ascending=False)
    out.to_csv(OUT_DIR / "orf_bootstrap_summary.tsv", sep="\t", index=False)
    (OUT_DIR / "summary.json").write_text(
        json.dumps({"n_bootstrap": n_boot, "wild_side": sorted(WILD_SIDE),
                    "escape_side": sorted(ESCAPE_SIDE), "rows": rows},
                   indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== per-ORF support for the KG1-3 / KG4,5,REC split ===")
    print(out[["orf", "n_isolates", "aligned_length", "length_classes",
               "escape_clade_in_observed_tree", "bootstrap_support",
               "separation"]].to_string(index=False))
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
