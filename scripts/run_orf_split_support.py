"""Does each ORF actually carry the KG1-3 / KG4,5,REC split, and how strongly?

The existing ORF analysis reports pairwise identity, silhouette and
nearest-neighbour accuracy over a UPGMA dendrogram of six group medoids. It has no
confidence interval and no null, so the reported pattern - that C1/REP and C4, but
not V1/V2/C2/C3, reproduce the supergroup split - rests on point estimates.

Testing monophyly on a 194-tip tree was tried first and is the wrong instrument:
a single misplaced isolate breaks a clade of 100+ tips, so the statistic is 0 for
every ORF regardless of signal. What the claim actually says is that isolates sit
closer to their own supergroup than to the other one, which is a nearest-neighbour
question and can be given both an interval and a null:

  observed   fraction of isolates whose closest neighbour shares their supergroup
  bootstrap  resample alignment columns -> percentile interval
  null       shuffle supergroup labels -> what the same statistic gives by chance

Silhouette over the same distance matrix is reported alongside, since it uses all
pairs rather than just the closest one.

Two ORFs carry length polymorphism - C4 is 291 nt except in KG5/KG6, which are 300,
and C1/REP is 1071 or 1077 - so sequences are aligned to the modal-length consensus
first. That length difference is itself a discrete marker and is recorded.

Usage:
    python scripts/run_orf_split_support.py [n_bootstrap] [n_permutation]
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Align import PairwiseAligner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CDS_DIR = PROJECT_ROOT / "results" / "orf_cds_phylogenetic_support" / "cds_fasta"
OUT_DIR = PROJECT_ROOT / "results" / "orf_split_support_2026-08"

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
    cache: dict[str, str] = {}
    out = []
    for s in seqs:
        if len(s) == modal_len:
            out.append(s)
        elif s in cache:
            out.append(cache[s])
        else:
            aln = aligner.align(ref, s)[0]
            r, q = str(aln[0]), str(aln[1])
            projected = "".join(qq for rr, qq in zip(r, q) if rr != "-")
            cache[s] = projected
            out.append(projected)
    return out


def onehot(seqs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n, L = len(seqs), len(seqs[0])
    codes = np.full((n, L), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        codes[i] = [BASES.get(c, -1) for c in s]
    return codes, (codes >= 0)


def p_distance(codes: np.ndarray, valid: np.ndarray, cols: np.ndarray | None = None) -> np.ndarray:
    """Vectorised p-distance. Four matrix products instead of a per-row loop."""
    c = codes if cols is None else codes[:, cols]
    v = valid if cols is None else valid[:, cols]
    vf = v.astype(np.float32)
    same = np.zeros((c.shape[0], c.shape[0]), dtype=np.float32)
    for b in range(4):
        m = ((c == b) & v).astype(np.float32)
        same += m @ m.T
    denom = vf @ vf.T
    d = 1.0 - same / np.maximum(denom, 1.0)
    np.fill_diagonal(d, 0.0)
    return d


def nn_same_side(dist: np.ndarray, side: np.ndarray) -> float:
    d = dist.copy()
    np.fill_diagonal(d, np.inf)
    nearest = d.argmin(axis=1)
    return float((side[nearest] == side).mean())


def silhouette(dist: np.ndarray, side: np.ndarray) -> float:
    vals = []
    for i in range(len(side)):
        same = side == side[i]
        same[i] = False
        if not same.any() or (~(side == side[i])).sum() == 0:
            continue
        a = dist[i, same].mean()
        b = dist[i, side != side[i]].mean()
        vals.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_perm = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []

    for path in sorted(CDS_DIR.glob("*.fasta")):
        orf = path.stem.replace("_cds", "")
        ids, groups, raw = parse_records(path)
        len_classes = collections.Counter(len(s) for s in raw)
        len_by_group = {g: sorted({len(s) for s, gg in zip(raw, groups) if gg == g})
                        for g in sorted(set(groups))}

        seqs = align_to_consensus(raw)
        codes, valid = onehot(seqs)
        side = np.array([0 if g in WILD_SIDE else 1 for g in groups])

        dist = p_distance(codes, valid)
        obs_nn = nn_same_side(dist, side)
        obs_sil = silhouette(dist, side)

        L = codes.shape[1]
        boot = []
        for _ in range(n_boot):
            cols = rng.integers(0, L, size=L)
            boot.append(nn_same_side(p_distance(codes, valid, cols), side))
        boot = np.asarray(boot)

        null = []
        for _ in range(n_perm):
            null.append(nn_same_side(dist, rng.permutation(side)))
        null = np.asarray(null)
        z = (obs_nn - null.mean()) / null.std(ddof=1) if null.std(ddof=1) > 0 else np.nan

        # Length-matched control. C1/REP and C4 both carry an indel, so a perfect
        # separation could be nothing more than "the long allele sits on one side".
        # Re-run on the modal-length isolates alone: if the split survives there it
        # is carried by substitutions, not by the length difference.
        lens = np.array([len(s) for s in raw])
        modal = np.bincount(lens).argmax()
        keep = lens == modal
        ctrl: dict[str, object] = {
            "ctrl_n": int(keep.sum()),
            "ctrl_groups": ",".join(sorted({g for g, k in zip(groups, keep) if k})),
        }
        if len(len_classes) == 1:
            # no indel to control for; the control would just repeat the main test
            ctrl.update({"ctrl_nn": None, "ctrl_z": None, "ctrl_silhouette": None,
                         "ctrl_verdict": "n/a - single length class"})
        elif len(set(side[keep])) < 2:
            # every modal-length isolate is on one side, so the indel is the split
            ctrl.update({"ctrl_nn": None, "ctrl_z": None, "ctrl_silhouette": None,
                         "ctrl_verdict": "indel alone separates the supergroups"})
        else:
            sub = [s for s, k in zip(seqs, keep) if k]
            c_codes, c_valid = onehot(sub)
            c_dist = p_distance(c_codes, c_valid)
            c_side = side[keep]
            c_obs = nn_same_side(c_dist, c_side)
            c_null = np.array([nn_same_side(c_dist, rng.permutation(c_side))
                               for _ in range(n_perm)])
            c_z = ((c_obs - c_null.mean()) / c_null.std(ddof=1)
                   if c_null.std(ddof=1) > 0 else np.nan)
            ctrl.update({
                "ctrl_nn": round(float(c_obs), 4),
                "ctrl_z": round(float(c_z), 1),
                "ctrl_silhouette": round(silhouette(c_dist, c_side), 4),
                "ctrl_verdict": ("substitutions separate the supergroups"
                                 if c_z > 3 else "no separation without the indel"),
            })

        rows.append({
            "orf": orf,
            "n_isolates": len(ids),
            "aligned_length": L,
            "length_classes": len(len_classes),
            "length_polymorphism": "; ".join(f"{g}:{','.join(map(str, v))}"
                                             for g, v in len_by_group.items()),
            "nn_same_supergroup": round(obs_nn, 4),
            "boot_ci_lo": round(float(np.percentile(boot, 2.5)), 4),
            "boot_ci_hi": round(float(np.percentile(boot, 97.5)), 4),
            "null_mean": round(float(null.mean()), 4),
            "null_sd": round(float(null.std(ddof=1)), 4),
            "z_vs_null": round(float(z), 1),
            "silhouette": round(obs_sil, 4),
            **ctrl,
        })
        print(f"{orf:8s} n={len(ids):4d} L={L:5d}  NN={obs_nn:.3f} "
              f"[{np.percentile(boot,2.5):.3f}, {np.percentile(boot,97.5):.3f}]  "
              f"null={null.mean():.3f}±{null.std(ddof=1):.3f}  z={z:+.1f}  "
              f"sil={obs_sil:+.3f}", flush=True)

    out = pd.DataFrame(rows).sort_values("z_vs_null", ascending=False)
    out.to_csv(OUT_DIR / "orf_split_support.tsv", sep="\t", index=False)
    (OUT_DIR / "summary.json").write_text(
        json.dumps({"n_bootstrap": n_boot, "n_permutation": n_perm,
                    "wild_side": sorted(WILD_SIDE), "escape_side": sorted(ESCAPE_SIDE),
                    "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== supergroup split support by ORF ===")
    print(out[["orf", "nn_same_supergroup", "boot_ci_lo", "boot_ci_hi",
               "null_mean", "z_vs_null", "silhouette", "length_classes"]].to_string(index=False))
    print("\n=== length-matched control (modal-length isolates only) ===")
    print(out[["orf", "ctrl_n", "ctrl_groups", "ctrl_nn", "ctrl_z",
               "ctrl_silhouette", "ctrl_verdict"]].to_string(index=False))
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
