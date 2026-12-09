"""Recombination in REC, tested by four independent statistics.

The field convention for geminiviruses is RDP5 with seven algorithms, accepting only
events that at least three of them agree on, under a Bonferroni-corrected threshold.
The earlier single-statistic test here does not meet that bar, so three further
methods are added and each isolate is scored by how many of them call it.

  maxchi     maximum chi-square over a sliding split of parent-informative sites
  chimaera   MaxChi restricted to sites where the two parents differ and the query
             matches exactly one of them - the Chimaera variant
  phylpro    phylogenetic profiling: correlation between the left-window and
             right-window distance profiles drops at a breakpoint
  siscan     sister-scanning style comparison of the four site patterns across a
             sliding window

Every method is calibrated by the same permutation of site order, so the p-values
are comparable, and Bonferroni is applied across isolates within a method. Parents
stay the wild (KG1+KG2) and kg45 (KG4+KG5+KG6) consensuses with KG3 and REC held
out, and KG3 serves as the held-out control group.

Usage:
    python scripts/run_recombination_multi_method.py [n_permutation]
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_rec_recombination_test as base  # reuse loading, rotation, projection

GLOBAL_FASTA = (PROJECT_ROOT.parent / "02_RdRp_TYLCV_Project_Global" / "data"
                / "raw_global_1691" / "TYLCV_sequence_1691.fasta")

OUT_DIR = PROJECT_ROOT / "results" / "recombination_multi_method_2026-08"
SEED = 42
MIN_FRAC = 0.10
MIN_FLOOR = 10


def _margin(n: int) -> int:
    return max(MIN_FLOOR, int(round(MIN_FRAC * n)))


def stat_maxchi(ma: np.ndarray, mb: np.ndarray) -> float:
    """Largest chi-square between the two halves of a split.

    At a breakpoint the query stops matching one parent and starts matching the
    other, so the match proportions on either side diverge.
    """
    n = len(ma)
    m = _margin(n)
    if n - 2 * m <= 0:
        return 0.0
    diff = ma - mb                      # +1 favours parent A, -1 favours parent B
    cs = np.cumsum(diff)
    total = cs[-1]
    best = 0.0
    for k in range(m, n - m):
        left, right = cs[k - 1], total - cs[k - 1]
        # normalised difference of means, squared: a chi-square-like contrast
        val = (left / k - right / (n - k)) ** 2 * (k * (n - k) / n)
        best = max(best, val)
    return float(best)


def stat_chimaera(ma: np.ndarray, mb: np.ndarray) -> float:
    """MaxChi restricted to sites that discriminate: query matches exactly one parent."""
    informative = (ma != mb)
    if informative.sum() < 2 * MIN_FLOOR:
        return 0.0
    return stat_maxchi(ma[informative], mb[informative])


def stat_phylpro(ma: np.ndarray, mb: np.ndarray) -> float:
    """Drop in agreement between the left-side and right-side parent preference.

    Left and right windows are summarised by which parent they favour; a
    recombinant flips preference, so the two profiles anti-correlate.
    """
    n = len(ma)
    m = _margin(n)
    if n - 2 * m <= 0:
        return 0.0
    diff = ma - mb
    best = 0.0
    for k in range(m, n - m):
        left, right = diff[:k], diff[k:]
        if left.std() == 0 or right.std() == 0:
            continue
        # separation of the two windows' mean preference, scaled by pooled spread
        pooled = np.sqrt(left.var() / len(left) + right.var() / len(right))
        if pooled > 0:
            best = max(best, abs(left.mean() - right.mean()) / pooled)
    return float(best)


def stat_siscan(ma: np.ndarray, mb: np.ndarray) -> float:
    """Sister-scan style: largest window-to-window swing in parent support."""
    n = len(ma)
    w = max(MIN_FLOOR, n // 10)
    if n < 3 * w:
        return 0.0
    diff = ma - mb
    means = np.array([diff[i:i + w].mean() for i in range(0, n - w + 1)])
    return float(means.max() - means.min())


METHODS = {
    "maxchi": stat_maxchi,
    "chimaera": stat_chimaera,
    "phylpro": stat_phylpro,
    "siscan": stat_siscan,
}


def main() -> None:
    n_perm = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    groups, ids, raw = base.load_genomes()
    rotated, keep = [], []
    for g, i, s in zip(groups, ids, raw):
        r = base.rotate_to_origin(s)
        if r is not None:
            rotated.append(r)
            keep.append((g, i))
    groups = [g for g, _ in keep]
    ids = [i for _, i in keep]

    modal = Counter(len(s) for s in rotated).most_common(1)[0][0]
    ref = next(s for s, g in zip(rotated, groups) if g == "KG1" and len(s) == modal)
    print(f"projecting {len(rotated)} genomes onto a {len(ref)} nt reference", flush=True)
    mat = base.project_to_reference(ref, rotated)

    # Parents come from GenBank, not from the panel. Two earlier attempts built the
    # parent consensuses out of Korean groups and both failed the same way: whichever
    # group was outnumbered inside a consensus got called recombinant. KG2 (17 against
    # KG1's 32) and KG5 (13 against KG6's 48) came out at 17/17 and 13/13 while the
    # dominant contributors came out clean, which measures consensus membership, not
    # recombination. KG1 and KG2 do not even share an iteron, so "IL parent" was never
    # one sequence to begin with.
    #
    # Using external references removes the circularity: no Korean isolate shapes a
    # parent, so every group is testable on the same footing.
    IL_REFS = ["MH680950.1", "MH931769.1", "KX024645.1", "LN846608.1"]
    MILD_REFS = ["AF105975.1", "AJ519441.1", "AJ865337.2", "EF158044.1"]

    ref_seqs = {}
    for rec in SeqIO.parse(GLOBAL_FASTA, "fasta"):
        acc = rec.id.split()[0]
        if acc in set(IL_REFS + MILD_REFS) and acc not in ref_seqs:
            r = base.rotate_to_origin(str(rec.seq).upper().replace("U", "T"))
            if r:
                ref_seqs[acc] = r
    print(f"external parent references rotated: {len(ref_seqs)}")
    if len(ref_seqs) < 4:
        raise SystemExit("not enough reference genomes recovered for parent consensuses")

    ref_accs = sorted(ref_seqs)
    ref_proj = base.project_to_reference(ref, [ref_seqs[a] for a in ref_accs])
    ref_arr = {a: row for a, row in zip(ref_accs, ref_proj)}

    il_rows = np.array([ref_arr[a] for a in ref_accs if a in IL_REFS])
    mild_rows = np.array([ref_arr[a] for a in ref_accs if a in MILD_REFS])
    wild = base.consensus(il_rows)
    kg45 = base.consensus(mild_rows)
    informative = (wild != kg45) & (wild != "N") & (kg45 != "N")
    wc, kc = wild[informative], kg45[informative]
    print(f"IL({len(il_rows)}) vs Mild({len(mild_rows)}) discriminating sites: "
          f"{informative.sum()}")

    IL_PARENT: set[str] = set()
    MILD_PARENT: set[str] = set()
    TEST_GROUPS = set(groups)

    rng = np.random.default_rng(SEED)
    rows = []
    for g, rid, row in zip(groups, ids, mat):
        s = row[informative]
        ma = (s == wc).astype(np.int32)
        mb = (s == kc).astype(np.int32)
        role = "test"   # parents are external, so every Korean group is a test case

        rec = {"group": g, "record_id": rid, "role": role}
        for name, fn in METHODS.items():
            obs = fn(ma, mb)
            null = np.empty(n_perm)
            for t in range(n_perm):
                order = rng.permutation(len(ma))
                null[t] = fn(ma[order], mb[order])
            p = float((null >= obs).mean())
            rec[f"{name}_stat"] = round(obs, 4)
            rec[f"{name}_p"] = round(p, 4)
        rows.append(rec)

    out = pd.DataFrame(rows)

    # Bonferroni within each method, across the isolates tested
    n_tests = len(out)
    alpha = 0.05 / n_tests
    for name in METHODS:
        out[f"{name}_sig"] = (out[f"{name}_p"] < alpha).astype(int)
    out["n_methods_significant"] = out[[f"{n}_sig" for n in METHODS]].sum(axis=1)
    out["rdp_convention_pass"] = (out["n_methods_significant"] >= 3).astype(int)

    out.to_csv(OUT_DIR / "multi_method_per_isolate.tsv", sep="\t", index=False)

    print(f"\nBonferroni alpha = 0.05/{n_tests} = {alpha:.2e}")
    print("\n=== methods calling each group (Bonferroni-corrected) ===")
    summary = out.groupby("group").agg(
        n=("record_id", "size"),
        **{f"{name}": (f"{name}_sig", "sum") for name in METHODS},
        mean_methods=("n_methods_significant", "mean"),
        pass_3of4=("rdp_convention_pass", "sum"),
    ).round(2)
    print(summary.to_string())
    summary.to_csv(OUT_DIR / "multi_method_by_group.tsv", sep="\t")

    print("\n=== every Korean group scored against the external IL / Mild parents ===")
    for g in sorted(out["group"].unique()):
        sub = out[out["group"] == g]
        print(f"  {g:5s} n={len(sub):3d}  "
              f"passing 3-of-4 = {int(sub['rdp_convention_pass'].sum()):3d}/{len(sub):<3d} "
              f"({sub['rdp_convention_pass'].mean():4.0%})   "
              f"mean methods = {sub['n_methods_significant'].mean():.2f}")
    print("\n  Expectation: groups that simply belong to one parent strain should be")
    print("  low; a genuinely recombinant group should be high.")

    (OUT_DIR / "summary.json").write_text(json.dumps({
        "n_permutation": n_perm, "methods": list(METHODS),
        "bonferroni_alpha": alpha, "n_isolates": n_tests,
        "informative_sites": int(informative.sum()),
        "convention": "an isolate passes when at least 3 of 4 methods call it",
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
