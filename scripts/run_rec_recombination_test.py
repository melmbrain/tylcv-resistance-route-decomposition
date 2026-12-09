"""Formal breakpoint test for the REC group.

The project already has thirteen REC analyses - changepoint scans, a Viterbi state
path, bootstrap transition zones - and they agree on a late-genome shift around
W48-W49. All of them run on model output, though, so the manuscript stops short of
calling it recombination and reports "regional route support" instead.

This asks the question directly on sequence. For each REC isolate, compare how well
it is explained by one parental lineage across the whole genome against how well it
is explained by one parent before a breakpoint and the other after it. The gain from
allowing that second parent is the statistic; the null comes from shuffling site
order, which destroys positional clustering while leaving base composition and
overall divergence untouched. That is the logic behind MaxChi and Chimaera.

Parents are the two lineage consensuses the route framework already defines:
  wild      KG1 + KG2
  kg45      KG4 + KG5 + KG6

KG3 and REC are held out of both consensuses so neither parent is fitted to the
sequences being tested. Non-REC isolates are scored the same way as a control - a
test that flags everything is not measuring recombination.

Genomes are circular, so each is rotated onto the geminivirus origin nonanucleotide
TAATATTAC before alignment, then projected onto reference coordinates.

Usage:
    python scripts/run_rec_recombination_test.py [n_permutation]
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Align import PairwiseAligner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENOME_DIR = PROJECT_ROOT / "results" / "kg_strain_analysis" / "genomes"
OUT_DIR = PROJECT_ROOT / "results" / "rec_recombination_test_2026-08"

ORIGIN = "TAATATTAC"          # geminivirus origin of replication, universally conserved
WILD_PARENT = {"KG1", "KG2"}
KG45_PARENT = {"KG4", "KG5", "KG6"}
HELD_OUT = {"KG3", "REC"}     # never contribute to a parent consensus
# A breakpoint must leave this fraction of the discriminating sites on each side, so
# a single divergent tail cannot masquerade as recombination. This was first written
# as a flat 150 sites, which silently disabled the scan: the two lineages differ at
# only 198 positions genome-wide, leaving no admissible breakpoint at all.
MIN_SEGMENT_FRACTION = 0.10
MIN_SEGMENT_FLOOR = 10
SEED = 42


def load_genomes() -> tuple[list[str], list[str], list[str]]:
    groups, ids, seqs = [], [], []
    for path in sorted(GENOME_DIR.glob("*.fasta")):
        stem = path.stem
        group, _, record = stem.partition("__")
        rec = next(SeqIO.parse(path, "fasta"), None)
        if rec is None:
            continue
        groups.append(group)
        ids.append(record or stem)
        seqs.append(str(rec.seq).upper().replace("U", "T"))
    return groups, ids, seqs


def rotate_to_origin(seq: str) -> str | None:
    idx = seq.find(ORIGIN)
    if idx < 0:
        doubled = seq + seq
        idx = doubled.find(ORIGIN)
        if idx < 0 or idx >= len(seq):
            return None
    return seq[idx:] + seq[:idx]


def project_to_reference(ref: str, seqs: list[str]) -> np.ndarray:
    """Align every genome to the reference and keep reference columns only."""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -8
    aligner.extend_gap_score = -0.4

    rows = []
    for i, s in enumerate(seqs):
        if s == ref:
            rows.append(ref)
            continue
        aln = aligner.align(ref, s)[0]
        r, q = str(aln[0]), str(aln[1])
        rows.append("".join(qq for rr, qq in zip(r, q) if rr != "-"))
        if (i + 1) % 25 == 0:
            print(f"    aligned {i + 1}/{len(seqs)}", flush=True)
    return np.array([list(r) for r in rows])


def consensus(mat: np.ndarray) -> np.ndarray:
    out = []
    for col in mat.T:
        vals = [c for c in col if c in "ACGT"]
        out.append(Counter(vals).most_common(1)[0][0] if vals else "N")
    return np.array(out)


def best_breakpoint(match_a: np.ndarray, match_b: np.ndarray) -> tuple[int, int, str]:
    """Best single breakpoint over two parental match vectors.

    Returns (position, matches, orientation) where orientation says which parent
    explains the left-hand side.
    """
    ca, cb = np.cumsum(match_a), np.cumsum(match_b)
    total_a, total_b = ca[-1], cb[-1]
    n = len(match_a)

    # The breakpoint sweep must include the degenerate ends, otherwise the two-parent
    # model does not nest the one-parent model and a sequence that really is pure
    # parent A scores *worse* under two parents than under one - which is how KG1,
    # a parent lineage, ended up with a mean gain of -19.
    pos = np.arange(0, n + 1)
    ab = np.concatenate([[0], ca])[pos] + (total_b - np.concatenate([[0], cb])[pos])
    ba = np.concatenate([[0], cb])[pos] + (total_a - np.concatenate([[0], ca])[pos])
    i_ab, i_ba = int(ab.argmax()), int(ba.argmax())
    if ab[i_ab] >= ba[i_ba]:
        best_pos, best_val, orient = int(pos[i_ab]), int(ab[i_ab]), "wild_then_kg45"
    else:
        best_pos, best_val, orient = int(pos[i_ba]), int(ba[i_ba]), "kg45_then_wild"

    # An optimum sitting at either end is "one parent explains everything", not a
    # breakpoint. Report it as such rather than as a recombination event.
    margin = max(MIN_SEGMENT_FLOOR, int(round(MIN_SEGMENT_FRACTION * n)))
    if best_pos < margin or best_pos > n - margin:
        return -1, best_val, "single_parent"
    return best_pos, best_val, orient


def main() -> None:
    n_perm = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    groups, ids, raw = load_genomes()
    print(f"genomes loaded: {len(raw)}")

    rotated, keep = [], []
    for g, i, s in zip(groups, ids, raw):
        r = rotate_to_origin(s)
        if r is None:
            print(f"  origin motif not found, skipped: {g}__{i}")
            continue
        rotated.append(r)
        keep.append((g, i))
    groups = [g for g, _ in keep]
    ids = [i for _, i in keep]
    print(f"rotated onto {ORIGIN}: {len(rotated)}")

    modal_len = Counter(len(s) for s in rotated).most_common(1)[0][0]
    ref = next(s for s, g in zip(rotated, groups) if g == "KG1" and len(s) == modal_len)
    print(f"reference length {len(ref)}; projecting {len(rotated)} genomes")
    mat = project_to_reference(ref, rotated)
    print(f"alignment matrix {mat.shape}")

    garr = np.array(groups)
    wild_cons = consensus(mat[np.isin(garr, list(WILD_PARENT))])
    kg45_cons = consensus(mat[np.isin(garr, list(KG45_PARENT))])
    informative = (wild_cons != kg45_cons) & (wild_cons != "N") & (kg45_cons != "N")
    print(f"parent-discriminating sites: {informative.sum()} / {mat.shape[1]}")

    wc, kc = wild_cons[informative], kg45_cons[informative]
    # map informative-site index back onto reference coordinates so a breakpoint can
    # be quoted as a genome position rather than an index into a filtered vector
    informative_pos = np.flatnonzero(informative)
    rng = np.random.default_rng(SEED)
    rows = []

    for g, i, row in zip(groups, ids, mat):
        if g in WILD_PARENT or g in KG45_PARENT:
            role = "parent_side"
        elif g == "REC":
            role = "test"
        else:
            role = "control"
        s = row[informative]
        ma = (s == wc).astype(np.int32)
        mb = (s == kc).astype(np.int32)

        one = int(max(ma.sum(), mb.sum()))
        pos, two, orient = best_breakpoint(ma, mb)
        gain = two - one

        null = []
        for _ in range(n_perm):
            order = rng.permutation(len(ma))
            _, t, _ = best_breakpoint(ma[order], mb[order])
            null.append(t - one)
        null = np.asarray(null)
        z = (gain - null.mean()) / null.std(ddof=1) if null.std(ddof=1) > 0 else np.nan
        p = float((null >= gain).mean())

        rows.append({
            "group": g, "record_id": i, "role": role,
            "informative_sites": int(informative.sum()),
            "best_one_parent_matches": one,
            "best_two_parent_matches": two,
            "gain": int(gain),
            "breakpoint_informative_index": pos,
            "breakpoint_reference_position": (
                int(informative_pos[pos]) if 0 <= pos < len(informative_pos) else -1
            ),
            "orientation": orient,
            "null_gain_mean": round(float(null.mean()), 2),
            "null_gain_sd": round(float(null.std(ddof=1)), 2),
            "z": round(float(z), 2),
            "p_perm": round(p, 4),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "recombination_test_per_isolate.tsv", sep="\t", index=False)

    print("\n=== gain over a single parent, by role ===")
    print(out.groupby("role")[["gain", "z"]].describe()[[("gain", "mean"), ("gain", "max"),
                                                          ("z", "mean"), ("z", "max")]].to_string())

    print("\n=== by group ===")
    summary = out.groupby("group").agg(
        n=("record_id", "size"),
        gain_mean=("gain", "mean"),
        z_mean=("z", "mean"),
        n_significant=("p_perm", lambda s: int((s < 0.05).sum())),
    ).round(2)
    print(summary.to_string())
    summary.to_csv(OUT_DIR / "recombination_test_by_group.tsv", sep="\t")

    rec = out[out["role"] == "test"]
    ctrl = out[out["role"] == "control"]
    if len(rec):
        print(f"\nREC isolates with p < 0.05: {(rec['p_perm'] < 0.05).sum()} / {len(rec)}")
        bp = rec[rec["breakpoint_informative_index"] >= 0]["breakpoint_informative_index"]
        if len(bp):
            print(f"breakpoint index over informative sites: median {bp.median():.0f}, "
                  f"IQR [{bp.quantile(.25):.0f}, {bp.quantile(.75):.0f}]  "
                  f"({len(bp)}/{len(rec)} isolates placed a breakpoint)")
        print(f"orientation: {dict(Counter(rec['orientation']))}")

    # The permutation null says whether a breakpoint beats shuffled sites, which any
    # structured lineage can manage. The question that matters is whether REC does it
    # more than a non-parent lineage that is not called recombinant, so compare
    # against KG3 - the other group held out of both parent consensuses.
    if len(rec) and len(ctrl):
        print("\n=== REC vs KG3 (both held out of the parent consensuses) ===")
        cmp = pd.concat([rec.assign(arm="REC"), ctrl.assign(arm="KG3")])
        print(cmp.groupby("arm")[["gain", "z"]].agg(["mean", "median", "max"]).round(2).to_string())
        rec_bp = (rec["breakpoint_informative_index"] >= 0).mean()
        ctrl_bp = (ctrl["breakpoint_informative_index"] >= 0).mean()
        print(f"  fraction placing an interior breakpoint: REC {rec_bp:.2f} vs KG3 {ctrl_bp:.2f}")
        if rec["gain"].mean() <= ctrl["gain"].mean():
            print("  gain magnitude does not separate REC from the control")

        # Magnitude is the wrong axis here. A lineage that inherited one recombination
        # event should agree on where the breakpoint is; sporadic per-isolate noise
        # should not. Consistency is what distinguishes the two.
        print("\n=== breakpoint consistency ===")
        for arm, df in (("REC", rec), ("KG3", ctrl)):
            placed = df[df["breakpoint_reference_position"] >= 0]
            if not len(placed):
                print(f"  {arm:4s} no interior breakpoints")
                continue
            modal_pos, modal_n = Counter(placed["breakpoint_reference_position"]).most_common(1)[0]
            orients = Counter(placed["orientation"])
            print(f"  {arm:4s} n={len(df):3d}  placed={len(placed):3d}  "
                  f"distinct positions={placed['breakpoint_reference_position'].nunique():3d}  "
                  f"modal position={modal_pos} shared by {modal_n}/{len(placed)}  "
                  f"orientations={dict(orients)}")

    (OUT_DIR / "summary.json").write_text(json.dumps({
        "n_permutation": n_perm, "origin_motif": ORIGIN,
        "wild_parent": sorted(WILD_PARENT), "kg45_parent": sorted(KG45_PARENT),
        "held_out_of_parents": sorted(HELD_OUT),
        "min_segment_fraction": MIN_SEGMENT_FRACTION,
        "min_segment_floor": MIN_SEGMENT_FLOOR,
        "alignment_shape": list(mat.shape),
        "informative_sites": int(informative.sum()),
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
