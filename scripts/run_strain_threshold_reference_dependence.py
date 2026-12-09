"""Does the 94 % strain call depend on which isolate you pick as the reference?

The thesis places KG groups against reference strain classes and reads the 94 %
begomovirus strain threshold off that comparison. That procedure assumes the
reference classes behave like classes: that members are mutually above the
threshold and that the two classes are mutually below it. Neither assumption has
been tested on the library, and KG4 already shows the problem -- it is 93.51 %
identical to the TYLCV-IL reference MH680950.1 but 94.45 % to the TYLCV-IL
isolate AB116631.1, so the same group is a different strain or the same strain
depending on which IL genome is chosen.

This script measures how bad that is. It takes every library genome whose
description carries an IL or a Mild strain label, computes all pairwise
identities on the ICTV scale, and reports:

    within IL      how many pairs fall BELOW 94 %   (class not closed)
    within Mild    the same
    IL vs Mild     how many pairs sit ABOVE 94 %    (classes not separated)

and then, for each KG group consensus, the number of IL-labelled and
Mild-labelled isolates it reaches 94 % with. A group that reaches some but not
all members of a class cannot be assigned by this rule.

Labels are taken from the GenBank description, which is itself the convention
under test; isolates labelled both or neither are skipped.

Usage:
    python scripts/run_strain_threshold_reference_dependence.py [max_per_class]
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import random
import re
import statistics
import sys
from pathlib import Path

from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
GLOBAL_FASTA = (ROOT.parent / "02_RdRp_TYLCV_Project_Global" / "data"
                / "raw_global_1691" / "TYLCV_sequence_1691.fasta")
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
OUT_DIR = ROOT / "results" / "strain_demarcation_2026-10"

NONA = "TAATATTAC"
CUT = 0.94
SEED = 42
GROUPS = ["KG1", "KG2", "KG3", "KG4", "KG5", "KG6", "REC"]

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


def consensus(seqs):
    L = collections.Counter(len(s) for s in seqs).most_common(1)[0][0]
    seqs = [s for s in seqs if len(s) == L]
    return "".join(collections.Counter(s[i] for s in seqs).most_common(1)[0][0]
                   for i in range(L))


def describe(vals, label, below=True):
    if not vals:
        return {}
    n_bad = sum(1 for v in vals if ((v < CUT) if below else (v >= CUT)))
    d = {
        "label": label, "n_pairs": len(vals),
        "min": round(min(vals), 5), "median": round(statistics.median(vals), 5),
        "max": round(max(vals), 5),
        ("n_below_94" if below else "n_at_or_above_94"): n_bad,
        ("pct_below_94" if below else "pct_at_or_above_94"):
            round(100 * n_bad / len(vals), 2),
    }
    return d


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = random.Random(SEED)
    aligner = Align.PairwiseAligner(mode="global", match_score=1,
                                    mismatch_score=-1, open_gap_score=-5,
                                    extend_gap_score=-0.5)

    il, md, desc = {}, {}, {}
    for r in SeqIO.parse(str(GLOBAL_FASTA), "fasta"):
        acc = r.id.split()[0]
        d = r.description
        is_il, is_md = bool(RE_IL.search(d)), bool(RE_MD.search(d))
        if is_il == is_md:
            continue
        rot = rotate(str(r.seq))
        if not rot:
            continue
        (il if is_il else md)[acc] = rot
        desc[acc] = d
    for pool in (il, md):
        if len(pool) > cap:
            for k in rng.sample(list(pool), len(pool) - cap):
                pool.pop(k)
    print(f"IL-labelled {len(il)}, Mild-labelled {len(md)}", flush=True)

    groups = collections.defaultdict(list)
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if rot:
            groups[f.stem.split("__")[0]].append(rot)
    cons = {g: consensus(v) for g, v in groups.items() if g in GROUPS}

    ia, ma = sorted(il), sorted(md)
    rows = []

    def pairs(xs, ys, pool_x, pool_y, tag, same):
        out = []
        for i, a in enumerate(xs):
            start = i + 1 if same else 0
            for b in (ys[start:] if same else ys):
                v = identity(pool_x[a], pool_y[b], aligner)
                out.append(v)
                rows.append({"comparison": tag, "a": a, "b": b,
                             "identity": round(v, 5),
                             "same_strain_94": int(v >= CUT)})
            if i % 10 == 0:
                print(f"  {tag} {i}/{len(xs)}", flush=True)
        return out

    v_il = pairs(ia, ia, il, il, "within_IL", True)
    v_md = pairs(ma, ma, md, md, "within_Mild", True)
    v_x = pairs(ia, ma, il, md, "IL_vs_Mild", False)

    summary = {
        "threshold": CUT,
        "within_IL": describe(v_il, "within IL-labelled", below=True),
        "within_Mild": describe(v_md, "within Mild-labelled", below=True),
        "IL_vs_Mild": describe(v_x, "IL-labelled vs Mild-labelled", below=False),
    }

    # reference dependence for each KG group
    grp = {}
    for g in GROUPS:
        if g not in cons:
            continue
        hits_il = [a for a in ia if identity(cons[g], il[a], aligner) >= CUT]
        hits_md = [a for a in ma if identity(cons[g], md[a], aligner) >= CUT]
        grp[g] = {
            "n_IL_at_or_above_94": len(hits_il), "n_IL_total": len(ia),
            "n_Mild_at_or_above_94": len(hits_md), "n_Mild_total": len(ma),
            "ambiguous_vs_IL": 0 < len(hits_il) < len(ia),
            "ambiguous_vs_Mild": 0 < len(hits_md) < len(ma),
            "example_IL_hits": hits_il[:5],
        }
        print(f"  {g}: IL {len(hits_il)}/{len(ia)}, Mild {len(hits_md)}/{len(ma)}",
              flush=True)
    summary["kg_groups"] = grp

    with open(OUT_DIR / "strain_threshold_pairs.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "strain_threshold_reference_dependence.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")

    print("\n=== is the 94 % rule consistent on the reference classes? ===")
    s = summary["within_IL"]
    print(f"  within IL   : {s['n_pairs']} pairs, {s['min']*100:.2f}-"
          f"{s['max']*100:.2f}%, {s['n_below_94']} pairs "
          f"({s['pct_below_94']}%) BELOW 94")
    s = summary["within_Mild"]
    print(f"  within Mild : {s['n_pairs']} pairs, {s['min']*100:.2f}-"
          f"{s['max']*100:.2f}%, {s['n_below_94']} pairs "
          f"({s['pct_below_94']}%) BELOW 94")
    s = summary["IL_vs_Mild"]
    print(f"  IL vs Mild  : {s['n_pairs']} pairs, {s['min']*100:.2f}-"
          f"{s['max']*100:.2f}%, {s['n_at_or_above_94']} pairs "
          f"({s['pct_at_or_above_94']}%) AT OR ABOVE 94")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
