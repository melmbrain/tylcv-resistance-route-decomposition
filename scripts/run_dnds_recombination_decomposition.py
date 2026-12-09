"""Is the C4 diversifying signal real, or is it an artifact of the recombinant
replication module?

Thesis Table 5 reports C4 dN/dS on the resolved three-way split and finds the
only above-neutral value in the KG4 + REC arm. Section 3.10 then shows that KG4
and REC carry a replication module of non-TYLCV origin, which spans the whole of
C4. Recombination inflates dN/dS, because pairs drawn from two different
evolutionary histories accumulate apparent non-synonymous change that was never
produced by selection within either lineage.

This script separates the two. For each ORF it computes dN/dS on

    arm-level        IL_wild (KG1-KG3) / KG4+REC / Mild (KG5-KG6)
                     -- reproduces Table 5

    decomposed       KG4 only / REC only / KG4 x REC cross pairs
                     -- within-lineage selection versus the cross term

If the arm value is driven by the cross term, the headline reading of Table 5
has to be qualified. Method is identical to run_orf_selection_dnds.py:
Nei-Gojobori NG86 with Jukes-Cantor correction as implemented in Biopython,
degenerate pairs dropped rather than clamped, 95 % interval by bootstrap over
pairs with the same seed.

Usage:
    python scripts/run_dnds_recombination_decomposition.py [max_pairs_per_class]
"""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_orf_selection_dnds import (  # noqa: E402
    CDS_DIR, SEED, load_orf, pair_dn_ds, summarise, usable,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "dnds_decomposition_2026-10"
MAX_PAIRS = 400

# KG6 was an exploratory subdivision of KG5 and is merged back into it.
ARMS = {
    "IL_wild (KG1+KG2+KG3)": {"KG1", "KG2", "KG3"},
    "KG4+REC": {"KG4", "REC"},
    "Mild (KG5)": {"KG5", "KG6"},
}
ORF_ORDER = ["c4", "c1_rep", "v1_cp", "v2", "c2", "c3"]


def collect(seqs, idx_by_len, member):
    """All within-set pairs, formed inside a length class."""
    out = []
    for idx in idx_by_len.values():
        sel = [i for i in idx if member(i)]
        for k, a in enumerate(sel):
            for b in sel[k + 1:]:
                out.append((a, b))
    return out


def collect_cross(idx_by_len, left, right):
    out = []
    for idx in idx_by_len.values():
        la = [i for i in idx if left(i)]
        rb = [i for i in idx if right(i)]
        for a in la:
            for b in rb:
                out.append((a, b))
    return out


def run_class(name, orf, pairs, seqs, rng, rows):
    if not pairs:
        rows.append({"orf": orf, "comparison": name, "n_pairs_available": 0,
                     **summarise([])})
        print(f"  {name:26s} no pairs", flush=True)
        return
    sample = pairs if len(pairs) <= MAX_PAIRS else rng.sample(pairs, MAX_PAIRS)
    vals = [v for v in (pair_dn_ds(seqs[a], seqs[b]) for a, b in sample) if v]
    s = summarise(vals)
    rows.append({"orf": orf, "comparison": name,
                 "n_pairs_available": len(pairs), **s})
    r = f"{s['dNdS']:.3f}" if s["dNdS"] is not None else "n/a"
    ci = (f"{s['dNdS_ci_lo']:.3f}-{s['dNdS_ci_hi']:.3f}"
          if s["dNdS_ci_lo"] is not None else "n/a")
    print(f"  {name:26s} pairs={s['n_pairs']:4d}/{len(pairs):6d}  "
          f"dN/dS={r:>6s}  95% CI {ci}", flush=True)


def main():
    global MAX_PAIRS
    if len(sys.argv) > 1:
        MAX_PAIRS = int(sys.argv[1])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    rows = []

    paths = {p.stem.replace("_cds", ""): p for p in sorted(CDS_DIR.glob("*.fasta"))}
    for orf in [o for o in ORF_ORDER if o in paths] + \
               [o for o in paths if o not in ORF_ORDER]:
        groups, ids, seqs = load_orf(paths[orf])
        keep = [i for i, s in enumerate(seqs) if usable(s)]
        by_len = collections.defaultdict(list)
        for i in keep:
            by_len[len(seqs[i])].append(i)
        n = collections.Counter(groups[i] for i in keep)
        print(f"\n[{orf}] usable={len(keep)}/{len(seqs)}  "
              + " ".join(f"{g}:{n[g]}" for g in sorted(n)), flush=True)

        for arm, members in ARMS.items():
            run_class(arm, orf, collect(seqs, by_len, lambda i: groups[i] in members),
                      seqs, rng, rows)

        run_class("KG4 only", orf,
                  collect(seqs, by_len, lambda i: groups[i] == "KG4"),
                  seqs, rng, rows)
        run_class("REC only", orf,
                  collect(seqs, by_len, lambda i: groups[i] == "REC"),
                  seqs, rng, rows)
        run_class("KG4 x REC cross", orf,
                  collect_cross(by_len, lambda i: groups[i] == "KG4",
                                lambda i: groups[i] == "REC"),
                  seqs, rng, rows)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "dnds_decomposition.tsv", sep="\t", index=False)

    piv = out.pivot(index="orf", columns="comparison", values="dNdS")
    cols = list(ARMS) + ["KG4 only", "REC only", "KG4 x REC cross"]
    piv = piv.reindex(columns=[c for c in cols if c in piv.columns])
    piv = piv.reindex([o for o in ORF_ORDER if o in piv.index])
    print("\n=== dN/dS: arm level, then the KG4 + REC arm decomposed ===")
    print(piv.to_string())

    c4 = {r["comparison"]: r for r in rows if r["orf"] == "c4"}
    verdict = None
    if all(k in c4 for k in ("KG4+REC", "KG4 only", "REC only", "KG4 x REC cross")):
        arm = c4["KG4+REC"]["dNdS"]
        within = [c4["KG4 only"]["dNdS"], c4["REC only"]["dNdS"]]
        cross = c4["KG4 x REC cross"]["dNdS"]
        if None not in within and cross is not None and arm is not None:
            verdict = ("cross-driven" if cross > arm >= max(within)
                       else "within-lineage signal present")
    (OUT_DIR / "dnds_decomposition_summary.json").write_text(json.dumps({
        "method": ("Nei-Gojobori NG86 with Jukes-Cantor correction (Biopython "
                   "cal_dn_ds); degenerate pairs dropped; 95% interval by "
                   "bootstrap over pairs, 500 replicates, seed 42"),
        "max_pairs_per_class": MAX_PAIRS,
        "caveat": ("KG4 and REC carry a replication module of non-TYLCV origin "
                   "that spans the whole of C4 (Section 3.10). Pairs drawn "
                   "across the two lineages therefore mix evolutionary "
                   "histories, which inflates dN/dS independently of selection."),
        "c4_verdict": verdict,
        "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"\nC4 verdict: {verdict}")
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
