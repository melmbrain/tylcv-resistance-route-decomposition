"""Functional elements of the intergenic region, compared across lineages.

The manuscript reads KG3 as an IR/V1 noncoding route, but the supporting evidence
is classifier attribution, and the budget-matched sufficiency test could not confirm
it: genome-wide k-mer composition alone reaches AUC 0.95 on KG3-vs-wild, so lineage
identity leaks into any region you look at and no region can be singled out that way.

A regulatory claim about a noncoding region should not be asked of a classifier in
the first place. The geminivirus IR has named, functional parts, and the question is
whether they differ in KG3:

  hairpin   inverted repeat around the conserved nonanucleotide TAATATTAC; the
            stem-loop is indispensable for replication
  iterons   5-6 nt repeats that Rep binds, usually 3-4 copies with at least one in
            reverse orientation; their sequence sets replication specificity
  TATA      core promoter element
  CLE       conserved late element in the CP promoter

Each element is measured per isolate and compared between groups, so a KG3-specific
change shows up as a difference in an element with a known role rather than as
feature weight in a model.

Usage:
    python scripts/run_ir_functional_elements.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WINDOWS_TSV = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "window_sequences.tsv"
OUT_DIR = PROJECT_ROOT / "results" / "ir_functional_elements_2026-08"

NONA = "TAATATTAC"
TATA_PATTERNS = ["TATATAA", "TATAAAT", "TATAAA", "TATATA"]
CLE = "GTGGTCCC"          # conserved late element core, CP promoter
COMP = str.maketrans("ACGT", "TGCA")


def rc(s: str) -> str:
    return s.translate(COMP)[::-1]


def find_hairpin(seq: str) -> dict:
    """Stem length and composition of the inverted repeat flanking the nonanucleotide."""
    i = seq.find(NONA)
    if i < 0:
        return {"nona_found": False, "nona_pos": -1, "stem_len": None,
                "stem_gc": None, "loop_len": None}

    # The nonanucleotide sits inside the loop, and the loop is not centred on it. In
    # TYLCV the stem resumes three bases after the nonanucleotide on one side and one
    # base on the other, e.g.
    #     ...GCGGCCATCC | GTA TAATATTAC C | GGATGGCCGC...
    # so both a zero-padding walk and a symmetric one fail on the first comparison
    # and report no stem at all. Scan the two flanks independently.
    best = {"stem_len": 0, "stem_gc": None, "loop_len": None, "stem_seq": ""}
    for lpad in range(0, 9):
        for rpad in range(0, 9):
            left, right = i - lpad, i + len(NONA) + rpad
            if left < 1 or right >= len(seq):
                continue
            stem, l, r = 0, left, right
            while l - 1 >= 0 and r < len(seq):
                a, b = seq[l - 1], seq[r]
                if a not in "ACGT" or b not in "ACGT" or rc(a) != b:
                    break
                stem += 1
                l -= 1
                r += 1
            if stem > best["stem_len"]:
                stem_seq = seq[l:left]
                gc = ((stem_seq.count("G") + stem_seq.count("C")) / len(stem_seq)
                      ) if stem_seq else None
                best = {"stem_len": stem,
                        "stem_gc": round(gc, 4) if gc is not None else None,
                        "loop_len": len(NONA) + lpad + rpad,
                        "stem_seq": stem_seq}

    return {"nona_found": True, "nona_pos": i, "stem_len": best["stem_len"],
            "stem_gc": best["stem_gc"], "loop_len": best["loop_len"],
            "stem_seq": best["stem_seq"]}


def find_iterons(seq: str, k: int = 6, min_copies: int = 2) -> dict:
    """Best repeated k-mer in the IR, counting reverse-complement copies.

    Rep binds short direct repeats with at least one usually inverted, so both
    orientations are counted and the antisense copy is reported separately.
    """
    if len(seq) < k * 2:
        return {"iteron": None, "iteron_copies": 0, "iteron_antisense": 0}
    counts = Counter(seq[i:i + k] for i in range(len(seq) - k + 1)
                     if set(seq[i:i + k]) <= set("ACGT"))
    best, best_score = None, 0
    for kmer, n in counts.items():
        anti = counts.get(rc(kmer), 0) if rc(kmer) != kmer else 0
        score = n + anti
        if n >= min_copies and score > best_score:
            best, best_score = kmer, score
    if best is None:
        return {"iteron": None, "iteron_copies": 0, "iteron_antisense": 0}
    return {"iteron": best, "iteron_copies": counts[best],
            "iteron_antisense": counts.get(rc(best), 0) if rc(best) != best else 0}


def count_motifs(seq: str) -> dict:
    tata = sum(len(re.findall(f"(?={p})", seq)) for p in TATA_PATTERNS)
    return {"tata_hits": tata, "cle_present": int(CLE in seq or rc(CLE) in seq)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(WINDOWS_TSV, sep="\t")

    rows = []
    for r in df.itertuples():
        seq = str(r.win_ir_full_sequence).upper()
        rows.append({
            "group": r.group, "record_id": r.record_id, "ir_len": len(seq),
            "ir_gc": round((seq.count("G") + seq.count("C")) / max(len(seq), 1), 4),
            **find_hairpin(seq), **find_iterons(seq), **count_motifs(seq),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "ir_elements_per_isolate.tsv", sep="\t", index=False)

    print(f"isolates: {len(out)}   nonanucleotide found: {int(out['nona_found'].sum())}")

    print("\n=== IR elements by group ===")
    num = out.groupby("group").agg(
        n=("record_id", "size"),
        ir_len=("ir_len", "mean"),
        ir_gc=("ir_gc", "mean"),
        stem_len=("stem_len", "mean"),
        stem_gc=("stem_gc", "mean"),
        tata=("tata_hits", "mean"),
        cle=("cle_present", "mean"),
        iteron_copies=("iteron_copies", "mean"),
        iteron_antisense=("iteron_antisense", "mean"),
    ).round(3)
    print(num.to_string())
    num.to_csv(OUT_DIR / "ir_elements_by_group.tsv", sep="\t")

    print("\n=== dominant iteron per group ===")
    it_rows = []
    for g, sub in out.groupby("group"):
        c = Counter(sub["iteron"].dropna())
        if not c:
            continue
        top, n = c.most_common(1)[0]
        it_rows.append({"group": g, "n": len(sub), "top_iteron": top,
                        "isolates_sharing": n, "fraction": round(n / len(sub), 3),
                        "distinct_iterons": len(c)})
        print(f"  {g:5s} n={len(sub):3d}  top={top}  shared by {n}/{len(sub)} "
              f"({n/len(sub):.0%})  distinct={len(c)}")
    pd.DataFrame(it_rows).to_csv(OUT_DIR / "ir_iteron_by_group.tsv", sep="\t", index=False)

    # Comparing KG3 against every other group mixes two questions. TATA counts run
    # 1.0 in KG1, KG2 and KG3 but 2-3 in KG4/KG5/KG6/REC, so "KG3 vs everything"
    # mostly measures the supergroup split and reports it as a KG3 trait. Ask both
    # questions separately: KG3 against its own wild-like arm, and the two arms
    # against each other.
    from scipy import stats
    ELEMENTS = ("ir_len", "ir_gc", "stem_len", "stem_gc", "tata_hits",
                "iteron_copies", "iteron_antisense")
    WILD = ["KG1", "KG2"]

    contrasts = {
        "KG3_vs_wild_arm": (out[out["group"] == "KG3"], out[out["group"].isin(WILD)]),
        "wild_arm_vs_escape_arm": (out[out["group"].isin(WILD)],
                                   out[~out["group"].isin(WILD + ["KG3"])]),
    }

    tests = []
    for label, (a_df, b_df) in contrasts.items():
        print(f"\n=== {label} ===")
        for col in ELEMENTS:
            a = pd.to_numeric(a_df[col], errors="coerce").dropna()
            b = pd.to_numeric(b_df[col], errors="coerce").dropna()
            if len(a) < 3 or len(b) < 3 or (a.nunique() == 1 and b.nunique() == 1
                                            and a.iloc[0] == b.iloc[0]):
                continue
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            tests.append({"contrast": label, "element": col,
                          "group_a_mean": round(float(a.mean()), 4),
                          "group_b_mean": round(float(b.mean()), 4),
                          "p": float(p)})
            flag = "  <-- differs" if p < 0.05 else ""
            print(f"  {col:18s} a={a.mean():8.4f}  b={b.mean():8.4f}  p={p:.4g}{flag}")
    pd.DataFrame(tests).to_csv(OUT_DIR / "ir_element_contrasts.tsv", sep="\t", index=False)

    (OUT_DIR / "summary.json").write_text(json.dumps({
        "nonanucleotide": NONA, "tata_patterns": TATA_PATTERNS, "cle": CLE,
        "n_isolates": len(out), "tests": tests,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
