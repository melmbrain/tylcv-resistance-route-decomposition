"""Codon usage bias per ORF and lineage: ENC, GC3s, RSCU, and the standard plots.

dN/dS says whether amino acid changes outpace silent ones. It does not say whether
the silent sites themselves are shaped by selection or simply follow the mutational
bias of the genome. Plant-virus papers separate those two with the same small suite:

  ENC          effective number of codons, 20 (maximum bias) to 61 (none)
  GC3s         GC at synonymous third positions - the mutational-pressure axis
  ENC-plot     ENC against GC3s versus the curve expected under mutation alone;
               points falling below the curve need selection to explain them
  neutrality   GC12 against GC3; a slope near 1 means mutation dominates, a flat
               slope means selection does
  PR2          A3/(A3+T3) against G3/(G3+C3); the centre is where the two strands
               are used symmetrically, and departure from it indicates bias

Run per ORF and per lineage arm so the C4 result from the dN/dS analysis can be read
against the background the rest of the genome sets.

Usage:
    python scripts/run_codon_usage_bias.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Data.CodonTable import unambiguous_dna_by_id

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CDS_DIR = PROJECT_ROOT / "results" / "orf_cds_phylogenetic_support" / "cds_fasta"
OUT_DIR = PROJECT_ROOT / "results" / "codon_usage_2026-08"

WILD_SIDE = {"KG1", "KG2", "KG3"}
TABLE = unambiguous_dna_by_id[1]
STOPS = set(TABLE.stop_codons)

AA_CODONS: dict[str, list[str]] = defaultdict(list)
for codon, aa in TABLE.forward_table.items():
    AA_CODONS[aa].append(codon)
# ENC counts only amino acids with a choice to make
DEGENERACY = defaultdict(list)
for aa, codons in AA_CODONS.items():
    DEGENERACY[len(codons)].append(aa)


def codons_of(seq: str) -> list[str]:
    return [seq[i:i + 3] for i in range(0, len(seq) - len(seq) % 3, 3)]


def sense_codons(seq: str) -> list[str]:
    return [c for c in codons_of(seq)
            if set(c) <= set("ACGT") and c not in STOPS]


def enc(counts: Counter) -> float | None:
    """Wright's effective number of codons, computed over synonymous families."""
    total_by_class: dict[int, list[float]] = defaultdict(list)
    for aa, codons in AA_CODONS.items():
        n = sum(counts[c] for c in codons)
        if n <= 1:
            continue
        p2 = sum((counts[c] / n) ** 2 for c in codons)
        f = (n * p2 - 1) / (n - 1)
        if f > 0:
            total_by_class[len(codons)].append(f)
    if not total_by_class:
        return None
    val = 2.0  # Met and Trp have no synonyms
    for k in (2, 3, 4, 6):
        fs = total_by_class.get(k)
        if fs:
            val += len(DEGENERACY[k]) / np.mean(fs) if np.mean(fs) > 0 else 0
    return round(float(min(val, 61.0)), 3)


def rscu(counts: Counter) -> dict[str, float]:
    out = {}
    for aa, codons in AA_CODONS.items():
        n = sum(counts[c] for c in codons)
        if n == 0:
            continue
        for c in codons:
            out[c] = round(counts[c] * len(codons) / n, 4)
    return out


def base_stats(cods: list[str]) -> dict:
    if not cods:
        return {}
    p1 = "".join(c[0] for c in cods)
    p2 = "".join(c[1] for c in cods)
    p3 = "".join(c[2] for c in cods)

    def gc(s):
        return (s.count("G") + s.count("C")) / len(s) if s else np.nan

    a3, t3 = p3.count("A"), p3.count("T")
    g3, c3 = p3.count("G"), p3.count("C")
    return {
        "n_codons": len(cods),
        "GC": round(gc(p1 + p2 + p3), 4),
        "GC1": round(gc(p1), 4),
        "GC2": round(gc(p2), 4),
        "GC3": round(gc(p3), 4),
        "GC12": round((gc(p1) + gc(p2)) / 2, 4),
        "PR2_AT": round(a3 / (a3 + t3), 4) if (a3 + t3) else np.nan,
        "PR2_GC": round(g3 / (g3 + c3), 4) if (g3 + c3) else np.nan,
    }


def expected_enc(gc3: float) -> float:
    """ENC expected from GC3 alone, i.e. mutational pressure with no selection."""
    s = gc3
    if s <= 0 or s >= 1:
        return np.nan
    return round(2 + s + 29 / (s ** 2 + (1 - s) ** 2), 3)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, rscu_rows = [], []

    for path in sorted(CDS_DIR.glob("*.fasta")):
        orf = path.stem.replace("_cds", "")
        groups, seqs = [], []
        for rec in SeqIO.parse(path, "fasta"):
            groups.append(rec.id.split("|")[0])
            seqs.append(str(rec.seq).upper())

        panels = {"ALL": list(range(len(seqs)))}
        panels["wild_side"] = [i for i, g in enumerate(groups) if g in WILD_SIDE]
        panels["escape_side"] = [i for i, g in enumerate(groups) if g not in WILD_SIDE]
        for g in sorted(set(groups)):
            panels[g] = [i for i, gg in enumerate(groups) if gg == g]

        for name, members in panels.items():
            if not members:
                continue
            cods = [c for i in members for c in sense_codons(seqs[i])]
            if len(cods) < 50:
                continue
            counts = Counter(cods)
            bs = base_stats(cods)
            e = enc(counts)
            exp = expected_enc(bs["GC3"]) if bs.get("GC3") is not None else np.nan
            rows.append({
                "orf": orf, "panel": name, "n_seqs": len(members),
                "ENC": e, "ENC_expected_from_GC3": exp,
                "ENC_minus_expected": (round(e - exp, 3)
                                       if e is not None and not np.isnan(exp) else None),
                **bs,
            })
            if name in ("wild_side", "escape_side"):
                for codon, val in rscu(counts).items():
                    rscu_rows.append({"orf": orf, "panel": name,
                                      "codon": codon, "aa": TABLE.forward_table[codon],
                                      "RSCU": val})

        print(f"[{orf}] panels={len(panels)}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "codon_usage_summary.tsv", sep="\t", index=False)
    pd.DataFrame(rscu_rows).to_csv(OUT_DIR / "rscu_by_side.tsv", sep="\t", index=False)

    print("\n=== whole-panel codon usage per ORF ===")
    print(out[out["panel"] == "ALL"][
        ["orf", "n_codons", "ENC", "GC", "GC3", "ENC_expected_from_GC3",
         "ENC_minus_expected", "PR2_AT", "PR2_GC"]].to_string(index=False))

    print("\n=== ENC by side ===")
    print(out[out["panel"].isin(["wild_side", "escape_side"])]
          .pivot(index="orf", columns="panel", values="ENC").to_string())

    print("\n=== ENC below the mutation-only expectation (negative = selection needed) ===")
    print(out[out["panel"].isin(["wild_side", "escape_side"])]
          .pivot(index="orf", columns="panel", values="ENC_minus_expected").to_string())

    (OUT_DIR / "summary.json").write_text(
        json.dumps({"wild_side": sorted(WILD_SIDE), "n_rows": len(rows)}, indent=2),
        encoding="utf-8")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
