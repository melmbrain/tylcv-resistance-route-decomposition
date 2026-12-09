"""Standard population-genetics summary per ORF and per lineage.

Every comparable begomovirus diversity paper reports the same panel - segregating
sites, nucleotide diversity, haplotype diversity and a neutrality test - and this
project has none of it. Reviewers of an in-silico-only manuscript will expect the
table before they accept anything downstream of it.

Reported per ORF x group:
  n     sequences
  S     segregating sites
  h/Hd  haplotypes and haplotype diversity
  pi    nucleotide diversity, mean pairwise difference per site
  thetaW Watterson estimator from S
  D     Tajima's D

Tajima's D contrasts two estimators of the same quantity: pi weights intermediate
frequency variants, thetaW counts variants regardless of frequency. Negative D
points to an excess of rare variants (purifying selection or expansion), positive D
to balanced frequencies (structure or balancing selection). It is implemented here
rather than taken from DnaSP so the whole pipeline stays reproducible from the repo.

Usage:
    python scripts/run_population_genetics_panel.py
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CDS_DIR = PROJECT_ROOT / "results" / "orf_cds_phylogenetic_support" / "cds_fasta"
OUT_DIR = PROJECT_ROOT / "results" / "population_genetics_2026-08"

WILD_SIDE = {"KG1", "KG2", "KG3"}
VALID = set("ACGT")


def load(path: Path):
    groups, seqs = [], []
    for rec in SeqIO.parse(path, "fasta"):
        groups.append(rec.id.split("|")[0])
        seqs.append(str(rec.seq).upper())
    return groups, seqs


def harmonic(n: int, power: int = 1) -> float:
    return sum(1.0 / (i ** power) for i in range(1, n))


def tajimas_d(n: int, S: int, pi_total: float) -> float | None:
    """Tajima's D from the number of segregating sites and mean pairwise differences.

    `pi_total` is per-sequence, not per-site: both estimators have to be on the same
    scale for the difference to mean anything.
    """
    if n < 4 or S == 0:
        return None
    a1, a2 = harmonic(n), harmonic(n, 2)
    b1 = (n + 1) / (3 * (n - 1))
    b2 = 2 * (n * n + n + 3) / (9 * n * (n - 1))
    c1 = b1 - 1 / a1
    c2 = b2 - (n + 2) / (a1 * n) + a2 / (a1 ** 2)
    e1, e2 = c1 / a1, c2 / (a1 ** 2 + a2)
    var = e1 * S + e2 * S * (S - 1)
    if var <= 0:
        return None
    return (pi_total - S / a1) / math.sqrt(var)


def stats_for(seqs: list[str]) -> dict:
    n = len(seqs)
    if n < 2:
        return {"n": n, "S": None, "h": None, "Hd": None, "pi": None,
                "thetaW": None, "tajimaD": None, "sites_used": 0}

    arr = np.array([list(s) for s in seqs])
    # only columns where every sequence has an unambiguous base contribute
    usable = np.array([set(col) <= VALID for col in arr.T])
    sub = arr[:, usable]
    L = sub.shape[1]
    if L == 0:
        return {"n": n, "S": None, "h": None, "Hd": None, "pi": None,
                "thetaW": None, "tajimaD": None, "sites_used": 0}

    S = int(sum(len(set(col)) > 1 for col in sub.T))

    haps = Counter("".join(row) for row in sub)
    h = len(haps)
    Hd = (n / (n - 1)) * (1 - sum((c / n) ** 2 for c in haps.values())) if n > 1 else 0.0

    diffs = []
    for i in range(n):
        for j in range(i + 1, n):
            diffs.append(int((sub[i] != sub[j]).sum()))
    pi_total = float(np.mean(diffs)) if diffs else 0.0

    a1 = harmonic(n)
    return {
        "n": n,
        "sites_used": L,
        "S": S,
        "h": h,
        "Hd": round(Hd, 4),
        "pi": round(pi_total / L, 5),
        "thetaW": round((S / a1) / L, 5) if a1 > 0 else None,
        "tajimaD": (round(tajimas_d(n, S, pi_total), 4)
                    if tajimas_d(n, S, pi_total) is not None else None),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for path in sorted(CDS_DIR.glob("*.fasta")):
        orf = path.stem.replace("_cds", "")
        groups, seqs = load(path)

        # pairwise comparisons need a common length; use the modal class
        lens = Counter(len(s) for s in seqs)
        modal = lens.most_common(1)[0][0]
        idx = [i for i, s in enumerate(seqs) if len(s) == modal]
        note = "" if len(lens) == 1 else f"modal length {modal} of {dict(lens)}"

        panels = {"ALL": idx}
        for g in sorted(set(groups)):
            panels[g] = [i for i in idx if groups[i] == g]
        panels["wild_side"] = [i for i in idx if groups[i] in WILD_SIDE]
        panels["escape_side"] = [i for i in idx if groups[i] not in WILD_SIDE]

        for name, members in panels.items():
            if len(members) < 2:
                continue
            st = stats_for([seqs[i] for i in members])
            rows.append({"orf": orf, "panel": name, "length_note": note, **st})

        shown = {k: v for k, v in panels.items() if k in ("ALL", "wild_side", "escape_side")}
        print(f"[{orf}] modal={modal} " + "  ".join(f"{k}={len(v)}" for k, v in shown.items()),
              flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "population_genetics_panel.tsv", sep="\t", index=False)
    (OUT_DIR / "summary.json").write_text(
        json.dumps({"wild_side": sorted(WILD_SIDE), "rows": rows}, indent=2),
        encoding="utf-8")

    print("\n=== whole-panel statistics per ORF ===")
    print(out[out["panel"] == "ALL"][
        ["orf", "n", "sites_used", "S", "h", "Hd", "pi", "thetaW", "tajimaD"]
    ].to_string(index=False))

    print("\n=== nucleotide diversity by side ===")
    print(out[out["panel"].isin(["wild_side", "escape_side"])]
          .pivot(index="orf", columns="panel", values="pi").to_string())

    print("\n=== Tajima's D by side ===")
    print(out[out["panel"].isin(["wild_side", "escape_side"])]
          .pivot(index="orf", columns="panel", values="tajimaD").to_string())

    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
