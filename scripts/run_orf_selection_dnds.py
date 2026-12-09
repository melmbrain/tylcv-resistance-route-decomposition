"""Selection pressure per ORF, within and between the two escape supergroups.

Everything else in this project measures how well sequence differences predict the
route label. That is a discriminative question and it inherits the p >> n problem:
with 1,583 features over ~200 isolates, high accuracy does not tell you which part
of the genome is doing evolutionary work.

dN/dS asks a different question that does not depend on any classifier - are the
substitutions separating these lineages changing protein sequence more than chance
would allow? The route claim predicts an asymmetry: C4 should look adaptively
changed on the KG4/5/REC side, while ORFs that do not carry the split (V2 above
all, which sits at chance in the nearest-neighbour test) should not.

Three comparisons per ORF:
  within_wild     KG1/KG2/KG3 pairs
  within_escape   KG4/KG5/KG6/REC pairs
  between         cross-supergroup pairs

Counts use Nei-Gojobori with the Jukes-Cantor correction, as implemented in
Biopython. Pairs whose synonymous or non-synonymous count is degenerate are
dropped rather than clamped, and the number kept is reported so a ratio resting on
a handful of pairs is visible as such.

Usage:
    python scripts/run_orf_selection_dnds.py [max_pairs_per_class]
"""

from __future__ import annotations

import collections
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import BiopythonExperimentalWarning, SeqIO
from Bio.Seq import Seq

warnings.simplefilter("ignore", BiopythonExperimentalWarning)
from Bio.codonalign.codonseq import CodonSeq, cal_dn_ds  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CDS_DIR = PROJECT_ROOT / "results" / "orf_cds_phylogenetic_support" / "cds_fasta"
OUT_DIR = PROJECT_ROOT / "results" / "orf_selection_dnds_2026-08"

WILD_SIDE = {"KG1", "KG2", "KG3"}
SEED = 42
MAX_PAIRS = 400


def load_orf(path: Path):
    groups, ids, seqs = [], [], []
    for rec in SeqIO.parse(path, "fasta"):
        parts = rec.id.split("|")
        groups.append(parts[0])
        ids.append(parts[1] if len(parts) > 1 else rec.id)
        seqs.append(str(rec.seq).upper())
    return groups, ids, seqs


STOPS = {"TAA", "TAG", "TGA"}
PURE = set("ACGT")


def usable(seq: str) -> bool:
    return len(seq) % 3 == 0


def clean_pair(a: str, b: str) -> tuple[str, str] | None:
    """Codon-filter a pair so NG86 can be computed on it.

    `cal_dn_ds` raises on anything that is not a plain sense codon, and these CDS
    carry both a terminal stop and IUPAC ambiguity codes (Y, R and friends), which
    is why every ORF except C4 initially returned zero usable pairs. Drop any codon
    position where either sequence is a stop or contains an ambiguous base - both
    sequences lose the same positions, so they stay aligned.
    """
    ca = [a[i:i + 3] for i in range(0, len(a) - len(a) % 3, 3)]
    cb = [b[i:i + 3] for i in range(0, len(b) - len(b) % 3, 3)]
    n = min(len(ca), len(cb))
    keep_a, keep_b = [], []
    for i in range(n):
        x, y = ca[i], cb[i]
        if x in STOPS or y in STOPS:
            continue
        if not (set(x) <= PURE and set(y) <= PURE):
            continue
        keep_a.append(x)
        keep_b.append(y)
    if len(keep_a) < 10:
        return None
    return "".join(keep_a), "".join(keep_b)


def pair_dn_ds(a: str, b: str):
    """Nei-Gojobori dN and dS for one pair, or None when undefined."""
    cleaned = clean_pair(a, b)
    if cleaned is None:
        return None
    try:
        dn, ds = cal_dn_ds(CodonSeq(cleaned[0]), CodonSeq(cleaned[1]), method="NG86")
    except Exception:
        return None
    if dn is None or ds is None:
        return None
    if not np.isfinite(dn) or not np.isfinite(ds):
        return None
    return float(dn), float(ds)


def _ratio(dn: np.ndarray, ds: np.ndarray) -> float | None:
    nz = ds > 0
    if not nz.any() or ds[nz].sum() <= 0:
        return None
    return float(dn[nz].sum() / ds[nz].sum())


def summarise(pairs: list[tuple[float, float]], n_boot: int = 500) -> dict:
    if not pairs:
        return {"n_pairs": 0, "dN": None, "dS": None, "dNdS": None,
                "dNdS_ci_lo": None, "dNdS_ci_hi": None, "n_ds_zero": 0,
                "above_one": None}
    dn = np.array([p[0] for p in pairs])
    ds = np.array([p[1] for p in pairs])
    ratio = _ratio(dn, ds)

    # Resample pairs to bracket the ratio. Without an interval a value like 1.30
    # cannot be told apart from 0.95, and the whole point of this analysis is
    # whether C4 sits above the neutral line while the other ORFs sit well below it.
    boot = []
    rng = np.random.default_rng(SEED)
    for _ in range(n_boot):
        idx = rng.integers(0, len(dn), size=len(dn))
        r = _ratio(dn[idx], ds[idx])
        if r is not None:
            boot.append(r)
    boot = np.asarray(boot)

    return {
        "n_pairs": len(pairs),
        "dN": round(float(dn.mean()), 5),
        "dS": round(float(ds.mean()), 5),
        "dNdS": round(ratio, 4) if ratio is not None else None,
        "dNdS_ci_lo": round(float(np.percentile(boot, 2.5)), 4) if boot.size else None,
        "dNdS_ci_hi": round(float(np.percentile(boot, 97.5)), 4) if boot.size else None,
        "n_ds_zero": int((ds <= 0).sum()),
        "above_one": round(float((boot > 1.0).mean()), 3) if boot.size else None,
    }


def main() -> None:
    global MAX_PAIRS
    if len(sys.argv) > 1:
        MAX_PAIRS = int(sys.argv[1])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    rows = []

    for path in sorted(CDS_DIR.glob("*.fasta")):
        orf = path.stem.replace("_cds", "")
        groups, ids, seqs = load_orf(path)

        keep = [i for i, s in enumerate(seqs) if usable(s)]
        dropped = len(seqs) - len(keep)
        # NG86 needs the two sequences codon-aligned, so pairs are formed inside a
        # length class. C1/REP splits cleanly by length - 1071 is the whole wild side
        # and 1077 the whole escape side - so restricting to the modal class alone
        # would have left it with no within_wild comparison at all. Pool the classes
        # instead and let each comparison collect whatever pairs it can.
        by_len = collections.defaultdict(list)
        for i in keep:
            by_len[len(seqs[i])].append(i)
        modal_len = max(by_len, key=lambda k: len(by_len[k]))
        side = {i: ("wild" if groups[i] in WILD_SIDE else "escape") for i in keep}

        classes = {"within_wild": [], "within_escape": [], "between": []}
        for idx in by_len.values():
            for k, a in enumerate(idx):
                for b in idx[k + 1:]:
                    if side[a] == side[b] == "wild":
                        classes["within_wild"].append((a, b))
                    elif side[a] == side[b] == "escape":
                        classes["within_escape"].append((a, b))
                    else:
                        classes["between"].append((a, b))

        len_note = ", ".join(
            f"{L}:{len(v)}" for L, v in sorted(by_len.items(), key=lambda kv: -len(kv[1]))
        )
        print(f"\n[{orf}] usable={len(keep)}/{len(seqs)} dropped={dropped} "
              f"length classes [{len_note}]  "
              f"(wild={sum(v == 'wild' for v in side.values())}, "
              f"escape={sum(v == 'escape' for v in side.values())})", flush=True)

        for cls, pairs in classes.items():
            if not pairs:
                print(f"  {cls:14s} no pairs at the modal length", flush=True)
                rows.append({"orf": orf, "comparison": cls, "modal_len": modal_len,
                             **summarise([])})
                continue
            sample = pairs if len(pairs) <= MAX_PAIRS else rng.sample(pairs, MAX_PAIRS)
            vals = [v for v in (pair_dn_ds(seqs[a], seqs[b]) for a, b in sample) if v]
            s = summarise(vals)
            rows.append({"orf": orf, "comparison": cls, "modal_len": modal_len,
                         "n_pairs_available": len(pairs), **s})
            ratio = f"{s['dNdS']:.3f}" if s["dNdS"] is not None else "n/a"
            print(f"  {cls:14s} pairs={s['n_pairs']:4d}/{len(pairs):6d}  "
                  f"dN={s['dN']}  dS={s['dS']}  dN/dS={ratio}  "
                  f"(dS=0 in {s['n_ds_zero']})", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "orf_dnds_summary.tsv", sep="\t", index=False)
    (OUT_DIR / "summary.json").write_text(
        json.dumps({"max_pairs_per_class": MAX_PAIRS, "method": "NG86",
                    "wild_side": sorted(WILD_SIDE), "rows": rows},
                   indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== dN/dS by ORF and comparison ===")
    piv = out.pivot(index="orf", columns="comparison", values="dNdS")
    print(piv.to_string())
    print("\n=== dN (mean) ===")
    print(out.pivot(index="orf", columns="comparison", values="dN").to_string())
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
