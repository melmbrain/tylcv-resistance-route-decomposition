"""Where do the KG lineages sit among known TYLCV strains?

The manuscript describes KG1-KG6/REC entirely in its own terms. Published work on
Korean TYLCV already placed local isolates against the recognised strains - three
clades, clustering with Japanese and Chinese isolates - so a reviewer will ask how
the KG groups relate to TYLCV-IL, the Mild strain and their neighbours. Nothing in
the project answers that, although the 1691-genome library needed to answer it has
been sitting there since March.

Each KG group is reduced to a consensus genome and compared against reference
isolates drawn from the library in two ways: by the strain named in the organism
field, and by country of collection. Identity is computed on origin-anchored,
reference-projected genomes, the same coordinate treatment used elsewhere.

Usage:
    python scripts/run_global_strain_placement.py [max_refs_per_class]
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_rec_recombination_test as base

GLOBAL_DIR = PROJECT_ROOT.parent / "02_RdRp_TYLCV_Project_Global" / "data" / "raw_global_1691"
GLOBAL_FASTA = GLOBAL_DIR / "TYLCV_sequence_1691.fasta"
META = PROJECT_ROOT / "results" / "ncbi_1691_metadata_library_2026-03-29" / "accession_metadata.tsv"
OUT_DIR = PROJECT_ROOT / "results" / "global_strain_placement_2026-08"

# strain labels as they appear in the organism field
STRAIN_PATTERNS = {
    "TYLCV-IL": r"virus\s*-?\s*Il\b|virus-IL\b",
    "TYLCV-Mild": r"[Mm]ild",
    "TYLCV-Oman": r"Oman",
    "TYLCV-Iran": r"Iran|Jiroft",
    "TYLCV-KISR": r"KISR",
}
COUNTRIES = ["Japan", "China", "Israel", "Spain", "Italy", "Iran", "Oman",
             "Saudi Arabia", "Kuwait", "USA", "Mexico", "Australia", "India"]
MAX_PER_CLASS = 6
SEED = 42


def load_panel_consensus() -> dict[str, str]:
    groups, ids, raw = base.load_genomes()
    rotated, keep = [], []
    for g, s in zip(groups, raw):
        r = base.rotate_to_origin(s)
        if r is not None:
            rotated.append(r)
            keep.append(g)
    modal = Counter(len(s) for s in rotated).most_common(1)[0][0]
    ref = next(s for s, g in zip(rotated, keep) if g == "KG1" and len(s) == modal)
    mat = base.project_to_reference(ref, rotated)
    garr = np.array(keep)
    out = {}
    for g in sorted(set(keep)):
        out[g] = "".join(base.consensus(mat[garr == g]))
    return out, ref


def pick_references(max_per_class: int) -> dict[str, list[str]]:
    meta = pd.read_csv(META, sep="\t", dtype=str).fillna("")
    rng = np.random.default_rng(SEED)
    picks: dict[str, list[str]] = {}

    for label, pat in STRAIN_PATTERNS.items():
        hit = meta[meta["organism"].str.contains(pat, regex=True, na=False)]
        if len(hit):
            take = hit["accession"].tolist()
            picks[label] = list(rng.choice(take, size=min(max_per_class, len(take)),
                                           replace=False))

    for country in COUNTRIES:
        hit = meta[meta["geo_loc_name"].str.contains(country, case=False, na=False)]
        if len(hit) >= 2:
            take = hit["accession"].tolist()
            picks[f"geo:{country}"] = list(rng.choice(take, size=min(max_per_class, len(take)),
                                                      replace=False))
    return picks


def main() -> None:
    max_per_class = int(sys.argv[1]) if len(sys.argv) > 1 else MAX_PER_CLASS
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("building KG group consensus genomes ...", flush=True)
    kg_cons, ref = load_panel_consensus()
    for g, s in kg_cons.items():
        print(f"  {g}: {len(s)} nt")

    picks = pick_references(max_per_class)
    wanted = {a for v in picks.values() for a in v}
    print(f"\nreference classes: {len(picks)}   accessions wanted: {len(wanted)}")

    seqs = {}
    for rec in SeqIO.parse(GLOBAL_FASTA, "fasta"):
        acc = rec.id.split()[0]
        acc = acc if acc in wanted else next((w for w in wanted if w in rec.id), None)
        if acc and acc not in seqs:
            seqs[acc] = str(rec.seq).upper().replace("U", "T")
    print(f"reference genomes found in the library: {len(seqs)}/{len(wanted)}")

    rot = {}
    for acc, s in seqs.items():
        r = base.rotate_to_origin(s)
        if r is not None:
            rot[acc] = r
    print(f"rotated onto the origin motif: {len(rot)}")

    accs = sorted(rot)
    proj = base.project_to_reference(ref, [rot[a] for a in accs])
    ref_mat = {a: "".join(row) for a, row in zip(accs, proj)}

    acc_to_class = {}
    for label, members in picks.items():
        for a in members:
            acc_to_class.setdefault(a, []).append(label)

    rows = []
    for g, cons in kg_cons.items():
        c = np.array(list(cons))
        for a in accs:
            r = np.array(list(ref_mat[a]))
            n = min(len(c), len(r))
            usable = np.isin(c[:n], list("ACGT")) & np.isin(r[:n], list("ACGT"))
            if usable.sum() < 500:
                continue
            ident = float((c[:n][usable] == r[:n][usable]).mean())
            rows.append({"kg_group": g, "reference": a,
                         "classes": ";".join(acc_to_class.get(a, [])),
                         "sites": int(usable.sum()), "identity": round(ident, 4)})

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "kg_vs_reference_identity.tsv", sep="\t", index=False)

    print("\n=== nearest reference per KG group ===")
    for g, sub in out.groupby("kg_group"):
        top = sub.nlargest(3, "identity")
        print(f"  {g}:")
        for r in top.itertuples():
            print(f"      {r.identity:.4f}  {r.reference}  [{r.classes}]")

    print("\n=== mean identity to each reference class ===")
    exploded = out.assign(cls=out["classes"].str.split(";")).explode("cls")
    exploded = exploded[exploded["cls"].astype(bool)]
    piv = exploded.pivot_table(index="kg_group", columns="cls",
                               values="identity", aggfunc="mean").round(4)
    print(piv.to_string())
    piv.to_csv(OUT_DIR / "kg_vs_class_identity.tsv", sep="\t")

    (OUT_DIR / "summary.json").write_text(json.dumps({
        "reference_classes": {k: v for k, v in picks.items()},
        "n_references_used": len(accs),
        "kg_groups": sorted(kg_cons),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
