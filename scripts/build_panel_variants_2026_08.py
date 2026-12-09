"""Build the 201-unique and 211-all panel variants from the pristine 194 dataset.

Replaces the 2026-06-04 `build_211_retraining_dataset.py`, which had three defects:

1. It read and wrote `results/kg_mechanism_model_v2/mechanism_dataset.tsv` in place,
   destroying the 194-row original and making the script non-idempotent.
2. It mapped `matched_current_record_id -> strain_publication` through a dict and
   filtered through a set. Eight panel records are matched by more than one 211
   accession, so ten accessions collapsed silently and the result was 201 rows
   while every downstream document claimed 211.
3. It left no record of which accessions were collapsed.

This script keeps the collapse (identical sequences in separate CV folds would leak)
but makes it explicit, and emits the un-collapsed 211 variant alongside it so the
thesis can report 201 in the main text and 211 as a sensitivity analysis.

The eighteen not-exact sequences are reused verbatim from the 2026-06-04 build
rather than re-featurised, so the 201 variant reproduces that run exactly.

Outputs land in `results/kg_mechanism_model_v2/panel_variants/`; nothing is
overwritten in place.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MECH_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2"
UPDATE_DIR = PROJECT_ROOT / "results" / "kg_211_update_2026-06-02"
BACKUP_DIR = MECH_DIR.parent / "_backup_pre_rerun_2026-08-12"
OUT_DIR = MECH_DIR / "panel_variants"

PRISTINE_194 = (
    PROJECT_ROOT
    / "release_assets"
    / "v1.0-submission"
    / "Core_Model_Inputs"
    / "mechanism_dataset.tsv"
)
BUILD_0604 = BACKUP_DIR / "mechanism_dataset_201_as_of_2026-06-04.tsv"
MANIFEST = UPDATE_DIR / "kg_211_update_publication_harmonized_manifest.tsv"

EXACT = "exact_sequence_match_current_panel"


def load_manifest() -> pd.DataFrame:
    # the workbook ships duplicate column labels (`year` twice); mangle them so
    # pandas keeps both instead of raising
    man = pd.read_csv(MANIFEST, sep="\t", dtype=str)
    man.columns = pd.io.common.dedup_names(man.columns, is_potential_multiindex=False)
    return man


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pristine = pd.read_csv(PRISTINE_194, sep="\t")
    built = pd.read_csv(BUILD_0604, sep="\t")
    man = load_manifest()

    print(f"pristine 194 dataset : {len(pristine)} rows")
    print(f"2026-06-04 build     : {len(built)} rows")
    print(f"211 manifest         : {len(man)} rows")

    exact = man[man["match_state"] == EXACT].copy()
    not_exact = man[man["match_state"] != EXACT].copy()
    print(f"  exact matches      : {len(exact)}")
    print(f"  not-exact          : {len(not_exact)}")

    # --- the eighteen new sequences, features reused from the 06-04 build -----
    new_accessions = set(not_exact["accession"])
    new_rows = built[built["record_id"].isin(new_accessions)].copy()
    missing = new_accessions - set(new_rows["record_id"])
    if missing:
        raise SystemExit(f"not-exact rows missing from 06-04 build: {sorted(missing)}")
    print(f"  reused new rows    : {len(new_rows)}")

    # --- relabel the new rows from the panel's own convention ----------------
    # The 06-04 script set `label_escape` from the manifest's Severe/Mild column.
    # That is a symptom-severity axis, not the resistance-breaking axis the panel
    # is labelled on: KG1/KG2 cannot infect Ty-resistant tomato (escape=0) while
    # KG3/KG4/KG5/REC can (escape=1). The two axes disagree for KG1 (Severe but
    # non-escape) and KG5 (Mild but escape), so two of the eighteen rows were
    # labelled backwards. Re-derive every label from the pristine panel instead.
    LABELS = ["label_escape", "label_symptomatic", "label_subtype_kg3"]
    convention = {}
    for col in LABELS:
        per_group = pristine.groupby("group")[col].agg(lambda s: s.mode().iat[0])
        convention[col] = per_group.to_dict()
        spread = pristine.groupby("group")[col].nunique()
        if (spread > 1).any():
            bad = spread[spread > 1].index.tolist()
            raise SystemExit(f"{col} is not constant within groups {bad}; cannot infer convention")

    print("\n  panel labelling convention (from the 194 panel):")
    for g in sorted(convention["label_escape"]):
        vals = {c: convention[c][g] for c in LABELS}
        print(f"    {g}: " + ", ".join(f"{k.replace('label_', '')}={v}" for k, v in vals.items()))

    changed = []
    for col in LABELS:
        want = new_rows["group"].map(convention[col])
        diff = new_rows[col] != want
        for rec, old_v, new_v in zip(new_rows.loc[diff, "record_id"], new_rows.loc[diff, col], want[diff]):
            changed.append((rec, col, old_v, new_v))
        new_rows[col] = want

    if changed:
        print(f"\n  ★ relabelled {len(changed)} value(s) on the new rows:")
        for rec, col, old_v, new_v in changed:
            grp = new_rows.loc[new_rows["record_id"] == rec, "group"].iat[0]
            print(f"    {rec} ({grp})  {col}: {old_v} -> {new_v}")
        pd.DataFrame(changed, columns=["record_id", "label", "old", "new"]).to_csv(
            OUT_DIR / "new_row_relabel_log.tsv", sep="\t", index=False
        )
    else:
        print("\n  new rows already matched the panel convention")

    # --- provenance check: does every matched record exist in the 194 panel? --
    panel_ids = set(pristine["record_id"])
    matched_ids = set(exact["matched_current_record_id"])
    orphan = matched_ids - panel_ids
    if orphan:
        raise SystemExit(f"manifest points at records absent from the 194 panel: {sorted(orphan)}")
    dropped = panel_ids - matched_ids
    print(f"  194 records not represented in the update: {sorted(dropped)}")

    # --- duplicate accounting ------------------------------------------------
    counts = exact.groupby("matched_current_record_id").size()
    dup_records = counts[counts > 1]
    collapsed = int((dup_records - 1).sum())
    print(f"\nunique matched records : {len(counts)}")
    print(f"records matched >1x    : {len(dup_records)}")
    print(f"accessions collapsed   : {collapsed}")

    dup_log = (
        exact[exact["matched_current_record_id"].isin(dup_records.index)]
        .loc[:, ["accession", "matched_current_record_id", "strain_publication", "matched_current_group"]]
        .sort_values(["matched_current_record_id", "accession"])
        .reset_index(drop=True)
    )
    dup_log.to_csv(OUT_DIR / "duplicate_accession_collapse_log.tsv", sep="\t", index=False)

    # --- variant A: 201 unique sequences ------------------------------------
    regroup = dict(zip(exact["matched_current_record_id"], exact["strain_publication"]))
    keep = pristine[pristine["record_id"].isin(matched_ids)].copy()
    keep["group"] = keep["record_id"].map(regroup)
    v201 = pd.concat([keep, new_rows], ignore_index=True).fillna(0.0)

    # --- variant B: all 211 accessions --------------------------------------
    by_record = pristine.set_index("record_id")
    expanded = []
    for row in exact.itertuples():
        src = by_record.loc[row.matched_current_record_id].copy()
        src["record_id"] = row.accession
        src["group"] = row.strain_publication
        expanded.append(src)
    v211 = pd.concat(
        [pd.DataFrame(expanded).reset_index(drop=True), new_rows], ignore_index=True
    ).fillna(0.0)

    # --- write ---------------------------------------------------------------
    summary = {}
    for name, df in (("201_unique", v201), ("211_all", v211)):
        path = OUT_DIR / f"mechanism_dataset_{name}.tsv"
        df.to_csv(path, sep="\t", index=False)
        gc = df.groupby("group").size().sort_index().to_dict()
        summary[name] = {"n_rows": len(df), "group_counts": gc}
        print(f"\n{name}: {len(df)} rows -> {path.name}")
        for g, n in gc.items():
            print(f"    {g}: {n}")

    summary["duplicate_collapse"] = {
        "n_records_matched_multiple_times": len(dup_records),
        "n_accessions_collapsed": collapsed,
        "records": {k: int(v) for k, v in dup_records.items()},
    }
    summary["panel_records_not_in_update"] = sorted(dropped)
    (OUT_DIR / "panel_variant_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # --- feature metadata for each variant -----------------------------------
    meta = json.loads((MECH_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    for name, df in (("201_unique", v201), ("211_all", v211)):
        m = dict(meta)
        m["n_rows"] = len(df)
        m["group_counts"] = df.groupby("group").size().to_dict()
        m["panel_variant"] = name
        (OUT_DIR / f"feature_metadata_{name}.json").write_text(
            json.dumps(m, indent=2), encoding="utf-8"
        )

    # --- reconciliation ------------------------------------------------------
    print("\n--- reconciliation ---")
    print(f"  {len(counts)} unique matched + {len(new_rows)} new = {len(counts) + len(new_rows)} (201 variant: {len(v201)})")
    print(f"  {len(exact)} exact + {len(new_rows)} new = {len(exact) + len(new_rows)} (211 variant: {len(v211)})")
    print(f"  collapse accounts for {len(v211) - len(v201)} rows")


if __name__ == "__main__":
    main()
