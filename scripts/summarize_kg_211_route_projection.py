# -*- coding: utf-8 -*-
"""Summarize the KG 211-isolate update and route projection results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from Bio import SeqIO


PROJECT = Path(__file__).resolve().parents[1]
UPDATE_DIR = PROJECT / "results" / "kg_211_update_2026-06-02"
PRED_DIR = PROJECT / "results" / "kg_mechanism_model_v2" / "query_fasta_inference"
CURRENT_GENOME_DIR = PROJECT / "results" / "kg_strain_analysis" / "genomes"
CURRENT_MANIFEST = PROJECT / "results" / "kg_strain_analysis" / "strain_manifest.tsv"

COMPARE_TSV = UPDATE_DIR / "kg_211_update_accession_comparison.tsv"
COMBINED_FASTA = UPDATE_DIR / "kg_211_update_accessions.fasta"
PRED_TSV = PRED_DIR / "kg_211_update_not_exact_current_panel__predictions.tsv"

ROUTE_SUMMARY_TSV = UPDATE_DIR / "kg_211_not_exact_route_projection_summary.tsv"
REPORT_MD = UPDATE_DIR / "KG_211_ROUTE_PROJECTION_2026-06-02.md"

STRAIN_ORDER = ["KG1", "KG2", "KG3", "KG4", "KG5", "REC"]
ROUTE_DISPLAY = {
    "KG3_like": "KG3-like",
    "KG46_REC_like": "KG4/5/REC-like",
    "wild_like": "wild-like",
}


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value).strip("_"))


def sanitize_sequence(seq: object) -> str:
    seq = str(seq).upper().replace("U", "T")
    return "".join(ch for ch in seq if ch in {"A", "C", "G", "T", "N"})


def circular_equal(left: str, right: str) -> bool:
    if len(left) != len(right):
        return False
    return right in (left + left)


def load_fasta_by_record_id(path: Path) -> dict[str, str]:
    return {record.id: sanitize_sequence(record.seq) for record in SeqIO.parse(path, "fasta")}


def load_current_sequences(manifest: pd.DataFrame) -> dict[str, str]:
    sequences = {}
    for row in manifest.itertuples(index=False):
        fasta_path = CURRENT_GENOME_DIR / f"{safe_name(row.group)}__{safe_name(row.record_id)}.fasta"
        records = list(SeqIO.parse(fasta_path, "fasta"))
        if records:
            sequences[str(row.record_id)] = sanitize_sequence(records[0].seq)
    return sequences


def table(lines: list[str], header: list[str], rows: list[list[object]], aligns: list[str] | None = None) -> None:
    aligns = aligns or ["---"] * len(header)
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(aligns) + "|")
    for row in rows:
        lines.append("| " + " | ".join("" if value is None else str(value) for value in row) + " |")


def route_note(row: pd.Series) -> str:
    strain = row["strain_publication"]
    route = row["route_call"]
    support = row["audit_support_state"]
    tilt = row["audit_route_tilt"]
    if strain == "KG1" and route == "wild_like":
        return "wild-type-like control behavior"
    if strain == "KG3" and route != "KG3_like":
        return "official KG3 but route projects toward KG4/5/REC; treat as edge/discordant"
    if strain == "KG3" and support == "kg3_low_support":
        return "KG3-like call with low audit support"
    if support == "kg46_low_support":
        return "KG4/5/REC-like call with low audit support"
    if tilt == "unresolved":
        return "route support unresolved"
    return "supported"


def main() -> None:
    compare = pd.read_csv(COMPARE_TSV, sep="\t", dtype=str).fillna("")
    compare["fetched_length_int"] = pd.to_numeric(compare["fetched_length"], errors="coerce").fillna(0).astype(int)
    compare["year_int"] = pd.to_numeric(compare["year"], errors="coerce").fillna(0).astype(int)

    pred = pd.read_csv(PRED_TSV, sep="\t", dtype=str).fillna("")
    pred["accession"] = pred["record_id"].str.split("__").str[-1]

    not_exact = compare[compare["match_state"] == "not_exactly_in_current_panel"].copy()
    route = not_exact.merge(pred, on="accession", how="left", suffixes=("", "_pred"))
    route["route_note"] = route.apply(route_note, axis=1)
    route["route_call_publication"] = route["route_call"].replace(ROUTE_DISPLAY)
    route["route_space_nn1_group_publication"] = route["route_space_nn1_group"].replace({"KG6": "KG5"})
    route["route_space_topk_majority_route_publication"] = route["route_space_topk_majority_route"].replace(ROUTE_DISPLAY)
    route = route.sort_values(["year_int", "strain_publication", "accession"]).reset_index(drop=True)

    route_cols = [
        "accession",
        "Isolate",
        "year",
        "strain_publication",
        "predicted_label",
        "fetched_length",
        "route_call",
        "route_call_publication",
        "route_reliability_state",
        "audit_support_state",
        "audit_route_tilt",
        "route_space_nn1_group",
        "route_space_nn1_group_publication",
        "route_space_nn1_record_id",
        "route_space_topk_majority_route",
        "route_space_topk_majority_route_publication",
        "route_space_topk_majority_fraction",
        "route_note",
    ]
    route[route_cols].to_csv(ROUTE_SUMMARY_TSV, sep="\t", index=False)

    current_manifest = pd.read_csv(CURRENT_MANIFEST, sep="\t", dtype=str).fillna("")
    # KG6 is an unpublished internal split of KG5; merge it for publication-facing
    # labels. This read `.replace({"KG5": "KG5"})` — a no-op left behind by a blanket
    # KG6->KG5 rename that overwrote the mapping key as well as its value, so
    # `group_publication` was never actually merged.
    current_manifest["group_publication"] = current_manifest["group"].replace({"KG6": "KG5"})
    current_sequences = load_current_sequences(current_manifest)
    update_sequences = load_fasta_by_record_id(COMBINED_FASTA)

    reverse_rows = []
    for row in current_manifest.itertuples(index=False):
        current_seq = current_sequences.get(row.record_id, "")
        n_matches = sum(1 for seq in update_sequences.values() if current_seq and circular_equal(current_seq, seq))
        reverse_rows.append(
            {
                "group": row.group,
                "group_publication": row.group_publication,
                "record_id": row.record_id,
                "n_update_exact_matches": n_matches,
            }
        )
    reverse = pd.DataFrame(reverse_rows)
    current_unmatched = reverse[reverse["n_update_exact_matches"] == 0].copy()

    old_counts = current_manifest.groupby("group_publication").size().to_dict()
    new_counts = compare.groupby("strain_publication").size().to_dict()
    count_rows = []
    for strain in STRAIN_ORDER:
        old_n = int(old_counts.get(strain, 0))
        new_n = int(new_counts.get(strain, 0))
        delta = new_n - old_n
        count_rows.append([strain, old_n, new_n, f"{delta:+d}"])

    match_counts = compare["match_state"].value_counts().to_dict()
    KG5_merge_n = int((compare["KG5_to_kg5_publication_merge"] == "yes").sum())
    harmonized_change = compare[compare["harmonized_group_change_vs_current"] == "yes"].copy()
    not_exact_counts = not_exact.groupby("strain_publication").size().reindex(STRAIN_ORDER, fill_value=0)

    route_call_counts = route["route_call_publication"].value_counts().sort_index()
    route_cross = (
        route.pivot_table(index="strain_publication", columns="route_call_publication", values="accession", aggfunc="count", fill_value=0)
        .reindex(STRAIN_ORDER, fill_value=0)
        .reset_index()
    )
    route_columns = ["KG3-like", "KG4/5/REC-like", "wild-like"]
    for col in route_columns:
        if col not in route_cross.columns:
            route_cross[col] = 0

    lines: list[str] = [
        "# KG 211-Isolate Update Route Reanalysis",
        "",
        "Date: 2026-06-02",
        "",
        "## Bottom Line",
        "",
        "- Publication-facing label rule: KG6 was an unpublished internal split from KG5, so old KG6 records should be merged into KG5 for thesis/paper-facing summaries.",
        "- The update workbook contains 211 unique accessions and no standalone KG6 group.",
        f"- Sequence comparison: {match_counts.get('exact_sequence_match_current_panel', 0)} accessions are exact circular matches to the current 194-panel; {match_counts.get('not_exactly_in_current_panel', 0)} are not exact matches and were re-scored.",
        f"- Raw exact-match group changes: {int((compare['group_change_vs_current'] == 'yes').sum())}; KG6-to-KG5 nomenclature harmonization explains {KG5_merge_n} of them.",
        f"- Remaining group change after KG6-to-KG5 harmonization: {len(harmonized_change)}.",
        f"- Current 194-panel records absent from the 211 update by exact sequence: {len(current_unmatched)}.",
        "",
        "Interpretation: the 211 update mostly formalizes KG6-to-KG5 naming and adds a small set of 2025/REC sequences. It does not overturn the existing route model; it argues for replacing KG4,5/REC wording with KG4/5/REC or KG4/5/REC-like wording in publication-facing materials.",
        "",
        "## Publication-Facing Counts",
        "",
    ]
    table(lines, ["Strain", "Current 194 after KG6->KG5", "Update 211", "Delta"], count_rows, ["---", "---:", "---:", "---:"])

    lines.extend(
        [
            "",
            "Note: count deltas alone hide one reclassification. HM856873.1 is KG2 in the update but matched KG1 in the current panel; GU126513.1 adds one KG1 record, so the visible KG1 count remains unchanged.",
            "",
            "## Sequence-Level Comparison",
            "",
        ]
    )
    table(
        lines,
        ["Metric", "Value"],
        [
            ["Update rows", len(compare)],
            ["Unique accessions", compare["accession"].nunique()],
            ["Exact circular matches to current panel", match_counts.get("exact_sequence_match_current_panel", 0)],
            ["Not exact in current panel", match_counts.get("not_exactly_in_current_panel", 0)],
            ["KG6-to-KG5 harmonization rows", KG5_merge_n],
            ["Remaining harmonized group changes", len(harmonized_change)],
        ],
        ["---", "---:"],
    )

    if not harmonized_change.empty:
        lines.extend(["", "### Remaining Group Change After Harmonization", ""])
        table(
            lines,
            ["Accession", "Update strain", "Current group", "Current record"],
            harmonized_change[["accession", "strain_publication", "matched_current_group_publication", "matched_current_record_id"]].values.tolist(),
        )

    if not current_unmatched.empty:
        lines.extend(["", "### Current Panel Records Not Represented In Update", ""])
        table(
            lines,
            ["Current group", "Publication group", "Current record"],
            current_unmatched[["group", "group_publication", "record_id"]].values.tolist(),
        )

    lines.extend(["", "## Not-Exact Update Sequences", ""])
    table(
        lines,
        ["Strain", "Not-exact accessions"],
        [[strain, int(not_exact_counts.get(strain, 0))] for strain in STRAIN_ORDER if int(not_exact_counts.get(strain, 0)) > 0],
        ["---", "---:"],
    )

    lines.extend(["", "## Route Projection Of 18 Not-Exact Sequences", ""])
    table(
        lines,
        ["Route call", "n"],
        [[name, int(count)] for name, count in route_call_counts.items()],
        ["---", "---:"],
    )

    lines.extend(["", "### By Official Update Strain", ""])
    table(
        lines,
        ["Update strain", "KG3-like", "KG4/5/REC-like", "Wild-like"],
        [
            [
                row["strain_publication"],
                int(row.get("KG3-like", 0)),
                int(row.get("KG4/5/REC-like", 0)),
                int(row.get("wild-like", 0)),
            ]
            for _, row in route_cross.iterrows()
            if int(row.get("KG3-like", 0)) + int(row.get("KG4/5/REC-like", 0)) + int(row.get("wild-like", 0)) > 0
        ],
        ["---", "---:", "---:", "---:"],
    )

    lines.extend(["", "### Per-Isolate Projection", ""])
    table(
        lines,
        ["Accession", "Isolate", "Year", "Update strain", "Label", "Route call", "Audit support", "Nearest publication group", "Note"],
        route[
            [
                "accession",
                "Isolate",
                "year",
                "strain_publication",
                "predicted_label",
                "route_call_publication",
                "audit_support_state",
                "route_space_nn1_group_publication",
                "route_note",
            ]
        ].values.tolist(),
    )

    lines.extend(
        [
            "",
            "## Thesis/Presentation Language",
            "",
            "- Remove KG5 as a standalone published group unless explicitly described as an unpublished internal split.",
            "- Replace KG4,5/REC with KG4/5/REC, KG4/5/REC-like route, or KG4/5/REC-side escape route.",
            "- Recommended caveat: old KG5 records were merged into KG5 for publication-facing labels; this is nomenclature harmonization, not evidence for a new biological route.",
            "- For the new KG3 accessions, describe the main signal as KG3-like with a few edge/discordant projections rather than claiming all 2025 KG3 records behave identically.",
            "",
            "## Output Files",
            "",
            f"- Joined per-isolate route TSV: `{ROUTE_SUMMARY_TSV.relative_to(PROJECT)}`",
            f"- Full update comparison TSV: `{COMPARE_TSV.relative_to(PROJECT)}`",
            f"- Route prediction TSV: `{PRED_TSV.relative_to(PROJECT)}`",
        ]
    )

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT_MD)
    print(ROUTE_SUMMARY_TSV)


if __name__ == "__main__":
    main()
