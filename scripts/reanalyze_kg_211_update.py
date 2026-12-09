# -*- coding: utf-8 -*-
"""Parse and compare the 211-isolate Korean TYLCV KG update."""

from __future__ import annotations

import json
import re
import time
from io import StringIO
from collections import Counter
from pathlib import Path

import pandas as pd
import requests
from Bio import SeqIO
from openpyxl import load_workbook


BASE = Path(r".")


def find_desktop() -> Path:
    try:
        script_path = Path(__file__).resolve()
        for p in script_path.parents:
            if p.name == "01_RdRp_TYLCV_Project_Korea":
                return p.parent
    except Exception:
        pass
    for path in BASE.iterdir():
        if path.is_dir() and (path / "01_RdRp_TYLCV_Project_Korea").exists():
            return path
    raise RuntimeError("Could not locate the Desktop folder containing 01_RdRp_TYLCV_Project_Korea")


DESKTOP = find_desktop()
PROJECT = DESKTOP / "01_RdRp_TYLCV_Project_Korea"
OUTPUT_DIR = PROJECT / "results" / "kg_211_update_2026-06-02"
FASTA_DIR = OUTPUT_DIR / "genbank_fasta"
CURRENT_GENOME_DIR = PROJECT / "results" / "kg_strain_analysis" / "genomes"
CURRENT_MANIFEST = PROJECT / "results" / "kg_strain_analysis" / "strain_manifest.tsv"
EUTILS_FASTA = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def find_update_folder() -> Path:
    local_path = PROJECT / "data" / "TYLCV" / "TYLCV_KG_Sequences"
    if local_path.is_dir() and list(local_path.glob("*.xlsx")):
        return local_path
    candidates = [
        path
        for path in DESKTOP.rglob("TYLCV_KG_Sequences")
        if path.is_dir() and "01_RdRp_TYLCV_Project_Korea" not in str(path)
    ]
    if not candidates:
        raise RuntimeError("Could not find external TYLCV_KG_Sequences update folder")
    return candidates[0]


def normalize_strain(value: str) -> str:
    value = str(value).strip()
    if value.lower().startswith("recomb"):
        return "REC"
    return value


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip("_"))


def sanitize_sequence(seq: str) -> str:
    seq = str(seq).upper().replace("U", "T")
    return "".join(ch for ch in seq if ch in {"A", "C", "G", "T", "N"})


def circular_equal(left: str, right: str) -> bool:
    if len(left) != len(right):
        return False
    return right in (left + left)


def read_update_metadata() -> pd.DataFrame:
    update_folder = find_update_folder()
    xlsx = next(update_folder.glob("*.xlsx"))
    wb = load_workbook(xlsx, read_only=True, data_only=True)
    ws = wb["TYLCV Isolates"] if "TYLCV Isolates" in wb.sheetnames else wb.worksheets[0]
    header = None
    rows = []
    for raw_row in ws.iter_rows(values_only=True):
        values = list(raw_row)
        if values and values[0] == "Genbank accession":
            header = [str(value).strip() if value is not None else "" for value in values]
            continue
        if not header or not values or values[0] in (None, ""):
            continue
        row = {header[idx]: values[idx] if idx < len(values) else None for idx in range(len(header))}
        rows.append(row)
    df = pd.DataFrame(rows)
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    df["accession"] = df["Genbank accession"]
    df["strain_original"] = df["Strain"]
    df["strain_norm"] = df["Strain"].map(normalize_strain)
    df["predicted_label"] = df["Predicted label"]
    df["year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df["nucleotide_size_bp"] = pd.to_numeric(df["Nucleotide size (bp)"], errors="coerce").astype("Int64")
    df["source_workbook"] = str(xlsx)
    return df


def download_fasta_for_accessions(accessions: list[str]) -> dict[str, Path]:
    FASTA_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    missing = []
    for accession in accessions:
        path = FASTA_DIR / f"{safe_name(accession)}.fasta"
        if path.exists() and path.stat().st_size > 0:
            out[accession] = path
        else:
            missing.append(accession)

    for start in range(0, len(missing), 40):
        batch = missing[start:start + 40]
        if not batch:
            continue
        response = requests.get(
            EUTILS_FASTA,
            params={"db": "nuccore", "id": ",".join(batch), "rettype": "fasta", "retmode": "text"},
            timeout=90,
        )
        response.raise_for_status()
        fasta_text = response.text
        records = list(SeqIO.parse(StringIO(fasta_text), "fasta"))
        by_accession = {record.id.split()[0]: record for record in records}
        for accession in batch:
            record = by_accession.get(accession)
            if record is None and "." in accession:
                record = by_accession.get(accession.split(".")[0])
            path = FASTA_DIR / f"{safe_name(accession)}.fasta"
            if record is None:
                path.write_text(f"# FAILED_TO_FETCH {accession}\n", encoding="utf-8")
                continue
            with path.open("w", encoding="utf-8") as handle:
                SeqIO.write(record, handle, "fasta")
            out[accession] = path
        time.sleep(0.35)
    return out


def load_fasta_sequences(paths: dict[str, Path]) -> dict[str, str]:
    sequences = {}
    for accession, path in paths.items():
        try:
            record = next(SeqIO.parse(path, "fasta"))
        except StopIteration:
            continue
        sequences[accession] = sanitize_sequence(record.seq)
    return sequences


def load_current_sequences() -> tuple[pd.DataFrame, dict[str, str]]:
    manifest = pd.read_csv(CURRENT_MANIFEST, sep="\t")
    sequences = {}
    for row in manifest.itertuples(index=False):
        fasta_path = CURRENT_GENOME_DIR / f"{safe_name(row.group)}__{safe_name(row.record_id)}.fasta"
        try:
            record = next(SeqIO.parse(fasta_path, "fasta"))
        except StopIteration:
            continue
        sequences[str(row.record_id)] = sanitize_sequence(record.seq)
    return manifest, sequences


def match_against_current(update_df: pd.DataFrame, update_sequences: dict[str, str]) -> pd.DataFrame:
    current_manifest, current_sequences = load_current_sequences()
    current_lookup = current_manifest.set_index("record_id").to_dict("index")

    rows = []
    for record in update_df.to_dict("records"):
        accession = record["accession"]
        seq = update_sequences.get(accession, "")
        exact_matches = []
        for current_id, current_seq in current_sequences.items():
            if seq and circular_equal(seq, current_seq):
                info = current_lookup[current_id]
                exact_matches.append(
                    {
                        "current_record_id": current_id,
                        "current_group": info["group"],
                        "current_phenotype": info["phenotype"],
                    }
                )
        if exact_matches:
            first = exact_matches[0]
            match_state = "exact_sequence_match_current_panel"
            matched_current_record_id = first["current_record_id"]
            matched_current_group = first["current_group"]
        else:
            match_state = "not_exactly_in_current_panel"
            matched_current_record_id = ""
            matched_current_group = ""

        rows.append(
            {
                **record,
                "fetched_length": len(seq) if seq else 0,
                "match_state": match_state,
                "n_exact_current_matches": len(exact_matches),
                "matched_current_record_id": matched_current_record_id,
                "matched_current_group": matched_current_group,
                "group_change_vs_current": (
                    "yes"
                    if matched_current_group and normalize_strain(matched_current_group) != normalize_strain(record["strain_norm"])
                    else "no"
                ),
                "exact_match_ids": ",".join(match["current_record_id"] for match in exact_matches[:10]),
            }
        )
    out = pd.DataFrame(rows)
    # KG6 is an unpublished internal split of KG5 and is merged for publication-facing
    # labels. A blanket KG6->KG5 rename overwrote the mapping keys as well as their
    # values, leaving `.replace({"KG5": "KG5"})` on both lines. The first no-op meant
    # `matched_current_group_publication` was never merged, and the merge flag below
    # then counted KG5->KG5 identity rows (13) instead of the real KG6->KG5 merges
    # (48) — which is why those 48 rows surfaced as "remaining group changes" rather
    # than as nomenclature harmonization.
    # The column name below is kept as-is so it stays readable by the manifest and
    # comparison TSVs already on disk.
    out["matched_current_group_publication"] = out["matched_current_group"].replace({"KG6": "KG5"})
    out["strain_publication"] = out["strain_norm"].replace({"KG6": "KG5"})
    out["KG5_to_kg5_publication_merge"] = (
        (out["matched_current_group"] == "KG6") & (out["strain_publication"] == "KG5")
    ).map({True: "yes", False: "no"})
    out["harmonized_group_change_vs_current"] = (
        (out["matched_current_group_publication"].fillna("") != "")
        & (out["matched_current_group_publication"] != out["strain_publication"])
    ).map({True: "yes", False: "no"})
    return out


def write_combined_fasta(update_df: pd.DataFrame, update_sequences: dict[str, str]) -> Path:
    out_path = OUTPUT_DIR / "kg_211_update_accessions.fasta"
    lines = []
    for row in update_df.itertuples(index=False):
        seq = update_sequences.get(row.accession)
        if not seq:
            continue
        header = (
            f">{row.strain_norm}__{row.accession} "
            f"isolate={safe_name(row.Isolate)} year={row.year} label={row.predicted_label}"
        )
        lines.append(header)
        for idx in range(0, len(seq), 80):
            lines.append(seq[idx:idx + 80])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_subset_fasta(compare_df: pd.DataFrame, update_sequences: dict[str, str], subset: pd.DataFrame, filename: str) -> Path:
    out_path = OUTPUT_DIR / filename
    lines = []
    for row in subset.itertuples(index=False):
        seq = update_sequences.get(row.accession)
        if not seq:
            continue
        header = (
            f">{row.strain_publication}__{row.accession} "
            f"isolate={safe_name(str(row.Isolate))} year={row.year} label={row.predicted_label}"
        )
        lines.append(header)
        for idx in range(0, len(seq), 80):
            lines.append(seq[idx:idx + 80])
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def write_summary(compare_df: pd.DataFrame, combined_fasta: Path, not_exact_fasta: Path) -> None:
    metadata_counts = compare_df.groupby(["strain_norm", "predicted_label"], dropna=False).size().reset_index(name="n")
    match_counts = compare_df.groupby(["strain_norm", "match_state"], dropna=False).size().reset_index(name="n")
    group_changes = compare_df[compare_df["group_change_vs_current"] == "yes"].copy()
    publication_group_changes = compare_df[compare_df["harmonized_group_change_vs_current"] == "yes"].copy()
    KG5_merge_rows = compare_df[compare_df["KG5_to_kg5_publication_merge"] == "yes"].copy()
    not_exact = compare_df[compare_df["match_state"] == "not_exactly_in_current_panel"].copy()

    summary = {
        "n_update_rows": int(len(compare_df)),
        "n_unique_accessions": int(compare_df["accession"].nunique()),
        "strain_counts": dict(Counter(compare_df["strain_norm"])),
        "predicted_label_counts": dict(Counter(compare_df["predicted_label"])),
        "match_state_counts": dict(Counter(compare_df["match_state"])),
        "n_group_changes_vs_current_exact_matches": int(len(group_changes)),
        "n_KG5_to_kg5_publication_merge_exact_matches": int(len(KG5_merge_rows)),
        "n_harmonized_group_changes_vs_current": int(len(publication_group_changes)),
        "n_not_exactly_in_current_panel": int(len(not_exact)),
        "combined_fasta": str(combined_fasta),
        "not_exact_fasta": str(not_exact_fasta),
    }
    (OUTPUT_DIR / "kg_211_update_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Korean TYLCV 211-Isolate Update Check",
        "",
        "## Summary",
        "",
        f"- update rows: `{summary['n_update_rows']}`",
        f"- unique accessions: `{summary['n_unique_accessions']}`",
        f"- exact sequence matches to current 194-panel: `{summary['match_state_counts'].get('exact_sequence_match_current_panel', 0)}`",
        f"- not exact in current 194-panel: `{summary['n_not_exactly_in_current_panel']}`",
        f"- raw exact-match group changes: `{summary['n_group_changes_vs_current_exact_matches']}`",
        f"- KG6-to-KG5 publication-merge exact matches: `{summary['n_KG5_to_kg5_publication_merge_exact_matches']}`",
        f"- group changes after KG6-to-KG5 harmonization: `{summary['n_harmonized_group_changes_vs_current']}`",
        f"- combined FASTA: `{combined_fasta}`",
        f"- not-exact FASTA for follow-up route scoring: `{not_exact_fasta}`",
        "",
        "Interpretation note: `KG6` was an internal split from `KG5`. Because the split has not yet been published, the 211-isolate update treats old `KG6` records as publication-facing `KG5` records. Therefore KG6-to-KG5 rows are treated as nomenclature harmonization rather than new biology.",
        "",
        "## Strain Counts",
        "",
        "| Strain | Predicted label | n |",
        "|---|---|---:|",
    ]
    for row in metadata_counts.sort_values(["strain_norm", "predicted_label"]).itertuples(index=False):
        lines.append(f"| {row.strain_norm} | {row.predicted_label} | {row.n} |")
    lines.extend(["", "## Match Counts", "", "| Strain | Match state | n |", "|---|---|---:|"])
    for row in match_counts.sort_values(["strain_norm", "match_state"]).itertuples(index=False):
        lines.append(f"| {row.strain_norm} | {row.match_state} | {row.n} |")

    if not KG5_merge_rows.empty:
        lines.extend(["", "## KG6-to-KG5 Publication Harmonization", "", "| Accession | New strain | Current group | Current record |", "|---|---|---|---|"])
        for row in KG5_merge_rows.sort_values("accession").itertuples(index=False):
            lines.append(f"| {row.accession} | {row.strain_norm} | {row.matched_current_group} | {row.matched_current_record_id} |")

    if not publication_group_changes.empty:
        lines.extend(["", "## Group Changes Remaining After KG6-to-KG5 Harmonization", "", "| Accession | New strain | Current group | Current record |", "|---|---|---|---|"])
        for row in publication_group_changes.sort_values("accession").itertuples(index=False):
            lines.append(f"| {row.accession} | {row.strain_publication} | {row.matched_current_group_publication} | {row.matched_current_record_id} |")

    lines.extend(["", "## Not Exact In Current Panel", "", "| Accession | Isolate | Year | Strain | Label | Length |", "|---|---|---:|---|---|---:|"])
    for row in not_exact.sort_values(["year", "strain_norm", "accession"]).itertuples(index=False):
        lines.append(f"| {row.accession} | {row.Isolate} | {row.year} | {row.strain_norm} | {row.predicted_label} | {row.fetched_length} |")
    (OUTPUT_DIR / "KG_211_UPDATE_CHECK_2026-06-02.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    update_df = read_update_metadata()
    accessions = update_df["accession"].drop_duplicates().tolist()
    fasta_paths = download_fasta_for_accessions(accessions)
    update_sequences = load_fasta_sequences(fasta_paths)
    compare_df = match_against_current(update_df, update_sequences)
    compare_df.to_csv(OUTPUT_DIR / "kg_211_update_accession_comparison.tsv", sep="\t", index=False)
    compare_df.to_csv(OUTPUT_DIR / "kg_211_update_publication_harmonized_manifest.tsv", sep="\t", index=False)
    combined_fasta = write_combined_fasta(update_df, update_sequences)
    not_exact = compare_df[compare_df["match_state"] == "not_exactly_in_current_panel"].copy()
    not_exact_fasta = write_subset_fasta(compare_df, update_sequences, not_exact, "kg_211_update_not_exact_current_panel.fasta")
    write_summary(compare_df, combined_fasta, not_exact_fasta)
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
