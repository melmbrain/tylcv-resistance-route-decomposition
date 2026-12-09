#!/usr/bin/env python3
"""
Build the next-stage KG mechanism dataset.

This extends the existing phenotype dataset with:
- recurrent mutation flags for C2 and C3
- noncoding window features around IR/promoter/V1-C3 junction
- IR k-mer features for a compact recombination-aware block
- V2 scalar differential features
"""

from __future__ import annotations

import io
import itertools
import json
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from Bio import SeqIO, pairwise2

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*pairwise2.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHENO_DIR = PROJECT_ROOT / "results" / "kg_phenotype_model"
STRAIN_RESULTS_DIR = PROJECT_ROOT / "results" / "kg_strain_analysis"
VALIDATION_DIR = PROJECT_ROOT / "results" / "kg_orf_validation"
OUTPUT_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2"
GENOME_DIR = STRAIN_RESULTS_DIR / "genomes"
PROTEIN_FASTA_DIR = STRAIN_RESULTS_DIR / "proteins" / "fasta"
REF_GENBANK_PATH = PROJECT_ROOT / "data" / "TYLCV" / "NC_004005.1.txt"
V2_DIFF_PATH = PHENO_DIR / "v2_differential" / "v2_differential_dataset.tsv"

MECHANISM_PROTEINS = ["V2", "C2", "C3", "C4", "REP"]
VALIDATED_PROTEINS = {"C4", "REP"}
NEW_MUTATION_FEATURE_PROTEINS = ["C2", "C3"]
IR_KMER_K = 3

WINDOW_DEFINITIONS = {
    "win_ir_full": {
        "intervals": [(2623, 2781), (1, 154)],
        "description": "Full intergenic region between REP and V2",
        "kmer_k": 3,
    },
    "win_v1_promoter": {
        "intervals": [(1, 154)],
        "description": "Virion-side noncoding segment adjacent to V2/CP",
        "kmer_k": None,
    },
    "win_rep_promoter": {
        "intervals": [(2623, 2781)],
        "description": "Complement-side noncoding segment adjacent to REP",
        "kmer_k": None,
    },
    "win_v1_c3_junction": {
        "intervals": [(1038, 1145)],
        "description": "Window around the CP/V1 and C3 overlap junction",
        "kmer_k": None,
    },
}


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip("_"))


def global_alignment(ref_seq: str, query_seq: str):
    return pairwise2.align.globalms(ref_seq, query_seq, 2, -1, -8, -0.5, one_alignment_only=True)[0]


def mutation_tokens(ref_seq: str, query_seq: str) -> list[str]:
    aln = global_alignment(ref_seq, query_seq)
    tokens = []
    ref_pos = 0
    for aa_ref, aa_query in zip(aln.seqA, aln.seqB):
        if aa_ref != "-":
            ref_pos += 1
        if aa_ref != "-" and aa_query != "-":
            if aa_ref != aa_query:
                tokens.append(f"{aa_ref}{ref_pos}{aa_query}")
        elif aa_ref != "-" and aa_query == "-":
            tokens.append(f"{aa_ref}{ref_pos}del")
        elif aa_ref == "-" and aa_query != "-":
            tokens.append(f"ins{ref_pos}{aa_query}")
    return tokens


def load_reference_record():
    record = SeqIO.read(io.StringIO(REF_GENBANK_PATH.read_text(encoding="utf-8")), "genbank")
    ref_seq = str(record.seq).upper()
    ref_proteins = {}
    for feat in record.features:
        if feat.type != "CDS" or "gene" not in feat.qualifiers:
            continue
        gene = feat.qualifiers["gene"][0].upper()
        if gene in MECHANISM_PROTEINS:
            ref_proteins[gene] = str(feat.extract(record.seq).translate(to_stop=True))
    return ref_seq, ref_proteins


def read_protein_sequence(group: str, record_id: str, protein: str) -> str:
    fasta_path = PROTEIN_FASTA_DIR / f"{safe_name(group)}__{safe_name(record_id)}__{protein}.fasta"
    return str(next(SeqIO.parse(fasta_path, "fasta")).seq)


def align_ref_to_query(ref_seq: str, query_seq: str) -> tuple[str, str]:
    aln = pairwise2.align.globalms(ref_seq, query_seq, 2, -1, -8, -0.5, one_alignment_only=True)
    if not aln:
        raise RuntimeError("Global alignment failed")
    return aln[0].seqA, aln[0].seqB


def aligned_identity(ref_aln: str, query_aln: str) -> float:
    matches = 0
    comparable = 0
    for a, b in zip(ref_aln, query_aln):
        if a != "-" and b != "-":
            comparable += 1
            if a == b:
                matches += 1
    return matches / max(comparable, 1)


def build_ref_to_query_map(ref_aln: str, query_aln: str) -> dict[int, int | None]:
    mapping = {}
    ref_pos = 0
    query_pos = 0
    for a, b in zip(ref_aln, query_aln):
        if a != "-":
            ref_pos += 1
        if b != "-":
            query_pos += 1
        if a != "-":
            mapping[ref_pos] = query_pos if b != "-" else None
    return mapping


def resolve_query_pos(mapping: dict[int, int | None], ref_pos: int, step: int) -> int:
    pos = ref_pos
    low = min(mapping)
    high = max(mapping)
    while low <= pos <= high:
        mapped = mapping.get(pos)
        if mapped is not None:
            return mapped
        pos += step
    raise RuntimeError(f"Unable to resolve mapped query coordinate for ref position {ref_pos}")


def extract_interval(rot_seq: str, mapping: dict[int, int | None], start_ref: int, end_ref: int) -> str:
    start_q = resolve_query_pos(mapping, start_ref, +1)
    end_q = resolve_query_pos(mapping, end_ref, -1)
    return rot_seq[start_q - 1:end_q]


def extract_window_sequence(rot_seq: str, mapping: dict[int, int | None], intervals: list[tuple[int, int]]) -> str:
    return "".join(extract_interval(rot_seq, mapping, start_ref, end_ref) for start_ref, end_ref in intervals)


def reference_window_sequence(ref_seq: str, intervals: list[tuple[int, int]]) -> str:
    return "".join(ref_seq[start_ref - 1:end_ref] for start_ref, end_ref in intervals)


def nucleotide_mutation_tokens(ref_seq: str, query_seq: str, ref_start: int) -> tuple[list[str], int]:
    aln = global_alignment(ref_seq, query_seq)
    tokens = []
    ref_pos = ref_start - 1
    indel_count = 0
    for nt_ref, nt_query in zip(aln.seqA, aln.seqB):
        if nt_ref != "-":
            ref_pos += 1
        if nt_ref != "-" and nt_query != "-":
            if nt_ref != nt_query:
                tokens.append(f"{nt_ref}{ref_pos}{nt_query}")
        elif nt_ref != "-" and nt_query == "-":
            tokens.append(f"{nt_ref}{ref_pos}del")
            indel_count += 1
        elif nt_ref == "-" and nt_query != "-":
            tokens.append(f"ins{ref_pos}{nt_query}")
            indel_count += 1
    return tokens, indel_count


def gc_content(seq: str) -> float:
    if not seq:
        return 0.0
    return (seq.count("G") + seq.count("C")) / len(seq)


def kmer_columns(k: int) -> list[str]:
    return ["".join(chars) for chars in itertools.product("ACGT", repeat=k)]


def kmer_frequencies(seq: str, k: int, prefix: str) -> dict[str, float]:
    cols = kmer_columns(k)
    counts = {kmer: 0 for kmer in cols}
    total = 0
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i + k]
        if set(kmer) <= {"A", "C", "G", "T"}:
            counts[kmer] += 1
            total += 1
    if total == 0:
        return {f"{prefix}{kmer}": 0.0 for kmer in cols}
    return {f"{prefix}{kmer}": counts[kmer] / total for kmer in cols}


def write_tsv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, sep="\t", index=False)


def load_protein_sequences(
    manifest: pd.DataFrame,
    protein_summary: pd.DataFrame,
    validated_orfs: pd.DataFrame,
    ref_proteins: dict[str, str],
) -> tuple[dict[tuple[str, str, str], list[str]], dict[str, list[str]], pd.DataFrame]:
    mutation_tokens_by_record = {}
    mutation_counts = defaultdict(Counter)
    summary_rows = []

    non_validated = protein_summary[protein_summary["protein"].isin(MECHANISM_PROTEINS)].copy()
    non_validated = non_validated[~non_validated["protein"].isin(VALIDATED_PROTEINS)]
    for row in non_validated.itertuples(index=False):
        seq = read_protein_sequence(row.group, row.record_id, row.protein)
        tokens = mutation_tokens(ref_proteins[row.protein], seq)
        key = (row.group, row.record_id, row.protein)
        mutation_tokens_by_record[key] = tokens
        if row.protein in NEW_MUTATION_FEATURE_PROTEINS:
            mutation_counts[row.protein].update(tokens)

    validated = validated_orfs[validated_orfs["protein"].isin(VALIDATED_PROTEINS)].copy()
    for row in validated.itertuples(index=False):
        seq = row.best_orf_peptide
        tokens = mutation_tokens(ref_proteins[row.protein], seq)
        key = (row.group, row.record_id, row.protein)
        mutation_tokens_by_record[key] = tokens

    selected_mutations = {}
    for protein in NEW_MUTATION_FEATURE_PROTEINS:
        selected_mutations[protein] = sorted(mutation_counts[protein])

    for row in manifest.itertuples(index=False):
        row_features = {"group": row.group, "record_id": row.record_id}
        for protein in NEW_MUTATION_FEATURE_PROTEINS:
            tokens = set(mutation_tokens_by_record.get((row.group, row.record_id, protein), []))
            for token in selected_mutations[protein]:
                row_features[f"mut_{protein}_{safe_name(token)}"] = 1 if token in tokens else 0
        summary_rows.append(row_features)

    return mutation_tokens_by_record, selected_mutations, pd.DataFrame(summary_rows)


def build_window_features(manifest: pd.DataFrame, ref_seq: str) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, list[str]], pd.DataFrame]:
    mutation_counts = defaultdict(Counter)
    record_tokens = defaultdict(dict)
    summary_rows = []
    sequence_rows = []

    for row in manifest.itertuples(index=False):
        genome_path = GENOME_DIR / f"{safe_name(row.group)}__{safe_name(row.record_id)}.fasta"
        genome_seq = str(next(SeqIO.parse(genome_path, "fasta")).seq).upper()
        ref_aln, query_aln = align_ref_to_query(ref_seq, genome_seq)
        ref_to_query = build_ref_to_query_map(ref_aln, query_aln)

        feature_row = {"group": row.group, "record_id": row.record_id}
        sequence_row = {"group": row.group, "record_id": row.record_id}

        for window_name, window_info in WINDOW_DEFINITIONS.items():
            intervals = window_info["intervals"]
            ref_window = reference_window_sequence(ref_seq, intervals)
            query_window = extract_window_sequence(genome_seq, ref_to_query, intervals)
            window_tokens = []
            indel_count = 0
            for start_ref, end_ref in intervals:
                ref_piece = ref_seq[start_ref - 1:end_ref]
                query_piece = extract_interval(genome_seq, ref_to_query, start_ref, end_ref)
                piece_tokens, piece_indels = nucleotide_mutation_tokens(ref_piece, query_piece, start_ref)
                window_tokens.extend(piece_tokens)
                indel_count += piece_indels

            window_aln_ref, window_aln_query = align_ref_to_query(ref_window, query_window)
            ref_identity = aligned_identity(window_aln_ref, window_aln_query)
            mut_count = len(window_tokens)
            ref_len = len(ref_window)
            feature_row.update(
                {
                    f"{window_name}_nt_length": len(query_window),
                    f"{window_name}_ref_identity": ref_identity,
                    f"{window_name}_mutation_count": mut_count,
                    f"{window_name}_indel_count": indel_count,
                    f"{window_name}_gc_content": gc_content(query_window),
                    f"{window_name}_mutation_density": mut_count / max(ref_len, 1),
                    f"{window_name}_identity_minus_genome": ref_identity - float(row.ref_identity),
                }
            )
            if window_info["kmer_k"] is not None:
                feature_row.update(
                    kmer_frequencies(
                        query_window,
                        window_info["kmer_k"],
                        prefix=f"{window_name}_kmer_{window_info['kmer_k']}_",
                    )
                )
            sequence_row[f"{window_name}_sequence"] = query_window
            record_tokens[(row.group, row.record_id)][window_name] = window_tokens
            mutation_counts[window_name].update(window_tokens)

        feature_row["win_ir_identity_gap"] = (
            feature_row["win_ir_full_ref_identity"] - feature_row["win_v1_c3_junction_ref_identity"]
        )
        feature_row["win_ir_promoter_asymmetry"] = (
            feature_row["win_v1_promoter_ref_identity"] - feature_row["win_rep_promoter_ref_identity"]
        )
        feature_row["win_ir_mutation_gap"] = (
            feature_row["win_ir_full_mutation_count"] - feature_row["win_v1_c3_junction_mutation_count"]
        )
        summary_rows.append(feature_row)
        sequence_rows.append(sequence_row)

    selected_window_mutations = {}
    for window_name, counter in mutation_counts.items():
        selected_window_mutations[window_name] = sorted(counter)

    feature_df = pd.DataFrame(summary_rows)
    for window_name, chosen in selected_window_mutations.items():
        values = []
        for row in manifest.itertuples(index=False):
            tokens = set(record_tokens[(row.group, row.record_id)].get(window_name, []))
            values.append(
                {
                    "group": row.group,
                    "record_id": row.record_id,
                    **{f"mut_{window_name}_{safe_name(token)}": 1 if token in tokens else 0 for token in chosen},
                }
            )
        feature_df = feature_df.merge(pd.DataFrame(values), on=["group", "record_id"], how="left")

    feature_df = feature_df.fillna(0.0)

    summary_by_window = {}
    mutation_by_window = {}
    kmer_by_window = {}
    for window_name in WINDOW_DEFINITIONS:
        summary_by_window[window_name] = [
            f"{window_name}_nt_length",
            f"{window_name}_ref_identity",
            f"{window_name}_mutation_count",
            f"{window_name}_indel_count",
            f"{window_name}_gc_content",
            f"{window_name}_mutation_density",
            f"{window_name}_identity_minus_genome",
        ]
        mutation_by_window[window_name] = sorted(
            [col for col in feature_df.columns if col.startswith(f"mut_{window_name}_")]
        )
        kmer_by_window[window_name] = sorted(
            [col for col in feature_df.columns if col.startswith(f"{window_name}_kmer_")]
        )

    return feature_df, summary_by_window, mutation_by_window, pd.DataFrame(sequence_rows)


def main() -> None:
    ensure_dirs()

    base_dataset = pd.read_csv(PHENO_DIR / "phenotype_dataset.tsv", sep="\t")
    base_metadata = json.loads((PHENO_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(STRAIN_RESULTS_DIR / "strain_manifest.tsv", sep="\t")
    protein_summary = pd.read_csv(STRAIN_RESULTS_DIR / "viral_protein_summary.tsv", sep="\t")
    validated_orfs = pd.read_csv(VALIDATION_DIR / "rep_c4_orf_validation_detailed.tsv", sep="\t")
    v2_diff = pd.read_csv(V2_DIFF_PATH, sep="\t")[["group", "record_id", "v2_ref_cosine", "v2_delta_l2"]]

    ref_seq, ref_proteins = load_reference_record()

    _, selected_protein_mutations, protein_mut_df = load_protein_sequences(
        manifest,
        protein_summary,
        validated_orfs,
        ref_proteins,
    )
    window_df, window_summary_by_window, window_mutation_by_window, window_sequences_df = build_window_features(
        manifest,
        ref_seq,
    )

    dataset = (
        base_dataset.merge(protein_mut_df, on=["group", "record_id"], how="left")
        .merge(window_df, on=["group", "record_id"], how="left")
        .merge(v2_diff, on=["group", "record_id"], how="left")
        .fillna(0.0)
    )
    dataset["label_subtype_kg3"] = (dataset["group"] == "KG3").astype(int)

    extra_scalar_cols = ["win_ir_identity_gap", "win_ir_promoter_asymmetry", "win_ir_mutation_gap", "v2_ref_cosine", "v2_delta_l2"]
    base_mutation_by_protein = dict(base_metadata["feature_blocks"]["mutation_by_protein"])
    for protein in NEW_MUTATION_FEATURE_PROTEINS:
        base_mutation_by_protein[protein] = sorted(
            [col for col in dataset.columns if col.startswith(f"mut_{protein}_")]
        )

    window_summary_cols = []
    for cols in window_summary_by_window.values():
        window_summary_cols.extend(cols)
    window_mutation_cols = []
    for cols in window_mutation_by_window.values():
        window_mutation_cols.extend(cols)
    window_kmer_cols = sorted([col for col in dataset.columns if col.startswith("win_ir_full_kmer_")])

    id_cols = base_metadata["id_cols"]
    ordered_feature_cols = (
        base_metadata["feature_blocks"]["all_features"]
        + [col for col in sorted(sum(base_mutation_by_protein.values(), [])) if col not in base_metadata["feature_blocks"]["mutation"]]
        + window_summary_cols
        + extra_scalar_cols
        + window_mutation_cols
        + window_kmer_cols
    )
    ordered_feature_cols = list(dict.fromkeys(ordered_feature_cols))

    dataset = dataset[id_cols + ["label_subtype_kg3"] + ordered_feature_cols].sort_values(["group", "record_id"]).reset_index(drop=True)
    write_tsv(OUTPUT_DIR / "mechanism_dataset.tsv", dataset)
    write_tsv(OUTPUT_DIR / "window_sequences.tsv", window_sequences_df.sort_values(["group", "record_id"]).reset_index(drop=True))

    protein_mut_rows = []
    for protein, tokens in selected_protein_mutations.items():
        for token in tokens:
            protein_mut_rows.append(
                {
                    "entity_type": "protein",
                    "entity_name": protein,
                    "token": token,
                    "feature_name": f"mut_{protein}_{safe_name(token)}",
                }
            )
    write_tsv(OUTPUT_DIR / "selected_protein_mutation_features_v2.tsv", pd.DataFrame(protein_mut_rows))

    window_mut_rows = []
    for window_name, cols in window_mutation_by_window.items():
        for col in cols:
            window_mut_rows.append(
                {
                    "entity_type": "window",
                    "entity_name": window_name,
                    "feature_name": col,
                }
            )
    write_tsv(OUTPUT_DIR / "selected_window_mutation_features.tsv", pd.DataFrame(window_mut_rows))

    metadata = {
        "label_col": "label_escape",
        "id_cols": id_cols,
        "stage2_label_col": "label_subtype_kg3",
        "feature_blocks": {
            "genome_numeric": base_metadata["feature_blocks"]["genome_numeric"],
            "genome_kmer": base_metadata["feature_blocks"]["genome_kmer"],
            "protein_summary": base_metadata["feature_blocks"]["protein_summary"],
            "protein_summary_by_protein": base_metadata["feature_blocks"]["protein_summary_by_protein"],
            "mutation": sorted(sum(base_mutation_by_protein.values(), [])),
            "mutation_by_protein": base_mutation_by_protein,
            "ppi": base_metadata["feature_blocks"]["ppi"],
            "ppi_by_protein": base_metadata["feature_blocks"]["ppi_by_protein"],
            "window_summary": window_summary_cols,
            "window_summary_by_window": window_summary_by_window,
            "window_mutation": window_mutation_cols,
            "window_mutation_by_window": window_mutation_by_window,
            "window_kmer": window_kmer_cols,
            "window_kmer_by_window": {"win_ir_full": window_kmer_cols},
            "mechanism_window_scalars": extra_scalar_cols[:-2],
            "v2_scalar": extra_scalar_cols[-2:],
            "all_features": ordered_feature_cols,
        },
        "mechanism_proteins": MECHANISM_PROTEINS,
        "window_definitions": WINDOW_DEFINITIONS,
        "n_rows": int(len(dataset)),
        "n_features": int(len(ordered_feature_cols)),
        "group_counts": dataset.groupby("group").size().to_dict(),
    }
    (OUTPUT_DIR / "feature_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote mechanism dataset to {OUTPUT_DIR}")
    print(f"Rows: {len(dataset)} | Features: {len(ordered_feature_cols)}")


if __name__ == "__main__":
    main()
