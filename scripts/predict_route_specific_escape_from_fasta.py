#!/usr/bin/env python3
"""
Run route-specific escape inference from query genome FASTA input.

This extracts the mechanism-v2 feature space for one or more TYLCV genomes and
then applies the current route-specific ensemble:
- global escape expert
- KG3-vs-wild expert
- escape subtype expert
"""

from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import esm
import numpy as np
import pandas as pd
import torch
from Bio import SeqIO, pairwise2
from Bio.Seq import Seq

from build_kg_mechanism_dataset_v2 import (
    OUTPUT_DIR as MECH_DATASET_DIR,
    REF_GENBANK_PATH,
    WINDOW_DEFINITIONS,
    align_ref_to_query,
    aligned_identity,
    build_ref_to_query_map,
    extract_interval,
    extract_window_sequence,
    gc_content,
    kmer_frequencies,
    load_reference_record,
    mutation_tokens,
    nucleotide_mutation_tokens,
    reference_window_sequence,
    resolve_query_pos,
    safe_name,
)
from predict_route_specific_escape import (
    ABSTENTION_POLICIES,
    STAGE1_DIR,
    STAGE2_DIR,
    STAGE3_DIR,
    canonicalize_policy,
    combine_scores,
    compute_linear_contributions,
    load_artifact,
    score_model,
)
from validate_rep_c4_orfs import TARGETS as VALIDATED_TARGETS
from validate_rep_c4_orfs import find_best_orf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUERY_OUTPUT_DIR = MECH_DATASET_DIR / "query_fasta_inference"
RANDOM_STATE = 42
MECHANISM_PROTEINS = ["V2", "C2", "C3", "C4", "REP"]
NON_VALIDATED_FEATURE_PROTEINS = ["V2", "C2", "C3"]
VALIDATED_FEATURE_PROTEINS = ["C4", "REP"]


def ensure_dirs() -> None:
    QUERY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def circular_rotate(seq: str, offset: int) -> str:
    offset %= len(seq)
    return seq[offset:] + seq[:offset]


def infer_circular_offset(ref_seq: str, query_seq: str) -> int:
    doubled = query_seq + query_seq
    votes = defaultdict(int)
    for k in range(80, 17, -4):
        for pos in range(0, len(ref_seq), 200):
            if pos + k > len(ref_seq):
                continue
            anchor = ref_seq[pos:pos + k]
            start = 0
            while True:
                idx = doubled.find(anchor, start)
                if idx == -1:
                    break
                if idx < len(query_seq):
                    votes[(idx - pos) % len(query_seq)] += 1
                start = idx + 1
        if votes:
            best_offset = max(votes, key=votes.get)
            if votes[best_offset] >= 2:
                return best_offset
    aln = pairwise2.align.localms(ref_seq[:250], doubled, 2, -1, -2, -0.5, one_alignment_only=True)
    if not aln:
        raise RuntimeError("Failed to infer circular offset")
    return aln[0].start % len(query_seq)


def sanitize_sequence(seq: str) -> str:
    seq = str(seq).upper().replace("U", "T")
    return "".join(ch for ch in seq if ch in {"A", "C", "G", "T", "N"})


def parse_query_records(fasta_path: Path, group_label: str | None) -> list[dict]:
    records = list(SeqIO.parse(fasta_path, "fasta"))
    if not records:
        raise SystemExit(f"No FASTA records found in {fasta_path}")

    derived_group = None
    derived_record_id = None
    if len(records) == 1 and "__" in fasta_path.stem:
        left, right = fasta_path.stem.split("__", 1)
        derived_group = left
        derived_record_id = right

    out = []
    for idx, record in enumerate(records, 1):
        group = group_label or derived_group or "QUERY"
        record_id = derived_record_id if (idx == 1 and derived_record_id and len(records) == 1) else record.id
        out.append(
            {
                "group": group,
                "record_id": record_id,
                "description": record.description,
                "raw_sequence": sanitize_sequence(record.seq),
            }
        )
    return out


def extract_sequence_for_feature(rot_seq: str, feature, ref_to_query: dict[int, int | None]) -> str:
    start_ref = int(feature.location.start) + 1
    end_ref = int(feature.location.end)
    start_q = resolve_query_pos(ref_to_query, start_ref, +1)
    end_q = resolve_query_pos(ref_to_query, end_ref, -1)
    subseq = rot_seq[start_q - 1:end_q]
    if int(feature.location.strand or 1) == -1:
        subseq = str(Seq(subseq).reverse_complement())
    return subseq


def aa_identity(ref_seq: str, query_seq: str) -> float:
    if not query_seq:
        return 0.0
    shared = min(len(ref_seq), len(query_seq))
    if shared == 0:
        return 0.0
    matches = sum(1 for a, b in zip(ref_seq[:shared], query_seq[:shared]) if a == b)
    return matches / shared


def load_reference_context():
    record = SeqIO.read(io.StringIO(REF_GENBANK_PATH.read_text(encoding="utf-8")), "genbank")
    ref_seq, ref_proteins = load_reference_record()
    cds_features = {}
    for feat in record.features:
        if feat.type != "CDS" or "gene" not in feat.qualifiers:
            continue
        gene = feat.qualifiers["gene"][0].upper()
        if gene in MECHANISM_PROTEINS:
            cds_features[gene] = feat
    return record, ref_seq, ref_proteins, cds_features


def load_selected_feature_columns() -> dict[str, set[str]]:
    _, general_meta = load_artifact(STAGE1_DIR, "best_group_pair_holdout_model")
    _, subtype_meta = load_artifact(STAGE2_DIR, "best_escape_cluster_5fold_model")
    _, kg3_meta = load_artifact(STAGE3_DIR, "best_kg3_escape_cluster_5fold_model")
    feature_sets = {
        "general": set(general_meta["feature_columns"]),
        "subtype": set(subtype_meta["feature_columns"]),
        "kg3": set(kg3_meta["feature_columns"]),
    }
    feature_sets["union"] = feature_sets["general"] | feature_sets["subtype"] | feature_sets["kg3"]
    return feature_sets


def load_mechanism_metadata() -> dict:
    return json.loads((MECH_DATASET_DIR / "feature_metadata.json").read_text(encoding="utf-8"))


def load_ref_v2_embedding() -> torch.Tensor:
    payload = torch.load(
        PROJECT_ROOT / "results" / "kg_phenotype_model" / "v2_differential" / "embeddings" / "emb_REF_V2.pt",
        map_location="cpu",
        weights_only=False,
    )
    return payload["mean_pooled"].float()


def compute_v2_scalars(v2_sequences: dict[str, str], ref_v2_embedding: torch.Tensor) -> dict[str, dict[str, float]]:
    unique_sequences = {}
    for key, seq in v2_sequences.items():
        unique_sequences.setdefault(seq, []).append(key)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model = model.to(device).eval()

    ref_emb = ref_v2_embedding
    ref_norm = torch.norm(ref_emb).item()
    out = {}
    for idx, seq in enumerate(unique_sequences, 1):
        _, _, batch_tokens = batch_converter([(f"query_v2_{idx}", seq)])
        batch_tokens = batch_tokens.to(device)
        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[33], return_contacts=False)
        token_repr = results["representations"][33]
        emb = token_repr[0, 1:len(seq) + 1, :].mean(dim=0).cpu()
        delta = emb - ref_emb
        cosine = float(torch.dot(emb, ref_emb) / max(torch.norm(emb).item() * ref_norm, 1e-8))
        scalars = {
            "v2_ref_cosine": cosine,
            "v2_delta_l2": float(torch.norm(delta).item()),
        }
        for key in unique_sequences[seq]:
            out[key] = scalars
    return out


def build_query_rows(
    query_records: list[dict],
    mechanism_meta: dict,
    selected_feature_sets: dict[str, set[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _, ref_seq, ref_proteins, cds_features = load_reference_context()
    union_feature_cols = selected_feature_sets["union"]
    mutation_by_protein = mechanism_meta["feature_blocks"]["mutation_by_protein"]
    window_mutation_by_window = mechanism_meta["feature_blocks"]["window_mutation_by_window"]

    rows = []
    protein_rows = []
    window_rows = []
    v2_sequences = {}

    for rec in query_records:
        raw_seq = rec["raw_sequence"]
        offset = infer_circular_offset(ref_seq, raw_seq)
        rotated_seq = circular_rotate(raw_seq, offset)
        ref_aln, query_aln = align_ref_to_query(ref_seq, rotated_seq)
        ref_to_query = build_ref_to_query_map(ref_aln, query_aln)
        genome_ref_identity = aligned_identity(ref_aln, query_aln)

        feature_row = {
            "group": rec["group"],
            "record_id": rec["record_id"],
            "phenotype": "query_unknown",
            "label_escape": -1,
            "rotation_offset": offset,
            "genome_length": len(raw_seq),
            "genome_ref_identity": genome_ref_identity,
            "cluster_id": "query_cluster",
        }
        protein_tokens = {}

        for protein in NON_VALIDATED_FEATURE_PROTEINS:
            nt_seq = extract_sequence_for_feature(rotated_seq, cds_features[protein], ref_to_query)
            aa_seq = str(Seq(nt_seq).translate(to_stop=True))
            tokens = mutation_tokens(ref_proteins[protein], aa_seq)
            protein_tokens[protein] = tokens
            feature_row[f"prot_{protein}_aa_length"] = len(aa_seq)
            feature_row[f"prot_{protein}_ref_identity"] = (
                0.0 if not aa_seq else len([1 for a, b in zip(ref_proteins[protein], aa_seq) if a == b]) / max(min(len(ref_proteins[protein]), len(aa_seq)), 1)
            )
            feature_row[f"prot_{protein}_mutation_count"] = len(tokens)
            protein_rows.append(
                {
                    "group": rec["group"],
                    "record_id": rec["record_id"],
                    "protein": protein,
                    "aa_length": len(aa_seq),
                    "ref_identity": feature_row[f"prot_{protein}_ref_identity"],
                    "mutation_count": len(tokens),
                    "sequence": aa_seq,
                }
            )
            if protein == "V2":
                v2_sequences[f"{rec['group']}|{rec['record_id']}"] = aa_seq

        for protein in VALIDATED_FEATURE_PROTEINS:
            cfg = VALIDATED_TARGETS[protein]
            try:
                best = find_best_orf(
                    rotated_seq,
                    ref_proteins[protein],
                    start=cfg["start"],
                    end=cfg["end"],
                    strand=cfg["strand"],
                    flank=cfg["flank"],
                    min_aa=cfg["min_aa"],
                    protein=protein,
                )
                aa_seq = best.peptide
                ref_identity = best.orf_aa_identity
                orf_classification = "validated_best_orf"
            except RuntimeError:
                nt_seq = extract_sequence_for_feature(rotated_seq, cds_features[protein], ref_to_query)
                aa_seq = str(Seq(nt_seq).translate(to_stop=True))
                ref_identity = aa_identity(ref_proteins[protein], aa_seq)
                orf_classification = "fallback_mapped_reference_cds"
            tokens = mutation_tokens(ref_proteins[protein], aa_seq)
            protein_tokens[protein] = tokens
            feature_row[f"prot_{protein}_aa_length"] = len(aa_seq)
            feature_row[f"prot_{protein}_ref_identity"] = ref_identity
            feature_row[f"prot_{protein}_mutation_count"] = len(tokens)
            protein_rows.append(
                {
                    "group": rec["group"],
                    "record_id": rec["record_id"],
                    "protein": protein,
                    "aa_length": len(aa_seq),
                    "ref_identity": ref_identity,
                    "mutation_count": len(tokens),
                    "orf_classification": orf_classification,
                    "sequence": aa_seq,
                }
            )

        for protein, cols in mutation_by_protein.items():
            token_set = set(protein_tokens.get(protein, []))
            for col in cols:
                token = col.replace(f"mut_{protein}_", "", 1)
                feature_row[col] = 1 if token in {safe_name(t) for t in token_set} else 0

        for window_name, window_info in WINDOW_DEFINITIONS.items():
            intervals = window_info["intervals"]
            ref_window = reference_window_sequence(ref_seq, intervals)
            query_window = extract_window_sequence(rotated_seq, ref_to_query, intervals)
            window_tokens = []
            indel_count = 0
            for start_ref, end_ref in intervals:
                ref_piece = ref_seq[start_ref - 1:end_ref]
                query_piece = extract_interval(rotated_seq, ref_to_query, start_ref, end_ref)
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
                    f"{window_name}_identity_minus_genome": ref_identity - genome_ref_identity,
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
            for col in window_mutation_by_window.get(window_name, []):
                token = col.replace(f"mut_{window_name}_", "", 1)
                feature_row[col] = 1 if token in {safe_name(t) for t in window_tokens} else 0
            window_rows.append(
                {
                    "group": rec["group"],
                    "record_id": rec["record_id"],
                    "window": window_name,
                    "nt_length": len(query_window),
                    "ref_identity": ref_identity,
                    "mutation_count": mut_count,
                    "indel_count": indel_count,
                    "gc_content": gc_content(query_window),
                    "sequence": query_window,
                }
            )

        feature_row["win_ir_identity_gap"] = feature_row["win_ir_full_ref_identity"] - feature_row["win_v1_c3_junction_ref_identity"]
        feature_row["win_ir_promoter_asymmetry"] = feature_row["win_v1_promoter_ref_identity"] - feature_row["win_rep_promoter_ref_identity"]
        feature_row["win_ir_mutation_gap"] = feature_row["win_ir_full_mutation_count"] - feature_row["win_v1_c3_junction_mutation_count"]

        rows.append(feature_row)

    ref_v2_embedding = load_ref_v2_embedding()
    v2_scalars = compute_v2_scalars(v2_sequences, ref_v2_embedding)
    for row in rows:
        row.update(v2_scalars[f"{row['group']}|{row['record_id']}"])

    dataset = pd.DataFrame(rows)
    for col in union_feature_cols:
        if col not in dataset.columns:
            dataset[col] = 0.0
    dataset = dataset.fillna(0.0)
    return dataset, pd.DataFrame(protein_rows), pd.DataFrame(window_rows)


def augment_with_support_audit(dataset: pd.DataFrame, combined: pd.DataFrame) -> pd.DataFrame:
    import train_escape_subtype_models as mech  # noqa: WPS433
    import build_unresolved_route_support_audit as audit  # noqa: WPS433

    internal_dataset, metadata = mech.load_inputs()
    internal_dataset = internal_dataset.copy()
    internal_dataset["route_label"] = internal_dataset["group"].map(audit.map_group_to_route)

    trained = audit.fit_selected_models(internal_dataset, metadata)

    ext_features = dataset.copy()
    ext_features["cohort"] = "query_fasta"

    stage1_scores = audit.score_task_models(trained["stage1"], ext_features, "stage1_prob", "stage1_pred")
    stage2_scores = audit.score_task_models(trained["stage2"], ext_features, "stage2_prob", "stage2_pred")
    route_support_df, _ = audit.compute_knn_route_support(
        train_df=internal_dataset[["group", "record_id", "route_label", *trained["stage2"]["feature_cols"]]].copy(),
        external_df=ext_features[["cohort", "record_id", *trained["stage2"]["feature_cols"]]].copy(),
        feature_cols=trained["stage2"]["feature_cols"],
    )

    audited = combined.copy()
    audited["cohort"] = "query_fasta"
    audited["pred_route_call"] = audited["route_call"]
    audited = (
        audited
        .merge(stage1_scores, on=["cohort", "record_id"], how="left")
        .merge(stage2_scores, on=["cohort", "record_id"], how="left")
        .merge(route_support_df, on=["cohort", "record_id"], how="left")
    )
    audited = audit.add_support_logic(audited)
    return audited.drop(columns=["cohort"])


def write_single_report(
    row: pd.Series,
    protein_df: pd.DataFrame,
    general_contrib: pd.DataFrame | None,
    kg3_contrib: pd.DataFrame | None,
    subtype_contrib: pd.DataFrame | None,
    report_suffix: str = "",
) -> Path:
    slug = f"{row['group']}__{row['record_id']}"
    out_path = QUERY_OUTPUT_DIR / f"{slug}{report_suffix}.md"
    proteins = protein_df[(protein_df["group"] == row["group"]) & (protein_df["record_id"] == row["record_id"])].copy()
    lines = [
        "# Query FASTA Route-Specific Inference",
        "",
        f"- Group label: `{row['group']}`",
        f"- Record ID: `{row['record_id']}`",
        f"- Genome ref identity: `{float(row['genome_ref_identity']):.4f}`",
        f"- Rotation offset: `{int(row['rotation_offset'])}`",
        f"- prob_escape_general: `{float(row['prob_escape_general']):.4f}`",
        f"- prob_escape_kg3_route: `{float(row['prob_escape_kg3_route']):.4f}`",
        f"- prob_subtype_kg3_like: `{float(row['prob_subtype_kg3_like']):.4f}`",
        f"- prob_escape_any: `{float(row['prob_escape_any']):.4f}`",
        f"- route_preference: `{row['route_preference']}`",
        f"- abstention_policy: `{row['abstention_policy']}`",
        f"- abstention_policy_canonical: `{row.get('abstention_policy_canonical', row['abstention_policy'])}`",
        f"- abstention_policy_requested: `{row.get('abstention_policy_requested', row['abstention_policy'])}`",
        f"- route_call: `{row['route_call']}`",
        f"- route_call_locked_default: `{row['route_call_locked_default']}`",
        f"- route_call_sensitivity_margin020_escape070: `{row.get('route_call_sensitivity_margin020_escape070', row['route_call_review_margin020_escape070'])}`",
        f"- route_call_abstain_only_margin020_escape070: `{row['route_call_abstain_only_margin020_escape070']}`",
        f"- route_reliability_state: `{row['route_reliability_state']}`",
        f"- route_assignment_reason: `{row['route_assignment_reason']}`",
        f"- legacy_route_call: `{row['legacy_route_call']}`",
    ]
    if "audit_support_state" in row.index:
        lines.extend(
            [
                f"- audit_support_state: `{row['audit_support_state']}`",
                f"- audit_route_tilt: `{row['audit_route_tilt']}`",
                f"- stage1_family_agreement: `{row['stage1_family_agreement']}`",
                f"- stage2_family_agreement: `{row['stage2_family_agreement']}`",
                f"- route_space_nn_distance: `{float(row['route_space_nn_distance']):.4f}`",
                f"- route_space_topk_majority_route: `{row['route_space_topk_majority_route']}`",
                f"- route_space_topk_majority_fraction: `{float(row['route_space_topk_majority_fraction']):.4f}`",
                f"- unresolved_support_reason: `{row['unresolved_support_reason']}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Protein Summary",
            "",
            "| Protein | Length | Ref identity | Mutation count |",
            "|---|---:|---:|---:|",
        ]
    )
    for rec in proteins.sort_values("protein").itertuples(index=False):
        lines.append(f"| {rec.protein} | {rec.aa_length} | {rec.ref_identity:.4f} | {rec.mutation_count} |")

    def add_contrib_block(title: str, contrib: pd.DataFrame | None) -> None:
        if contrib is None:
            return
        lines.extend(["", f"## {title}", "", "| Feature | Contribution |", "|---|---:|"])
        for rec in contrib.head(12).itertuples(index=False):
            lines.append(f"| {rec.feature} | {rec.contribution:.4f} |")

    add_contrib_block("General Escape Expert", general_contrib)
    add_contrib_block("KG3 Route Expert", kg3_contrib)
    add_contrib_block("Subtype Expert", subtype_contrib)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run route-specific escape inference from query genome FASTA.")
    parser.add_argument("--fasta", required=True, help="Path to a FASTA file containing one or more TYLCV genomes.")
    parser.add_argument("--group-label", help="Override group label for all query records.")
    parser.add_argument(
        "--abstention-policy",
        default="locked_default",
        choices=ABSTENTION_POLICIES,
        help="Route-call abstention policy to apply after scoring.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    requested_policy = args.abstention_policy
    canonical_policy = canonicalize_policy(requested_policy)

    fasta_path = Path(args.fasta)
    query_records = parse_query_records(fasta_path, args.group_label)
    mechanism_meta = load_mechanism_metadata()
    selected_feature_sets = load_selected_feature_columns()
    dataset, protein_df, window_df = build_query_rows(query_records, mechanism_meta, selected_feature_sets)

    general_model, general_meta = load_artifact(STAGE1_DIR, "best_group_pair_holdout_model")
    subtype_model, subtype_meta = load_artifact(STAGE2_DIR, "best_escape_cluster_5fold_model")
    kg3_model, kg3_meta = load_artifact(STAGE3_DIR, "best_kg3_escape_cluster_5fold_model")

    general_scored = score_model(dataset, general_model, general_meta, "prob_escape_general")
    subtype_scored = score_model(dataset, subtype_model, subtype_meta, "prob_subtype_kg3_like")
    kg3_scored = score_model(dataset, kg3_model, kg3_meta, "prob_escape_kg3_route")
    combined = combine_scores(
        dataset,
        general_scored,
        subtype_scored,
        kg3_scored,
        abstention_policy=canonical_policy,
    )
    combined = (
        dataset[["group", "record_id", "genome_ref_identity", "rotation_offset"]]
        .merge(combined, on=["group", "record_id"], how="right")
    )
    combined = augment_with_support_audit(dataset, combined)
    combined["abstention_policy_canonical"] = canonical_policy
    combined["abstention_policy_requested"] = requested_policy

    slug = safe_name(fasta_path.stem)
    policy_suffix = "" if requested_policy == "locked_default" else f"__{requested_policy}"
    combined.to_csv(QUERY_OUTPUT_DIR / f"{slug}{policy_suffix}__predictions.tsv", sep="	", index=False)
    protein_df.to_csv(QUERY_OUTPUT_DIR / f"{slug}__protein_summary.tsv", sep="	", index=False)
    window_df.to_csv(QUERY_OUTPUT_DIR / f"{slug}__window_summary.tsv", sep="	", index=False)

    if len(combined) == 1:
        general_contrib = compute_linear_contributions(
            general_model,
            dataset[general_meta["feature_columns"]].to_numpy(dtype=float),
            general_meta["feature_columns"],
        )
        kg3_contrib = compute_linear_contributions(
            kg3_model,
            dataset[kg3_meta["feature_columns"]].to_numpy(dtype=float),
            kg3_meta["feature_columns"],
        )
        subtype_contrib = compute_linear_contributions(
            subtype_model,
            dataset[subtype_meta["feature_columns"]].to_numpy(dtype=float),
            subtype_meta["feature_columns"],
        )
        report_path = write_single_report(
            combined.iloc[0],
            protein_df,
            general_contrib,
            kg3_contrib,
            subtype_contrib,
            report_suffix=policy_suffix,
        )
        print(f"Wrote report to {report_path}")

    print(f"Wrote predictions to {QUERY_OUTPUT_DIR / f'{slug}{policy_suffix}__predictions.tsv'}")
    print(f"Records: {len(combined)}")
    print(f"abstention_policy_canonical={canonical_policy}")
    print(f"abstention_policy_requested={requested_policy}")


if __name__ == "__main__":
    main()
