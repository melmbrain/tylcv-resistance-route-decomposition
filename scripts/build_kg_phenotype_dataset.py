#!/usr/bin/env python3
"""
Build isolate-level KG escape phenotype dataset.
"""

from __future__ import annotations

import io
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from Bio import SeqIO, pairwise2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRain_RESULTS_DIR = PROJECT_ROOT / "results" / "kg_strain_analysis"
VALIDATION_DIR = PROJECT_ROOT / "results" / "kg_orf_validation"
OUTPUT_DIR = PROJECT_ROOT / "results" / "kg_phenotype_model"
GENOME_DIR = STRain_RESULTS_DIR / "genomes"
PROTEIN_FASTA_DIR = STRain_RESULTS_DIR / "proteins" / "fasta"
REF_GENBANK_PATH = PROJECT_ROOT / "data" / "TYLCV" / "NC_004005.1.txt"

TARGET_PROTEINS = ["V2", "CP", "C2", "C3", "C4", "REP"]
VALIDATED_PROTEINS = {"C4", "REP"}
MUTATION_FEATURE_PROTEINS = ["V2", "C4", "REP"]
KMER_K = 4
CLUSTER_KMER_K = 8
CLUSTER_JACCARD_THRESHOLD = 0.985
MUTATION_MIN_FREQ = 3
MAX_MUT_FEATURES_PER_PROTEIN = 40


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {item: item for item in items}
        self.rank = {item: 0 for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip("_"))


def load_reference_proteins() -> dict[str, str]:
    record = SeqIO.read(io.StringIO(REF_GENBANK_PATH.read_text(encoding="utf-8")), "genbank")
    ref = {}
    for feat in record.features:
        if feat.type != "CDS" or "gene" not in feat.qualifiers:
            continue
        gene = feat.qualifiers["gene"][0].upper()
        if gene in TARGET_PROTEINS:
            ref[gene] = str(feat.extract(record.seq).translate(to_stop=True))
    return ref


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


def read_protein_sequence(group: str, record_id: str, protein: str) -> str:
    fasta_path = PROTEIN_FASTA_DIR / f"{safe_name(group)}__{safe_name(record_id)}__{protein}.fasta"
    return str(next(SeqIO.parse(fasta_path, "fasta")).seq)


def kmer_columns(k: int) -> list[str]:
    return ["".join(chars) for chars in itertools.product("ACGT", repeat=k)]


def kmer_frequencies(seq: str, k: int) -> dict[str, float]:
    cols = kmer_columns(k)
    counts = {kmer: 0 for kmer in cols}
    total = 0
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i + k]
        if set(kmer) <= {"A", "C", "G", "T"}:
            counts[kmer] += 1
            total += 1
    if total == 0:
        return {f"genome_kmer_{k}_{kmer}": 0.0 for kmer in cols}
    return {f"genome_kmer_{k}_{kmer}": counts[kmer] / total for kmer in cols}


def kmer_set(seq: str, k: int) -> set[str]:
    return {seq[i:i + k] for i in range(len(seq) - k + 1) if set(seq[i:i + k]) <= {"A", "C", "G", "T"}}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def build_clusters(sequence_map: dict[str, str], k: int, threshold: float) -> tuple[dict[str, str], list[dict]]:
    ids = sorted(sequence_map)
    uf = UnionFind(ids)
    sets = {record_id: kmer_set(seq, k) for record_id, seq in sequence_map.items()}
    for i, left in enumerate(ids):
        for right in ids[i + 1:]:
            if jaccard(sets[left], sets[right]) >= threshold:
                uf.union(left, right)
    groups = defaultdict(list)
    for record_id in ids:
        groups[uf.find(record_id)].append(record_id)
    cluster_items = sorted(groups.values(), key=lambda members: (-len(members), members[0]))
    record_to_cluster = {}
    summary_rows = []
    for idx, members in enumerate(cluster_items, 1):
        cluster_id = f"cluster_{idx:03d}"
        for member in members:
            record_to_cluster[member] = cluster_id
        summary_rows.append(
            {
                "cluster_id": cluster_id,
                "n_members": len(members),
                "members": ",".join(members),
            }
        )
    return record_to_cluster, summary_rows


def write_tsv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, sep="\t", index=False)


def main() -> None:
    ensure_dirs()
    ref_proteins = load_reference_proteins()

    manifest = pd.read_csv(STRain_RESULTS_DIR / "strain_manifest.tsv", sep="\t")
    protein_summary = pd.read_csv(STRain_RESULTS_DIR / "viral_protein_summary.tsv", sep="\t")
    validated_orfs = pd.read_csv(VALIDATION_DIR / "rep_c4_orf_validation_detailed.tsv", sep="\t")
    validated_ppi = pd.read_csv(VALIDATION_DIR / "ppi_validated_rep_c4" / "validated_rep_c4_predictions.tsv", sep="\t")
    original_ppi = pd.read_csv(STRain_RESULTS_DIR / "viral_host_predictions.tsv", sep="\t")

    records = []
    genome_sequences = {}
    for row in manifest.itertuples(index=False):
        genome_seq = str(next(SeqIO.parse(GENOME_DIR / f"{safe_name(row.group)}__{safe_name(row.record_id)}.fasta", "fasta")).seq).upper()
        genome_sequences[row.record_id] = genome_seq
        base = {
            "group": row.group,
            "record_id": row.record_id,
            "phenotype": row.phenotype,
            "label_escape": int(row.escape),
            "label_symptomatic": int(row.symptomatic),
            "is_recombinant": 1 if row.group == "REC" else 0,
            "genome_length": int(row.raw_length),
            "genome_ref_identity": float(row.ref_identity),
        }
        base.update(kmer_frequencies(genome_seq, KMER_K))
        records.append(base)

    dataset = pd.DataFrame(records)
    cluster_map, cluster_summary = build_clusters(genome_sequences, CLUSTER_KMER_K, CLUSTER_JACCARD_THRESHOLD)
    dataset["cluster_id"] = dataset["record_id"].map(cluster_map)
    write_tsv(OUTPUT_DIR / "cluster_summary.tsv", pd.DataFrame(cluster_summary))

    protein_sequences = {}
    protein_numeric = defaultdict(dict)
    mutation_counts = defaultdict(Counter)
    mutation_tokens_by_record = defaultdict(list)

    summary_pivot = {}
    for row in protein_summary.itertuples(index=False):
        if row.protein in VALIDATED_PROTEINS:
            continue
        key = (row.group, row.record_id, row.protein)
        seq = read_protein_sequence(row.group, row.record_id, row.protein)
        protein_sequences[key] = seq
        tokens = mutation_tokens(ref_proteins[row.protein], seq)
        mutation_tokens_by_record[key] = tokens
        summary_pivot[key] = {
            f"prot_{row.protein}_aa_length": int(row.aa_length),
            f"prot_{row.protein}_ref_identity": float(row.protein_ref_identity),
            f"prot_{row.protein}_mutation_count": len(tokens),
        }

    for row in validated_orfs.itertuples(index=False):
        key = (row.group, row.record_id, row.protein)
        seq = row.best_orf_peptide
        protein_sequences[key] = seq
        tokens = mutation_tokens(ref_proteins[row.protein], seq)
        mutation_tokens_by_record[key] = tokens
        summary_pivot[key] = {
            f"prot_{row.protein}_aa_length": int(row.best_orf_length),
            f"prot_{row.protein}_ref_identity": float(row.best_orf_identity),
            f"prot_{row.protein}_mutation_count": len(tokens),
        }

    for (group, record_id, protein), tokens in mutation_tokens_by_record.items():
        if protein in MUTATION_FEATURE_PROTEINS:
            mutation_counts[protein].update(tokens)

    selected_mutations = {}
    for protein, counter in mutation_counts.items():
        chosen = [token for token, count in counter.most_common() if count >= MUTATION_MIN_FREQ][:MAX_MUT_FEATURES_PER_PROTEIN]
        selected_mutations[protein] = chosen

    feature_rows = []
    for row in dataset.itertuples(index=False):
        features = {}
        for protein in TARGET_PROTEINS:
            summary = summary_pivot.get((row.group, row.record_id, protein))
            if summary is None:
                summary = {
                    f"prot_{protein}_aa_length": 0,
                    f"prot_{protein}_ref_identity": 0.0,
                    f"prot_{protein}_mutation_count": 0,
                }
            features.update(summary)
            if protein in selected_mutations:
                tokens = set(mutation_tokens_by_record.get((row.group, row.record_id, protein), []))
                for token in selected_mutations[protein]:
                    features[f"mut_{protein}_{safe_name(token)}"] = 1 if token in tokens else 0
        feature_rows.append(
            {
                "group": row.group,
                "record_id": row.record_id,
                **features,
            }
        )
    feature_df = pd.DataFrame(feature_rows)
    dataset = dataset.merge(feature_df, on=["group", "record_id"], how="left")

    ppi_rows = []
    for row in original_ppi.itertuples(index=False):
        if row.viral_protein in VALIDATED_PROTEINS:
            continue
        ppi_rows.append(
            {
                "group": row.group,
                "record_id": row.record_id,
                "protein": row.viral_protein,
                "host_protein": row.host_protein,
                "probability_mean": float(row.probability_mean),
            }
        )
    for row in validated_ppi.itertuples(index=False):
        ppi_rows.append(
            {
                "group": row.group,
                "record_id": row.record_id,
                "protein": row.protein,
                "host_protein": row.host_protein,
                "probability_mean": float(row.probability_mean),
            }
        )
    ppi_df = pd.DataFrame(ppi_rows)
    ppi_df["feature_name"] = ppi_df.apply(lambda r: f"ppi_{r['protein']}_{safe_name(r['host_protein'])}", axis=1)
    ppi_pivot = ppi_df.pivot_table(
        index=["group", "record_id"],
        columns="feature_name",
        values="probability_mean",
        aggfunc="mean",
    ).reset_index()
    dataset = dataset.merge(ppi_pivot, on=["group", "record_id"], how="left")

    dataset = dataset.fillna(0.0)

    genome_numeric_cols = ["is_recombinant", "genome_length", "genome_ref_identity"]
    genome_kmer_cols = sorted([col for col in dataset.columns if col.startswith("genome_kmer_")])
    protein_summary_by_protein = {
        protein: [
            f"prot_{protein}_aa_length",
            f"prot_{protein}_ref_identity",
            f"prot_{protein}_mutation_count",
        ]
        for protein in TARGET_PROTEINS
    }
    protein_summary_cols = [col for cols in protein_summary_by_protein.values() for col in cols]
    mutation_by_protein = {
        protein: sorted([col for col in dataset.columns if col.startswith(f"mut_{protein}_")])
        for protein in MUTATION_FEATURE_PROTEINS
    }
    mutation_cols = [col for cols in mutation_by_protein.values() for col in cols]
    ppi_by_protein = {
        protein: sorted([col for col in dataset.columns if col.startswith(f"ppi_{protein}_")])
        for protein in TARGET_PROTEINS
    }
    ppi_cols = [col for cols in ppi_by_protein.values() for col in cols]

    id_cols = ["group", "record_id", "phenotype", "label_escape", "label_symptomatic", "cluster_id"]
    feature_cols = genome_numeric_cols + genome_kmer_cols + protein_summary_cols + mutation_cols + ppi_cols
    dataset = dataset[id_cols + feature_cols].sort_values(["group", "record_id"]).reset_index(drop=True)
    write_tsv(OUTPUT_DIR / "phenotype_dataset.tsv", dataset)

    mutation_summary_rows = []
    for protein, tokens in selected_mutations.items():
        for token in tokens:
            mutation_summary_rows.append(
                {
                    "protein": protein,
                    "token": token,
                    "count": int(mutation_counts[protein][token]),
                    "feature_name": f"mut_{protein}_{safe_name(token)}",
                }
            )
    write_tsv(OUTPUT_DIR / "selected_mutation_features.tsv", pd.DataFrame(mutation_summary_rows))

    metadata = {
        "label_col": "label_escape",
        "id_cols": id_cols,
        "feature_blocks": {
            "genome_numeric": genome_numeric_cols,
            "genome_kmer": genome_kmer_cols,
            "protein_summary": protein_summary_cols,
            "protein_summary_by_protein": protein_summary_by_protein,
            "mutation": mutation_cols,
            "mutation_by_protein": mutation_by_protein,
            "ppi": ppi_cols,
            "ppi_by_protein": ppi_by_protein,
            "all_features": feature_cols,
        },
        "proteins": TARGET_PROTEINS,
        "mutation_feature_proteins": MUTATION_FEATURE_PROTEINS,
        "cluster_config": {
            "kmer_k": CLUSTER_KMER_K,
            "jaccard_threshold": CLUSTER_JACCARD_THRESHOLD,
        },
        "n_rows": int(len(dataset)),
        "n_escape": int(dataset["label_escape"].sum()),
        "n_wild": int((1 - dataset["label_escape"]).sum()),
        "n_clusters": int(dataset["cluster_id"].nunique()),
        "group_counts": dataset.groupby("group").size().to_dict(),
    }
    (OUTPUT_DIR / "feature_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote phenotype dataset to {OUTPUT_DIR}")
    print(f"Rows: {len(dataset)} | Features: {len(feature_cols)} | Clusters: {dataset['cluster_id'].nunique()}")


if __name__ == "__main__":
    main()
