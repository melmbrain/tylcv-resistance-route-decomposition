#!/usr/bin/env python3
"""
Build V1(CP)/C4 amino-acid and genome-nucleotide difference tables.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore", message=".*pairwise2.*")

from Bio import SeqIO, pairwise2  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STRAIN_DIR = PROJECT_ROOT / "results" / "kg_strain_analysis"
GENOME_DIR = STRAIN_DIR / "genomes"
PROTEIN_FASTA_DIR = STRAIN_DIR / "proteins" / "fasta"
STRAIN_MANIFEST = STRAIN_DIR / "strain_manifest.tsv"
REF_GENBANK = PROJECT_ROOT / "data" / "TYLCV" / "NC_004005.1.txt"
DEFAULT_OUT = PROJECT_ROOT.parent / "분석한것" / "KG" / "KG_genetic_protein_differences_2026-06_Final" / "04_v1_c4_alignment_211"
GROUP_ORDER = ("KG1", "KG2", "KG3", "KG4,5", "REC")
WILD_GROUPS = {"KG1", "KG2"}
SYMPTOMATIC_GROUPS = {"KG3", "KG4,5", "REC"}


@dataclass(frozen=True)
class Target:
    key: str
    display: str
    protein_file_name: str
    ref_gene: str
    nt_start: int
    nt_end: int
    strand: int
    description: str


TARGETS = (
    Target(
        key="V1_CP",
        display="V1/CP",
        protein_file_name="CP",
        ref_gene="CP",
        nt_start=315,
        nt_end=1091,
        strand=1,
        description="V1/coat protein coding region, plus-strand genome coordinates 315..1091",
    ),
    Target(
        key="C4",
        display="C4",
        protein_file_name="C4",
        ref_gene="C4",
        nt_start=2178,
        nt_end=2471,
        strand=-1,
        description="C4 coding region, plus-strand genome coordinates 2178..2471; protein is translated from reverse complement",
    ),
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip("_"))


def read_fasta_sequence(path: Path) -> str:
    return str(next(SeqIO.parse(path, "fasta")).seq).upper()


def load_reference() -> tuple[str, dict[str, str]]:
    record = SeqIO.read(io.StringIO(REF_GENBANK.read_text(encoding="utf-8")), "genbank")
    ref_seq = str(record.seq).upper()
    ref_aa: dict[str, str] = {}
    for feature in record.features:
        if feature.type != "CDS" or "gene" not in feature.qualifiers:
            continue
        gene = feature.qualifiers["gene"][0].upper()
        translation = feature.qualifiers.get("translation", [""])[0].replace("\n", "")
        if gene == "CP":
            ref_aa["V1_CP"] = translation
        elif gene == "C4":
            ref_aa["C4"] = translation
    return ref_seq, ref_aa


def global_alignment(ref_seq: str, query_seq: str):
    aln = pairwise2.align.localms(ref_seq, query_seq, 2, -1, -8, -0.5, one_alignment_only=True)
    if not aln:
        raise RuntimeError("Local alignment failed")
    return aln[0]


def build_ref_to_query_map(ref_seq: str, query_seq: str) -> dict[int, int | None]:
    aln = global_alignment(ref_seq, query_seq)
    mapping: dict[int, int | None] = {}
    ref_pos = 0
    query_pos = 0
    for ref_char, query_char in zip(aln.seqA, aln.seqB):
        if ref_char != "-":
            ref_pos += 1
        if query_char != "-":
            query_pos += 1
        if ref_char != "-":
            mapping[ref_pos] = query_pos if query_char != "-" else None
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
    raise RuntimeError(f"Unable to resolve mapped coordinate for reference position {ref_pos}")


def extract_genome_interval(query_seq: str, mapping: dict[int, int | None], start_ref: int, end_ref: int) -> str:
    start_q = resolve_query_pos(mapping, start_ref, +1)
    end_q = resolve_query_pos(mapping, end_ref, -1)
    return query_seq[start_q - 1:end_q]


def flush_insertion(tokens: list[str], insertion_pos: int | None, insertion_seq: str) -> tuple[int | None, str]:
    if insertion_pos is not None and insertion_seq:
        tokens.append(f"ins{insertion_pos}{insertion_seq}")
    return None, ""


def compare_sequences(ref_seq: str, query_seq: str, position_offset: int = 0) -> dict[str, object]:
    aln = global_alignment(ref_seq, query_seq)
    ref_pos = 0
    tokens: list[str] = []
    marks: list[str] = []
    insertion_pos: int | None = None
    insertion_seq = ""
    for ref_char, query_char in zip(aln.seqA, aln.seqB):
        if ref_char == "-" and query_char != "-":
            pos = position_offset + ref_pos + 1
            if insertion_pos == pos:
                insertion_seq += query_char
            else:
                insertion_pos, insertion_seq = flush_insertion(tokens, insertion_pos, insertion_seq)
                insertion_pos = pos
                insertion_seq = query_char
            continue

        insertion_pos, insertion_seq = flush_insertion(tokens, insertion_pos, insertion_seq)
        if ref_char != "-":
            ref_pos += 1
            pos = position_offset + ref_pos
            if query_char == "-":
                tokens.append(f"{ref_char}{pos}del")
                marks.append("-")
            elif ref_char == query_char:
                marks.append(".")
            else:
                tokens.append(f"{ref_char}{pos}{query_char}")
                marks.append(query_char)
    flush_insertion(tokens, insertion_pos, insertion_seq)
    return {
        "tokens": tokens,
        "mutation_string": ",".join(tokens),
        "mutation_count": len(tokens),
        "marked": "".join(marks),
    }


def consensus_sequence(sequences: list[str], tie_ref: str) -> tuple[str, dict[int, int], int]:
    if not sequences:
        return "", {}, 0
    length_counts = Counter(len(seq) for seq in sequences)
    modal_length = sorted(length_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    modal_sequences = [seq for seq in sequences if len(seq) == modal_length]
    consensus: list[str] = []
    ambiguous = 0
    for idx in range(modal_length):
        counts = Counter(seq[idx] for seq in modal_sequences)
        best_count = max(counts.values())
        best_chars = sorted(char for char, count in counts.items() if count == best_count)
        if len(best_chars) > 1:
            ambiguous += 1
        if idx < len(tie_ref) and tie_ref[idx] in best_chars:
            consensus.append(tie_ref[idx])
        else:
            consensus.append(best_chars[0])
    return "".join(consensus), dict(sorted(length_counts.items())), ambiguous


def mutation_position(token: str) -> int | None:
    match = re.search(r"(\d+)", token)
    return int(match.group(1)) if match else None


def mutation_sort_key(token: str) -> tuple[int, str]:
    return mutation_position(token) or 999999, token


def position_ranges(positions: list[int]) -> str:
    if not positions:
        return ""
    positions = sorted(set(positions))
    out = []
    start = prev = positions[0]
    for pos in positions[1:]:
        if pos == prev + 1:
            prev = pos
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = pos
    out.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(out)


def mutation_positions(tokens: list[str]) -> list[int]:
    return [pos for token in tokens if (pos := mutation_position(token)) is not None]


def format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def sort_key_group(group: str) -> tuple[int, str]:
    return (GROUP_ORDER.index(group) if group in GROUP_ORDER else 999, group)


def nt_region_label(target: Target, genome_position: int) -> str:
    if target.strand == 1:
        cds_pos = genome_position - target.nt_start + 1
    else:
        cds_pos = target.nt_end - genome_position + 1
    if cds_pos < 1:
        return "outside"
    start = ((cds_pos - 1) // 90) * 90 + 1
    end = min(start + 89, target.nt_end - target.nt_start + 1)
    return f"CDS_nt_{start}-{end}"


def aa_region_label(aa_position: int, aa_length: int) -> str:
    start = ((aa_position - 1) // 30) * 30 + 1
    end = min(start + 29, aa_length)
    return f"aa_{start}-{end}"


def coding_position(target: Target, genome_position: int) -> int:
    if target.strand == 1:
        return genome_position - target.nt_start + 1
    return target.nt_end - genome_position + 1


def kg_role(group: str) -> str:
    if group in WILD_GROUPS:
        return "wild_like_ty1_symptomless"
    if group in SYMPTOMATIC_GROUPS:
        return "symptomatic_escape"
    return "unclassified"


def load_all_sequences_from_combined(fasta_path: Path) -> dict[str, str]:
    seqs = {}
    for record in SeqIO.parse(fasta_path, "fasta"):
        # headers are like >KG1__JN680149.1 isolate=JNU year=2010 label=Symptomless
        # extract group and record_id from the first part
        parts = record.id.split("__")
        if len(parts) >= 2:
            group = parts[0]
            record_id = parts[1]
            seqs[f"{group}__{record_id}"] = str(record.seq).upper()
    return seqs


def build_rows(ref_seq: str) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, str], dict[str, str]]:
    manifest = read_tsv(PROJECT_ROOT / "results" / "kg_211_update_2026-06-02" / "kg_211_update_publication_harmonized_manifest.tsv")
    combined_fasta_path = PROJECT_ROOT / "results" / "kg_211_update_2026-06-02" / "kg_211_update_accessions.fasta"
    all_seqs = load_all_sequences_from_combined(combined_fasta_path)
    
    aa_rows: list[dict[str, object]] = []
    nt_rows: list[dict[str, object]] = []
    ref_nt = {
        target.key: ref_seq[target.nt_start - 1:target.nt_end]
        for target in TARGETS
    }

    for record in manifest:
        group = record["strain_publication"]
        record_id = record["accession"]
        key = f"{group}__{record_id}"
        if group in ("KG4", "KG5"):
            group = "KG4,5"
        genome_seq = all_seqs.get(key)
        if not genome_seq:
            print(f"Skipping missing genome sequence for {key}")
            continue
            
        genome_seq = genome_seq * 2
        try:
            mapping = build_ref_to_query_map(ref_seq, genome_seq)
        except RuntimeError:
            print(f"Skipping {record_id}: Unable to align")
            continue
            
        for target in TARGETS:
            # We don't have aa sequences directly from combined fasta for the new 18 isolates, we have to translate them ourselves!
            try:
                nt_seq = extract_genome_interval(genome_seq, mapping, target.nt_start, target.nt_end)
            except RuntimeError as e:
                print(f"Skipping {record_id} for {target.key}: {e}")
                continue
                
            from Bio.Seq import Seq
            if target.strand == -1:
                aa_seq = str(Seq(nt_seq).reverse_complement().translate())
            else:
                aa_seq = str(Seq(nt_seq).translate())
            base = {
                "group": group,
                "record_id": record_id,
                "phenotype": record.get("phenotype", ""),
                "escape": record.get("escape", ""),
                "symptomatic": record.get("symptomatic", ""),
                "description": record.get("description", ""),
                "kg_role": kg_role(group),
                "target": target.key,
                "target_label": target.display,
            }
            aa_rows.append({
                **base,
                "sequence_type": "amino_acid",
                "sequence": aa_seq,
                "length": len(aa_seq),
            })
            nt_rows.append({
                **base,
                "sequence_type": "genome_nt",
                "sequence": nt_seq,
                "length": len(nt_seq),
                "genome_interval": f"{target.nt_start}-{target.nt_end}",
                "strand": target.strand,
            })
    ref_aa = load_reference()[1]
    return aa_rows, nt_rows, ref_aa, ref_nt


def allowed_state_label(states: set[str]) -> str:
    return "/".join(sorted(states))


def compare_sequence_to_wild_like_baseline(
    baseline_ref: str,
    query_seq: str,
    allowed_states_by_position: dict[int, set[str]],
    position_offset: int = 0,
) -> dict[str, object]:
    aln = global_alignment(baseline_ref, query_seq)
    ref_pos = 0
    tokens: list[str] = []
    marks: list[str] = []
    insertion_pos: int | None = None
    insertion_seq = ""
    for ref_char, query_char in zip(aln.seqA, aln.seqB):
        if ref_char == "-" and query_char != "-":
            pos = position_offset + ref_pos + 1
            if insertion_pos == pos:
                insertion_seq += query_char
            else:
                insertion_pos, insertion_seq = flush_insertion(tokens, insertion_pos, insertion_seq)
                insertion_pos = pos
                insertion_seq = query_char
            continue

        insertion_pos, insertion_seq = flush_insertion(tokens, insertion_pos, insertion_seq)
        if ref_char != "-":
            ref_pos += 1
            pos = position_offset + ref_pos
            allowed = allowed_states_by_position.get(ref_pos, {ref_char})
            if query_char == "-":
                tokens.append(f"{allowed_state_label(allowed)}{pos}del")
                marks.append("-")
            elif query_char in allowed:
                marks.append(".")
            else:
                tokens.append(f"{allowed_state_label(allowed)}{pos}{query_char}")
                marks.append(query_char)
    flush_insertion(tokens, insertion_pos, insertion_seq)
    return {
        "tokens": tokens,
        "mutation_string": ",".join(tokens),
        "mutation_count": len(tokens),
        "marked": "".join(marks),
    }


def attach_comparisons(
    rows: list[dict[str, object]],
    baseline_ref: dict[str, str],
    allowed_states: dict[str, dict[int, set[str]]],
    offset_by_target: dict[str, int],
) -> None:
    for row in rows:
        target = str(row["target"])
        comparison = compare_sequence_to_wild_like_baseline(
            baseline_ref[target],
            str(row["sequence"]),
            allowed_states[target],
            offset_by_target[target],
        )
        tokens = list(comparison["tokens"])
        row["mutations_vs_wild_like_baseline"] = comparison["mutation_string"]
        row["mutation_count_vs_wild_like_baseline"] = comparison["mutation_count"]
        row["difference_percent_vs_wild_like_baseline"] = round(len(tokens) / max(len(baseline_ref[target]), 1) * 100, 3)
        row["changed_positions_vs_wild_like_baseline"] = position_ranges(mutation_positions(tokens))
        row["marked_vs_wild_like_baseline"] = comparison["marked"]


def build_wild_like_baseline(
    rows: list[dict[str, object]],
    tie_refs: dict[str, str],
) -> tuple[dict[str, str], dict[str, dict[int, set[str]]], list[dict[str, object]]]:
    baseline_ref: dict[str, str] = {}
    allowed_states: dict[str, dict[int, set[str]]] = {}
    summary: list[dict[str, object]] = []
    for target in TARGETS:
        wild_rows = [row for row in rows if row["target"] == target.key and row["group"] in WILD_GROUPS]
        seq, length_counts, ambiguous = consensus_sequence([str(row["sequence"]) for row in wild_rows], tie_refs[target.key])
        baseline_ref[target.key] = seq
        target_allowed = {idx + 1: {char} for idx, char in enumerate(seq)}
        group_consensus: dict[str, str] = {}
        group_lengths: dict[str, dict[int, int]] = {}
        group_ambiguous: dict[str, int] = {}
        for group in sorted(WILD_GROUPS, key=sort_key_group):
            group_rows = [row for row in wild_rows if row["group"] == group]
            group_seq, group_length_counts, group_ambiguous_sites = consensus_sequence(
                [str(row["sequence"]) for row in group_rows],
                tie_refs[target.key],
            )
            group_consensus[group] = group_seq
            group_lengths[group] = group_length_counts
            group_ambiguous[group] = group_ambiguous_sites
            aln = global_alignment(seq, group_seq)
            ref_pos = 0
            for ref_char, group_char in zip(aln.seqA, aln.seqB):
                if ref_char != "-":
                    ref_pos += 1
                    if group_char != "-":
                        target_allowed.setdefault(ref_pos, set()).add(group_char)
        allowed_states[target.key] = target_allowed
        sequence_type = wild_rows[0].get("sequence_type", "") if wild_rows else ""
        variable_positions = [
            position
            for position, states in sorted(target_allowed.items())
            if len(states) > 1
        ]
        display_positions = [
            target.nt_start + position - 1 if sequence_type == "genome_nt" else position
            for position in variable_positions
        ]
        summary.append({
            "target": target.key,
            "target_label": target.display,
            "sequence_type": sequence_type,
            "baseline_groups": ",".join(sorted(WILD_GROUPS, key=sort_key_group)),
            "baseline_definition": "KG1/KG2 Ty-1 symptomless groups; any KG1 or KG2 consensus state is treated as wild-like",
            "wild_like_baseline_length": len(seq),
            "wild_like_length_distribution": json.dumps(length_counts, sort_keys=True),
            "wild_like_ambiguous_sites": ambiguous,
            "wild_like_variable_position_count": len(variable_positions),
            "wild_like_variable_positions": position_ranges(display_positions),
            "wild_like_allowed_states": ";".join(
                f"{allowed_state_label(target_allowed[position])}"
                f"{target.nt_start + position - 1 if sequence_type == 'genome_nt' else position}"
                for position in variable_positions
            ),
            "KG1_consensus": group_consensus.get("KG1", ""),
            "KG2_consensus": group_consensus.get("KG2", ""),
            "KG1_length_distribution": json.dumps(group_lengths.get("KG1", {}), sort_keys=True),
            "KG2_length_distribution": json.dumps(group_lengths.get("KG2", {}), sort_keys=True),
            "KG1_ambiguous_sites": group_ambiguous.get("KG1", ""),
            "KG2_ambiguous_sites": group_ambiguous.get("KG2", ""),
        })
    return baseline_ref, allowed_states, summary


def high_frequency_mutations(rows: list[dict[str, object]], min_freq: float = 0.5) -> str:
    total = len(rows)
    counter: Counter[str] = Counter()
    for row in rows:
        for token in split_mutations(str(row.get("mutations_vs_wild_like_baseline", ""))):
            counter[token] += 1
    return ";".join(
        f"{token}={format_percent(counter[token] / total)}({counter[token]}/{total})"
        for token in sorted(counter, key=mutation_sort_key)
        if total and counter[token] / total >= min_freq
    )


def split_mutations(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()] if value else []


def build_group_summary(
    rows: list[dict[str, object]],
    baseline_ref: dict[str, str],
    allowed_states: dict[str, dict[int, set[str]]],
    tie_refs: dict[str, str],
    sequence_type: str,
    offset_by_target: dict[str, int],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for target in TARGETS:
        for group in GROUP_ORDER:
            group_rows = [row for row in rows if row["target"] == target.key and row["group"] == group]
            if not group_rows:
                continue
            seq, length_counts, ambiguous = consensus_sequence([str(row["sequence"]) for row in group_rows], tie_refs[target.key])
            comparison = compare_sequence_to_wild_like_baseline(
                baseline_ref[target.key],
                seq,
                allowed_states[target.key],
                offset_by_target[target.key],
            )
            tokens = list(comparison["tokens"])
            length = len(baseline_ref[target.key])
            out.append({
                "target": target.key,
                "target_label": target.display,
                "sequence_type": sequence_type,
                "group": group,
                "kg_role": kg_role(group),
                "phenotype": group_rows[0].get("phenotype", ""),
                "n_isolates": len(group_rows),
                "wild_like_baseline_length": length,
                "consensus_length": len(seq),
                "length_distribution": json.dumps(length_counts, sort_keys=True),
                "ambiguous_consensus_sites": ambiguous,
                "consensus_sequence": seq,
                "marked_consensus_vs_wild_like_baseline": comparison["marked"],
                "consensus_mutations_vs_wild_like_baseline": comparison["mutation_string"],
                "consensus_mutation_count_vs_wild_like_baseline": len(tokens),
                "consensus_difference_percent_vs_wild_like_baseline": round(len(tokens) / max(length, 1) * 100, 3),
                "changed_positions_vs_wild_like_baseline": position_ranges(mutation_positions(tokens)),
                "high_frequency_mutations_ge_50pct": high_frequency_mutations(group_rows),
            })
    return out


def build_frequency_rows(rows: list[dict[str, object]], sequence_type: str) -> list[dict[str, object]]:
    totals: Counter[tuple[str, str]] = Counter()
    counts: Counter[tuple[str, str, str]] = Counter()
    for row in rows:
        target = str(row["target"])
        group = str(row["group"])
        totals[(target, group)] += 1
        for token in split_mutations(str(row.get("mutations_vs_wild_like_baseline", ""))):
            counts[(target, group, token)] += 1

    out: list[dict[str, object]] = []
    for (target_key, group, token), count in counts.items():
        target = next(item for item in TARGETS if item.key == target_key)
        pos = mutation_position(token)
        total = totals[(target_key, group)]
        row: dict[str, object] = {
            "target": target.key,
            "target_label": target.display,
            "sequence_type": sequence_type,
            "group": group,
            "kg_role": kg_role(group),
            "mutation_vs_wild_like_baseline": token,
            "position": pos if pos is not None else "",
            "count": count,
            "n_isolates": total,
            "frequency": round(count / max(total, 1), 6),
            "frequency_percent": round(count / max(total, 1) * 100, 3),
        }
        if sequence_type == "genome_nt" and pos is not None:
            row.update({
                "genome_coordinate": pos,
                "coding_nt_position": coding_position(target, pos),
                "codon_number": (coding_position(target, pos) - 1) // 3 + 1,
                "codon_position": (coding_position(target, pos) - 1) % 3 + 1,
                "position_region": nt_region_label(target, pos),
                "strand": target.strand,
            })
        elif sequence_type == "amino_acid" and pos is not None:
            row["position_region"] = aa_region_label(pos, 258 if target.key == "V1_CP" else 97)
        out.append(row)
    out.sort(key=lambda row: (
        [target.key for target in TARGETS].index(str(row["target"])),
        sort_key_group(str(row["group"])),
        mutation_sort_key(str(row["mutation_vs_wild_like_baseline"])),
    ))
    return out


def build_combined_matrix(aa_rows: list[dict[str, object]], nt_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[str]]:
    all_rows = [("aa", aa_rows), ("nt", nt_rows)]
    token_cols: dict[tuple[str, str, str], str] = {}
    for prefix, rows in all_rows:
        tokens = sorted({
            (str(row["target"]), token)
            for row in rows
            for token in split_mutations(str(row.get("mutations_vs_wild_like_baseline", "")))
        }, key=lambda item: ([target.key for target in TARGETS].index(item[0]), mutation_sort_key(item[1])))
        for target, token in tokens:
            token_cols[(prefix, target, token)] = f"mut_{prefix}_{target}_{safe_name(token)}"

    matrix: dict[tuple[str, str], dict[str, object]] = {}
    for prefix, rows in all_rows:
        for row in rows:
            key = (str(row["group"]), str(row["record_id"]))
            base = matrix.setdefault(key, {
                "group": row["group"],
                "record_id": row["record_id"],
                "phenotype": row["phenotype"],
                "escape": row["escape"],
                "symptomatic": row["symptomatic"],
                "kg_role": row["kg_role"],
                "description": row["description"],
            })
            target = str(row["target"])
            base[f"{prefix}_{target}_mutation_count_vs_wild_like"] = row.get("mutation_count_vs_wild_like_baseline", "")
            base[f"{prefix}_{target}_difference_percent_vs_wild_like"] = row.get("difference_percent_vs_wild_like_baseline", "")
            base[f"{prefix}_{target}_changed_positions_vs_wild_like"] = row.get("changed_positions_vs_wild_like_baseline", "")
            for token in split_mutations(str(row.get("mutations_vs_wild_like_baseline", ""))):
                base[token_cols[(prefix, target, token)]] = 1
    for row in matrix.values():
        for col in token_cols.values():
            row.setdefault(col, 0)
    fields = ["group", "record_id", "phenotype", "escape", "symptomatic", "kg_role", "description"]
    for prefix in ("aa", "nt"):
        for target in TARGETS:
            fields.extend([
                f"{prefix}_{target.key}_mutation_count_vs_wild_like",
                f"{prefix}_{target.key}_difference_percent_vs_wild_like",
                f"{prefix}_{target.key}_changed_positions_vs_wild_like",
            ])
    fields.extend(token_cols.values())
    rows = sorted(matrix.values(), key=lambda row: (sort_key_group(str(row["group"])), str(row["record_id"])))
    return rows, fields


def wrap_sequence(label: str, seq: str, width: int = 90) -> list[str]:
    return [f"{label:<12} {i + 1:>4} {seq[i:i + width]}" for i in range(0, len(seq), width)] or [f"{label:<12}      "]


def write_alignment_report(
    out_dir: Path,
    aa_group: list[dict[str, object]],
    nt_group: list[dict[str, object]],
    aa_baseline: dict[str, str],
    nt_baseline: dict[str, str],
) -> None:
    lines = [
        "# V1/CP and C4 sequence differences",
        "",
        "- Only V1/CP and C4 are included in this package.",
        "- Each target has two views: amino-acid sequence differences and genome/CDS nucleotide differences.",
        "- KG1 and KG2 are treated as the Ty-1 symptomless wild-like baseline.",
        "- KG3, KG4, KG5, KG6, and REC are treated as symptomatic escape groups.",
        "- Changes shown here are outside the KG1/KG2 wild-like baseline; KG2-specific symptomless states are not counted as candidate escape changes.",
        "- For nucleotide rows, positions are reference genome coordinates on the plus-strand genome.",
        "- For C4, nucleotide changes are still shown in plus-strand genome coordinates, while amino-acid changes reflect the reverse-complement CDS translation.",
        "",
    ]
    for target in TARGETS:
        lines.append(f"## {target.display}")
        lines.append("")
        lines.append(f"- {target.description}")
        for title, group_rows, wild in (
            ("Amino Acid", aa_group, aa_baseline[target.key]),
            ("Genome Nucleotide", nt_group, nt_baseline[target.key]),
        ):
            lines.append("")
            lines.append(f"### {title}")
            for row in [item for item in group_rows if item["target"] == target.key]:
                lines.append(f"#### {row['group']}")
                lines.append(f"- kg_role: {row['kg_role']}")
                lines.append(f"- difference_percent_vs_wild_like_baseline: {row['consensus_difference_percent_vs_wild_like_baseline']}%")
                lines.append(f"- changed_positions_vs_wild_like_baseline: {row['changed_positions_vs_wild_like_baseline'] or 'none'}")
                lines.append(f"- high_frequency_mutations_ge_50pct: {row['high_frequency_mutations_ge_50pct'] or 'none'}")
                lines.append("")
                lines.append("```text")
                lines.extend(wrap_sequence("WILD_KG1/2", wild))
                lines.extend(wrap_sequence(str(row["group"]), str(row["consensus_sequence"])))
                lines.extend(wrap_sequence("MARKED", str(row["marked_consensus_vs_wild_like_baseline"])))
                lines.append("```")
                lines.append("")
    (out_dir / "V1_C4_AA_AND_GENOME_ALIGNMENT.md").write_text("\n".join(lines), encoding="utf-8")


def write_brief(
    out_dir: Path,
    aa_group: list[dict[str, object]],
    nt_group: list[dict[str, object]],
) -> None:
    lines = [
        "# 교수님 확인용 V1/C4 amino-acid 및 genome sequence 변이 정리",
        "",
        "- 이전 단백질 중심 항목은 제외하고 V1/CP와 C4만 다시 정리했습니다.",
        "- 분석 대상은 `V1/CP`와 `C4`입니다.",
        "- 각 대상마다 두 가지를 따로 정리했습니다.",
        "  - amino acid sequence 차이",
        "  - genome/CDS nucleotide sequence 차이",
        "- nucleotide 위치는 reference genome plus-strand coordinate 기준입니다.",
        "- C4는 minus-strand CDS이므로 nucleotide 위치는 genome 좌표이고, amino acid 변화는 reverse-complement 번역 결과입니다.",
        "",
        "## 핵심 요약",
        "",
    ]
    for target in TARGETS:
        lines.append(f"### {target.display}")
        aa_rows = [row for row in aa_group if row["target"] == target.key]
        nt_rows = [row for row in nt_group if row["target"] == target.key]
        lines.append("")
        lines.append("#### Amino acid")
        for row in aa_rows:
            lines.append(
                f"- {row['group']}: {row['consensus_difference_percent_vs_wild']}% "
                f"({row['consensus_mutation_count_vs_wild']}/{row['wild_consensus_length']} aa), "
                f"변화 위치 `{row['changed_positions_vs_wild'] or 'none'}`, "
                f"주요 반복 변이 `{row['high_frequency_mutations_ge_50pct'] or 'none'}`"
            )
        lines.append("")
        lines.append("#### Genome/CDS nucleotide")
        for row in nt_rows:
            lines.append(
                f"- {row['group']}: {row['consensus_difference_percent_vs_wild']}% "
                f"({row['consensus_mutation_count_vs_wild']}/{row['wild_consensus_length']} nt), "
                f"변화 위치 `{row['changed_positions_vs_wild'] or 'none'}`, "
                f"주요 반복 변이 `{row['high_frequency_mutations_ge_50pct'] or 'none'}`"
            )
        lines.append("")
    lines.append("## 해석")
    lines.append("")
    lines.append("- V1/CP는 KG 간 차이가 상대적으로 작거나 일부 그룹에서 제한적으로 나타나는지 확인하는 용도입니다.")
    lines.append("- C4는 KG4-6/REC coding-route 분리를 확인하는 핵심 대상입니다.")
    lines.append("- KG3의 IR/non-coding 문제는 V1/CP 단백질 자체가 아니라 V1 promoter-bearing IR block과 연결해서 별도 해석해야 합니다.")
    lines.append("- 이 패키지는 V1/CP와 C4의 coding sequence 차이를 amino acid와 genome nucleotide 두 층에서 보여주는 자료입니다.")
    (out_dir / "PROFESSOR_BRIEF_V1_C4_AA_NT_KO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_guide(out_dir: Path) -> None:
    lines = [
        "# V1/C4 sequence notation guide",
        "",
        "- `Amino acid` 표의 `R53K`는 wild consensus의 53번 amino acid R이 K로 바뀌었다는 뜻입니다.",
        "- `Genome/CDS nucleotide` 표의 `C2314A`는 reference genome plus-strand 2314번 위치의 C가 A로 바뀌었다는 뜻입니다.",
        "- V1/CP는 plus-strand coding region이라 genome coordinate와 CDS 방향이 같습니다.",
        "- C4는 minus-strand coding region이므로 genome nucleotide 변화는 plus-strand 좌표로, amino acid 변화는 reverse-complement CDS 번역 기준으로 읽어야 합니다.",
        "- 이번 패키지는 V1/CP와 C4만 포함합니다.",
    ]
    (out_dir / "V1_C4_NOTATION_GUIDE_KO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_brief_wild_like(
    out_dir: Path,
    aa_group: list[dict[str, object]],
    nt_group: list[dict[str, object]],
) -> None:
    lines = [
        "# 교수님 확인용 V1/C4 amino-acid 및 genome sequence 변화 정리",
        "",
        "## KG 기준",
        "",
        "- `KG1`과 `KG2`는 `Ty-1`을 가진 토마토 종자에서 감염 증상이 없는 무증상군으로 보았습니다.",
        "- `KG3`, `KG4`, `KG5`, `KG6`, `REC`는 감염 증상이 있는 resistance-breaking/symptomatic group으로 보았습니다.",
        "- 따라서 이 자료에서 `wild`는 `KG1` 단독이 아니라 `KG1 + KG2` wild-like baseline으로 정의했습니다.",
        "- `KG1` 또는 `KG2` consensus에서 보이는 상태는 무증상군에서 허용되는 변화로 보고 후보 변이 계산에서 제외했습니다.",
        "- 표에 남은 변이는 `KG1/KG2` 무증상 baseline 밖으로 벗어난 변화입니다.",
        "",
        "## 분석 대상",
        "",
        "- 이전 V2 중심 항목은 제외했습니다.",
        "- 분석 대상은 `V1/CP`와 `C4`입니다.",
        "- 각 대상마다 두 가지 층위로 정리했습니다.",
        "- `amino acid sequence`: 단백질 서열 차이입니다.",
        "- `genome/CDS nucleotide sequence`: 유전체 염기서열 차이입니다.",
        "- nucleotide 위치는 reference genome의 plus-strand coordinate 기준입니다.",
        "- `V1/CP`는 plus-strand coding region이므로 genome coordinate와 CDS 방향이 같습니다.",
        "- `C4`는 minus-strand CDS이므로 nucleotide 위치는 plus-strand genome 좌표로 표시하고, amino acid 변화는 reverse-complement 번역 결과로 표시했습니다.",
        "",
        "## 핵심 요약",
        "",
    ]
    for target in TARGETS:
        lines.append(f"### {target.display}")
        aa_rows = [row for row in aa_group if row["target"] == target.key]
        nt_rows = [row for row in nt_group if row["target"] == target.key]
        lines.append("")
        lines.append("#### Amino acid")
        for row in aa_rows:
            role = "무증상 wild-like 기준군" if row["group"] in WILD_GROUPS else "증상군"
            lines.append(
                f"- {row['group']} ({role}, n={row['n_isolates']}): "
                f"{row['consensus_difference_percent_vs_wild_like_baseline']}% "
                f"({row['consensus_mutation_count_vs_wild_like_baseline']}/{row['wild_like_baseline_length']} aa), "
                f"변화 위치 `{row['changed_positions_vs_wild_like_baseline'] or 'none'}`, "
                f"반복 변이 `{row['high_frequency_mutations_ge_50pct'] or 'none'}`"
            )
        lines.append("")
        lines.append("#### Genome/CDS nucleotide")
        for row in nt_rows:
            role = "무증상 wild-like 기준군" if row["group"] in WILD_GROUPS else "증상군"
            lines.append(
                f"- {row['group']} ({role}, n={row['n_isolates']}): "
                f"{row['consensus_difference_percent_vs_wild_like_baseline']}% "
                f"({row['consensus_mutation_count_vs_wild_like_baseline']}/{row['wild_like_baseline_length']} nt), "
                f"변화 위치 `{row['changed_positions_vs_wild_like_baseline'] or 'none'}`, "
                f"반복 변이 `{row['high_frequency_mutations_ge_50pct'] or 'none'}`"
            )
        lines.append("")
    lines.append("## 해석")
    lines.append("")
    lines.append("- `KG1/KG2`를 wild-like baseline으로 묶었기 때문에, KG2에서만 보이지만 무증상군에 포함되는 변화는 후보 변이로 해석하지 않습니다.")
    lines.append("- `V1/CP` coding sequence는 KG 간 차이가 비교적 제한적이며, KG3의 핵심은 V1 단백질 자체보다 `IR/V1 promoter-bearing noncoding block` 쪽으로 별도 해석하는 것이 안전합니다.")
    lines.append("- 특히 `V1/CP`에서 KG3에 남는 `S29T`/`G400C` 변화는 KG4와 REC에도 같이 보이므로 KG3 독자 marker로 보기 어렵습니다.")
    lines.append("- `C4`에서는 KG3가 KG1/KG2 wild-like baseline과 거의 같고, KG4-6/REC에서만 큰 coding sequence 차이가 보입니다.")
    lines.append("- 따라서 이 자료는 KG3 독자 coding 변이를 보여주는 자료라기보다, KG3가 `C4 coding route`와 분리된다는 근거로 사용하는 편이 안전합니다.")
    lines.append("- KG3 자체는 별도 `kg3_ir_noncoding_alignment_wildKG1KG2_2026-05-18` 패키지에서 `IR/non-coding region`으로 확인해야 합니다.")
    lines.append("- `C4`는 `KG4-6/REC` 증상군에서 coding sequence 차이가 크게 남아, coding-side route를 확인하는 핵심 대상입니다.")
    lines.append("- 이 표는 BioNexus 쪽에서 동일한 KG 기준으로 변이 후보를 재현하거나, 별도 모델 결과와 비교하기 위한 정리본입니다.")
    lines.append("")
    lines.append("## 추가 시각화")
    lines.append("")
    lines.append("- `visualizations/KG_ROUTE_VISUAL_DASHBOARD.html`: heatmap과 변이 위치를 한 화면에서 확인하는 인터랙티브 대시보드입니다.")
    lines.append("- `visualizations/KG3_ROUTE_CONTRAST.html`: KG3의 noncoding/IR 신호와 C4 coding-shift 부재를 함께 보여주는 인터랙티브 그림입니다.")
    lines.append("- `visualizations/kg_difference_heatmap.png`: KG별 V1/C4 amino acid 및 genome nucleotide 차이율 요약 그림입니다.")
    lines.append("- `visualizations/kg3_route_contrast_noncoding_vs_c4.png`: V1 promoter/IR C28G와 C4 coding 차이를 함께 보여주는 KG3 route contrast 그림입니다.")
    lines.append("- `visualizations/*_pymsaviz_diff.png`: KG별 sequence diff alignment 그림입니다.")
    lines.append("- `visualizations/*_mutation_position_map.png`: 50% 이상 반복되는 변이 위치 그림입니다.")
    lines.append("- `KG3_CODING_LIMITATION_NOTE_KO.md`: KG3가 V1/C4 coding sequence에서 독자적으로 분리되지 않는다는 해석 메모입니다.")
    lines.append("- KG3의 실제 route 해석은 상위 공유 폴더의 `kg3_ir_noncoding_alignment_wildKG1KG2_2026-05-18`를 함께 보아야 합니다.")
    (out_dir / "PROFESSOR_BRIEF_V1_C4_AA_NT_KO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_guide_wild_like(out_dir: Path) -> None:
    lines = [
        "# V1/C4 sequence notation guide",
        "",
        "- `KG1`과 `KG2`는 Ty-1 보유 토마토에서 감염 증상이 없는 wild-like 기준군입니다.",
        "- `KG3`, `KG4`, `KG5`, `KG6`, `REC`는 증상이 있는 group으로 보고 기준군 밖의 변화를 표시했습니다.",
        "- `R53K`는 wild-like baseline의 53번 amino acid `R`이 해당 KG에서 `K`로 바뀌었다는 뜻입니다.",
        "- `G400C`는 reference genome plus-strand 400번 위치의 wild-like 염기 `G`가 해당 KG에서 `C`로 바뀌었다는 뜻입니다.",
        "- `C/T2314A`처럼 `/`가 들어간 표기는 KG1/KG2 wild-like baseline에서 `C`와 `T`가 모두 허용 상태인데, 해당 KG에서는 `A`로 벗어났다는 뜻입니다.",
        "- 차이율은 `변화 개수 / 해당 서열 길이`입니다. 예를 들어 `1/777 nt = 0.129%`입니다.",
        "- `V1/CP`는 plus-strand coding region이므로 genome coordinate와 CDS 방향이 같습니다.",
        "- `C4`는 minus-strand coding region이므로 nucleotide 변화는 plus-strand genome coordinate로, amino acid 변화는 reverse-complement 번역 기준으로 읽어야 합니다.",
        "- 이번 패키지는 `V1/CP`와 `C4`만 포함하며 V2 분석은 제외했습니다.",
    ]
    (out_dir / "V1_C4_NOTATION_GUIDE_KO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def find_group_row(rows: list[dict[str, object]], target: str, group: str) -> dict[str, object]:
    for row in rows:
        if row["target"] == target and row["group"] == group:
            return row
    raise KeyError(f"Missing row for {target} {group}")


def summarize_group_row(row: dict[str, object], unit: str) -> str:
    return (
        f"{row['consensus_difference_percent_vs_wild_like_baseline']}% "
        f"({row['consensus_mutation_count_vs_wild_like_baseline']}/"
        f"{row['wild_like_baseline_length']} {unit}), "
        f"변화 위치 `{row['changed_positions_vs_wild_like_baseline'] or 'none'}`, "
        f"반복 변이 `{row['high_frequency_mutations_ge_50pct'] or 'none'}`"
    )


def write_kg3_coding_limitation_note(
    out_dir: Path,
    aa_group: list[dict[str, object]],
    nt_group: list[dict[str, object]],
) -> None:
    kg3_v1_aa = find_group_row(aa_group, "V1_CP", "KG3")
    kg4_v1_aa = find_group_row(aa_group, "V1_CP", "KG4,5")
    rec_v1_aa = find_group_row(aa_group, "V1_CP", "REC")
    kg3_v1_nt = find_group_row(nt_group, "V1_CP", "KG3")
    kg4_v1_nt = find_group_row(nt_group, "V1_CP", "KG4,5")
    rec_v1_nt = find_group_row(nt_group, "V1_CP", "REC")
    kg3_c4_aa = find_group_row(aa_group, "C4", "KG3")
    kg3_c4_nt = find_group_row(nt_group, "C4", "KG3")

    lines = [
        "# KG3 coding-sequence 해석 메모",
        "",
        "## 결론",
        "",
        "- 현재 `V1/CP`와 `C4` coding sequence 기준에서는 KG3만 독자적으로 갈라지는 변이가 뚜렷하게 보이지 않습니다.",
        "- `V1/CP`에서 KG3에 남는 변화는 KG4,5와 REC에도 같이 보이는 변화입니다.",
        "- `C4`에서는 KG3가 KG1/KG2 wild-like baseline과 같게 나오며, KG4-5/REC에서만 큰 coding shift가 보입니다.",
        "- 따라서 이 그림과 표는 `KG3 coding marker`를 보여주는 자료라기보다, `KG3는 C4 coding route와 다르다`는 음성 근거로 해석하는 것이 더 안전합니다.",
        "- KG3의 주된 설명은 기존 결과처럼 `IR/V1 promoter-bearing noncoding block` 또는 full-`IR` route 쪽에서 별도로 제시해야 합니다.",
        "",
        "## KG3 coding 결과",
        "",
        f"- `V1/CP amino acid` KG3: {summarize_group_row(kg3_v1_aa, 'aa')}",
        f"- `V1/CP genome/CDS nucleotide` KG3: {summarize_group_row(kg3_v1_nt, 'nt')}",
        f"- `C4 amino acid` KG3: {summarize_group_row(kg3_c4_aa, 'aa')}",
        f"- `C4 genome/CDS nucleotide` KG3: {summarize_group_row(kg3_c4_nt, 'nt')}",
        "",
        "## KG3 변화가 독자적이라고 보기 어려운 이유",
        "",
        f"- `V1/CP amino acid`에서 KG3의 주요 변화는 `{kg3_v1_aa['high_frequency_mutations_ge_50pct'] or 'none'}`입니다.",
        f"- 같은 `V1/CP amino acid` 변화는 KG4,5에서도 `{kg4_v1_aa['high_frequency_mutations_ge_50pct'] or 'none'}`, REC에서도 `{rec_v1_aa['high_frequency_mutations_ge_50pct'] or 'none'}`로 보입니다.",
        f"- `V1/CP genome/CDS nucleotide`에서 KG3의 주요 변화는 `{kg3_v1_nt['high_frequency_mutations_ge_50pct'] or 'none'}`입니다.",
        f"- 같은 nucleotide 변화는 KG4,5에서도 `{kg4_v1_nt['high_frequency_mutations_ge_50pct'] or 'none'}`, REC에서도 `{rec_v1_nt['high_frequency_mutations_ge_50pct'] or 'none'}`로 보입니다.",
        "- 즉 `V1/CP`의 KG3 변화는 KG3 전용 marker라기보다 KG3/KG4,5/REC 일부가 공유하는 작은 coding 변화로 보는 편이 맞습니다.",
        "",
        "## 공유/발표용 문장",
        "",
        "- `V1/CP`와 `C4` coding sequence만 놓고 보면 KG3 특이적인 변이는 뚜렷하지 않았습니다.",
        "- 특히 `C4`는 KG3에서 wild-like에 가깝고, KG4-6/REC에서 강한 차이를 보였습니다.",
        "- 따라서 KG3는 C4 coding 변화에 의한 route라기보다, 기존 모델에서 제시한 `IR/V1 promoter-bearing noncoding block` 중심 route로 분리해 해석하는 것이 타당합니다.",
        "- 이 결과는 KG3 route가 없다는 뜻이 아니라, KG3 route를 `V1/C4 coding sequence`만으로 설명하기 어렵다는 뜻입니다.",
        "",
        "## 다음 정리 방향",
        "",
        "- `V1/C4 coding sequence` 그림은 KG4-6/REC coding route를 보여주는 자료로 사용합니다.",
        "- KG3는 `IR/V1 promoter` 또는 full-`IR` noncoding window를 별도 그림으로 시각화해야 합니다.",
        "- KG3 전용 해석은 `kg3_ir_noncoding_alignment_wildKG1KG2_2026-05-18` 패키지에서 확인합니다.",
        "- `visualizations/kg3_route_contrast_noncoding_vs_c4.png`에서는 KG3가 `C28G` noncoding 신호는 갖지만 `C4` coding shift는 거의 없다는 조합 패턴을 확인할 수 있습니다.",
        "- KG3 내부에서도 anchor-positive와 anchor-negative isolate가 있어, 단일 변이 하나를 KG3 전체 결정인자로 쓰지 않는 것이 안전합니다.",
    ]
    (out_dir / "KG3_CODING_LIMITATION_NOTE_KO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(out_dir: Path, aa_rows: list[dict[str, object]], nt_rows: list[dict[str, object]]) -> None:
    manifest = {
        "created": date.today().isoformat(),
        "purpose": "V1/CP and C4 amino-acid plus genome-nucleotide difference package using KG1/KG2 wild-like baseline",
        "wild_like_baseline_groups": sorted(WILD_GROUPS),
        "symptomatic_escape_groups": sorted(SYMPTOMATIC_GROUPS, key=sort_key_group),
        "wild_like_baseline_definition": "KG1 and KG2 are Ty-1 symptomless groups; changes shared with either group consensus are not counted as candidate escape changes.",
        "targets": [target.key for target in TARGETS],
        "n_amino_acid_rows": len(aa_rows),
        "n_genome_nt_rows": len(nt_rows),
        "outputs": [
            "PROFESSOR_BRIEF_V1_C4_AA_NT_KO.md",
            "V1_C4_AA_AND_GENOME_ALIGNMENT.md",
            "KG3_CODING_LIMITATION_NOTE_KO.md",
            "V1_C4_NOTATION_GUIDE_KO.md",
            "amino_acid_group_consensus_summary.tsv",
            "amino_acid_isolate_sequences_vs_wild.tsv",
            "amino_acid_mutation_frequency_by_group.tsv",
            "genome_nt_group_consensus_summary.tsv",
            "genome_nt_isolate_sequences_vs_wild.tsv",
            "genome_nt_mutation_frequency_by_group.tsv",
            "wild_like_baseline_summary.tsv",
            "v1_c4_combined_mutation_matrix_by_isolate.tsv",
        ],
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--share-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_seq, ref_aa = load_reference()
    aa_rows, nt_rows, ref_aa, ref_nt = build_rows(ref_seq)
    aa_wild, aa_allowed, aa_baseline_summary = build_wild_like_baseline(aa_rows, ref_aa)
    nt_wild, nt_allowed, nt_baseline_summary = build_wild_like_baseline(nt_rows, ref_nt)

    attach_comparisons(aa_rows, aa_wild, aa_allowed, {target.key: 0 for target in TARGETS})
    attach_comparisons(nt_rows, nt_wild, nt_allowed, {target.key: target.nt_start - 1 for target in TARGETS})

    aa_group = build_group_summary(aa_rows, aa_wild, aa_allowed, ref_aa, "amino_acid", {target.key: 0 for target in TARGETS})
    nt_group = build_group_summary(nt_rows, nt_wild, nt_allowed, ref_nt, "genome_nt", {target.key: target.nt_start - 1 for target in TARGETS})
    aa_freq = build_frequency_rows(aa_rows, "amino_acid")
    nt_freq = build_frequency_rows(nt_rows, "genome_nt")
    matrix_rows, matrix_fields = build_combined_matrix(aa_rows, nt_rows)

    base_fields = [
        "group", "record_id", "phenotype", "escape", "symptomatic", "kg_role", "target", "target_label",
        "sequence_type", "length", "sequence", "mutations_vs_wild_like_baseline",
        "mutation_count_vs_wild_like_baseline", "difference_percent_vs_wild_like_baseline",
        "changed_positions_vs_wild_like_baseline", "marked_vs_wild_like_baseline", "description",
    ]
    nt_fields = base_fields + ["genome_interval", "strand"]

    write_tsv(out_dir / "amino_acid_isolate_sequences_vs_wild.tsv", aa_rows, base_fields)
    write_tsv(out_dir / "genome_nt_isolate_sequences_vs_wild.tsv", nt_rows, nt_fields)
    write_tsv(out_dir / "amino_acid_group_consensus_summary.tsv", aa_group)
    write_tsv(out_dir / "genome_nt_group_consensus_summary.tsv", nt_group)
    write_tsv(out_dir / "amino_acid_mutation_frequency_by_group.tsv", aa_freq)
    write_tsv(out_dir / "genome_nt_mutation_frequency_by_group.tsv", nt_freq)
    write_tsv(out_dir / "wild_like_baseline_summary.tsv", aa_baseline_summary + nt_baseline_summary)
    write_tsv(out_dir / "v1_c4_combined_mutation_matrix_by_isolate.tsv", matrix_rows, matrix_fields)
    write_alignment_report(out_dir, aa_group, nt_group, aa_wild, nt_wild)
    write_brief_wild_like(out_dir, aa_group, nt_group)
    write_guide_wild_like(out_dir)
    write_kg3_coding_limitation_note(out_dir, aa_group, nt_group)
    write_manifest(out_dir, aa_rows, nt_rows)

    if args.share_dir:
        share_target = args.share_dir.resolve() / out_dir.name
        shutil.copytree(out_dir, share_target, dirs_exist_ok=True)
        print(f"Copied share package: {share_target}")
    print(f"Wrote V1/C4 amino-acid and genome-nucleotide package using KG1/KG2 wild-like baseline: {out_dir}")
    print(f"Rows: amino-acid={len(aa_rows)}, genome-nt={len(nt_rows)}, matrix={len(matrix_rows)}")


if __name__ == "__main__":
    main()
