#!/usr/bin/env python3
"""
Build KG3-focused IR/non-coding sequence summaries and visualizations.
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
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore", message=".*pairwise2.*")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from Bio import SeqIO, pairwise2  # noqa: E402
from pymsaviz import MsaViz  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STRAIN_DIR = PROJECT_ROOT / "results" / "kg_strain_analysis"
GENOME_DIR = PROJECT_ROOT / "results" / "kg_211_update_2026-06-02" / "genbank_fasta"
STRAIN_MANIFEST = PROJECT_ROOT / "results" / "kg_211_update_2026-06-02" / "kg_211_update_publication_harmonized_manifest.tsv"
REF_GENBANK = PROJECT_ROOT / "data" / "TYLCV" / "NC_004005.1.txt"
DEFAULT_OUT = Path(r"EXTERNAL_WORKSPACE\KG\KG_genetic_protein_differences_2026-06_Final\05_visualizations\kg3_ir_noncoding")

GROUP_ORDER = ("KG1", "KG2", "KG3", "KG4,5", "REC")
WILD_GROUPS = {"KG1", "KG2"}
SYMPTOMATIC_GROUPS = {"KG3", "KG4,5", "REC"}


@dataclass(frozen=True)
class Region:
    key: str
    label: str
    intervals: tuple[tuple[int, int], ...]
    description: str


REGIONS = (
    Region(
        key="IR_1_154_NONCODING",
        label="IR non-coding 1-154, V1/CP promoter-side",
        intervals=((1, 154),),
        description="Non-coding IR segment adjacent to the virion-sense V1/CP side; this is not the V1 protein sequence.",
    ),
    Region(
        key="IR_2623_2781_NONCODING",
        label="IR non-coding 2623-2781, REP promoter-side",
        intervals=((2623, 2781),),
        description="Non-coding IR segment adjacent to the complementary-sense REP side.",
    ),
    Region(
        key="IR_FULL_NONCODING",
        label="Full IR non-coding, 2623-2781 + 1-154",
        intervals=((2623, 2781), (1, 154)),
        description="Full intergenic/non-coding region assembled across the circular genome boundary.",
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
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip("_"))


def kg_role(group: str) -> str:
    if group in WILD_GROUPS:
        return "wild_like_ty1_symptomless"
    if group in SYMPTOMATIC_GROUPS:
        return "symptomatic_escape"
    return "unclassified"


def read_fasta_sequence(path: Path) -> str:
    return str(next(SeqIO.parse(path, "fasta")).seq).upper()


def load_reference() -> str:
    record = SeqIO.read(io.StringIO(REF_GENBANK.read_text(encoding="utf-8")), "genbank")
    return str(record.seq).upper()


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


def extract_interval(query_seq: str, mapping: dict[int, int | None], start_ref: int, end_ref: int) -> str:
    start_q = resolve_query_pos(mapping, start_ref, +1)
    end_q = resolve_query_pos(mapping, end_ref, -1)
    return query_seq[start_q - 1:end_q]


def extract_region(query_seq: str, mapping: dict[int, int | None], region: Region) -> list[str]:
    return [extract_interval(query_seq, mapping, start, end) for start, end in region.intervals]


def reference_region(ref_seq: str, region: Region) -> list[str]:
    return [ref_seq[start - 1:end] for start, end in region.intervals]


def flush_insertion(tokens: list[str], insertion_pos: int | None, insertion_seq: str) -> tuple[int | None, str]:
    if insertion_pos is not None and insertion_seq:
        tokens.append(f"ins{insertion_pos}{insertion_seq}")
    return None, ""


def compare_piece(ref_piece: str, query_piece: str, position_offset: int = 0) -> dict[str, object]:
    aln = global_alignment(ref_piece, query_piece)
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
    return {"tokens": tokens, "mutation_string": ",".join(tokens), "marked": "".join(marks)}


def region_offsets(region: Region) -> list[int]:
    return [start - 1 for start, _ in region.intervals]


def compare_region(
    baseline_pieces: list[str],
    query_pieces: list[str],
    region: Region,
    allowed_tokens: set[str] | None = None,
) -> dict[str, object]:
    allowed_tokens = allowed_tokens or set()
    tokens: list[str] = []
    marked_pieces: list[str] = []
    for ref_piece, query_piece, offset in zip(baseline_pieces, query_pieces, region_offsets(region)):
        comparison = compare_piece(ref_piece, query_piece, offset)
        piece_marks = list(str(comparison["marked"]))
        piece_tokens = list(comparison["tokens"])
        token_positions = {mutation_position(token): token for token in piece_tokens}
        for idx, _ in enumerate(piece_marks):
            genome_pos = offset + idx + 1
            token = token_positions.get(genome_pos)
            if token and token in allowed_tokens:
                piece_marks[idx] = "."
            elif token and token not in allowed_tokens:
                tokens.append(token)
        for token in piece_tokens:
            if token.startswith("ins") and token not in allowed_tokens:
                tokens.append(token)
        marked_pieces.append("".join(piece_marks))
    tokens = sorted(set(tokens), key=mutation_sort_key)
    return {
        "tokens": tokens,
        "mutation_string": ",".join(tokens),
        "mutation_count": len(tokens),
        "marked": "|".join(marked_pieces),
    }


def consensus_piece(sequences: list[str], tie_ref: str) -> tuple[str, dict[int, int], int]:
    if not sequences:
        return "", {}, 0
    length_counts = Counter(len(seq) for seq in sequences)
    modal_length = sorted(length_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    modal = [seq for seq in sequences if len(seq) == modal_length]
    consensus: list[str] = []
    ambiguous = 0
    for idx in range(modal_length):
        counts = Counter(seq[idx] for seq in modal)
        best_count = max(counts.values())
        best_chars = sorted(char for char, count in counts.items() if count == best_count)
        if len(best_chars) > 1:
            ambiguous += 1
        if idx < len(tie_ref) and tie_ref[idx] in best_chars:
            consensus.append(tie_ref[idx])
        else:
            consensus.append(best_chars[0])
    return "".join(consensus), dict(sorted(length_counts.items())), ambiguous


def consensus_region(rows: list[dict[str, object]], region: Region, tie_ref_pieces: list[str]) -> dict[str, object]:
    pieces: list[str] = []
    length_distributions: list[dict[int, int]] = []
    ambiguous = 0
    for piece_idx, tie_ref in enumerate(tie_ref_pieces):
        sequences = [str(row["pieces"][piece_idx]) for row in rows]
        seq, lengths, amb = consensus_piece(sequences, tie_ref)
        pieces.append(seq)
        length_distributions.append(lengths)
        ambiguous += amb
    return {
        "pieces": pieces,
        "sequence": "|".join(pieces),
        "joined_sequence": "".join(pieces),
        "length_distribution_by_piece": json.dumps(length_distributions, sort_keys=True),
        "ambiguous_consensus_sites": ambiguous,
    }


def mutation_position(token: str) -> int | None:
    match = re.search(r"(\d+)", token)
    return int(match.group(1)) if match else None


def mutation_sort_key(token: str) -> tuple[int, str]:
    return mutation_position(token) or 999999, token


def split_mutations(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()] if value else []


def position_ranges(positions: list[int]) -> str:
    if not positions:
        return ""
    positions = sorted(set(positions))
    out: list[str] = []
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


def region_label(genome_pos: int) -> str:
    if 1 <= genome_pos <= 154:
        return "IR_1_154_V1_CP_promoter_side"
    if 2623 <= genome_pos <= 2781:
        return "IR_2623_2781_REP_promoter_side"
    return "IR_other"


def build_rows(ref_seq: str) -> tuple[list[dict[str, object]], dict[str, list[str]]]:
    manifest = read_tsv(STRAIN_MANIFEST)
    ref_by_region = {region.key: reference_region(ref_seq, region) for region in REGIONS}
    rows: list[dict[str, object]] = []
    for record in manifest:
        group = record["strain_publication"]
        if group in ("KG4", "KG5"):
            group = "KG4,5"
        record_id = record["accession"]
        genome_path = GENOME_DIR / f"{safe_name(record_id)}.fasta"
        if not genome_path.exists():
            print(f"Warning: Missing genome file {genome_path}")
            continue
        genome_seq = read_fasta_sequence(genome_path) * 2
        mapping = build_ref_to_query_map(ref_seq, genome_seq)
        for region in REGIONS:
            try:
                pieces = extract_region(genome_seq, mapping, region)
            except RuntimeError as e:
                print(f"Skipping {record_id} for {region.key}: {e}")
                continue
            rows.append({
                "group": group,
                "record_id": record_id,
                "phenotype": record.get("phenotype", ""),
                "escape": record.get("escape", ""),
                "symptomatic": record.get("symptomatic", ""),
                "kg_role": kg_role(group),
                "description": record.get("description", ""),
                "region": region.key,
                "region_label": region.label,
                "sequence_type": "IR_non_coding_nt",
                "pieces": pieces,
                "sequence": "|".join(pieces),
                "joined_sequence": "".join(pieces),
                "length": sum(len(piece) for piece in pieces),
            })
    return rows, ref_by_region


def build_baseline(
    rows: list[dict[str, object]],
    ref_by_region: dict[str, list[str]],
) -> tuple[dict[str, list[str]], dict[str, set[str]], list[dict[str, object]]]:
    baseline: dict[str, list[str]] = {}
    allowed: dict[str, set[str]] = {}
    summary: list[dict[str, object]] = []
    for region in REGIONS:
        kg1_rows = [row for row in rows if row["region"] == region.key and row["group"] == "KG1"]
        kg2_rows = [row for row in rows if row["region"] == region.key and row["group"] == "KG2"]
        kg1 = consensus_region(kg1_rows, region, ref_by_region[region.key])
        kg2 = consensus_region(kg2_rows, region, kg1["pieces"])  # type: ignore[arg-type]
        kg2_vs_kg1 = compare_region(kg1["pieces"], kg2["pieces"], region)  # type: ignore[arg-type]
        baseline[region.key] = list(kg1["pieces"])  # type: ignore[arg-type]
        allowed[region.key] = set(kg2_vs_kg1["tokens"])  # type: ignore[arg-type]
        summary.append({
            "region": region.key,
            "region_label": region.label,
            "baseline_reference": "KG1 consensus",
            "wild_like_allowed_group": "KG2 consensus",
            "baseline_definition": "KG1 and KG2 are Ty-1 symptomless wild-like groups; KG2 consensus changes relative to KG1 are allowed and not counted as KG3 candidate changes.",
            "baseline_length": len(str(kg1["joined_sequence"])),
            "KG2_allowed_token_count": len(allowed[region.key]),
            "KG2_allowed_tokens": ",".join(sorted(allowed[region.key], key=mutation_sort_key)),
            "KG1_length_distribution_by_piece": kg1["length_distribution_by_piece"],
            "KG2_length_distribution_by_piece": kg2["length_distribution_by_piece"],
        })
    return baseline, allowed, summary


def attach_comparisons(
    rows: list[dict[str, object]],
    baseline: dict[str, list[str]],
    allowed: dict[str, set[str]],
) -> None:
    for row in rows:
        region = next(item for item in REGIONS if item.key == row["region"])
        comparison = compare_region(
            baseline[region.key],
            row["pieces"],  # type: ignore[arg-type]
            region,
            allowed[region.key],
        )
        tokens = list(comparison["tokens"])
        row["mutations_vs_wild_like_baseline"] = comparison["mutation_string"]
        row["mutation_count_vs_wild_like_baseline"] = comparison["mutation_count"]
        row["difference_percent_vs_wild_like_baseline"] = round(len(tokens) / max(sum(len(piece) for piece in baseline[region.key]), 1) * 100, 3)
        row["changed_positions_vs_wild_like_baseline"] = position_ranges(mutation_positions(tokens))
        row["changed_regions_vs_wild_like_baseline"] = ";".join(sorted({region_label(pos) for pos in mutation_positions(tokens)}))
        row["marked_vs_wild_like_baseline"] = comparison["marked"]


def high_frequency_mutations(rows: list[dict[str, object]], min_freq: float = 0.5) -> str:
    total = len(rows)
    counter: Counter[str] = Counter()
    for row in rows:
        counter.update(split_mutations(str(row.get("mutations_vs_wild_like_baseline", ""))))
    return ";".join(
        f"{token}={counter[token] / total * 100:.1f}%({counter[token]}/{total})"
        for token in sorted(counter, key=mutation_sort_key)
        if total and counter[token] / total >= min_freq
    )


def build_group_summary(
    rows: list[dict[str, object]],
    baseline: dict[str, list[str]],
    allowed: dict[str, set[str]],
    ref_by_region: dict[str, list[str]],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for region in REGIONS:
        for group in GROUP_ORDER:
            group_rows = [row for row in rows if row["region"] == region.key and row["group"] == group]
            if not group_rows:
                continue
            consensus = consensus_region(group_rows, region, ref_by_region[region.key])
            comparison = compare_region(
                baseline[region.key],
                consensus["pieces"],  # type: ignore[arg-type]
                region,
                allowed[region.key],
            )
            tokens = list(comparison["tokens"])
            baseline_length = sum(len(piece) for piece in baseline[region.key])
            out.append({
                "region": region.key,
                "region_label": region.label,
                "sequence_type": "IR_non_coding_nt",
                "group": group,
                "kg_role": kg_role(group),
                "phenotype": group_rows[0].get("phenotype", ""),
                "n_isolates": len(group_rows),
                "wild_like_baseline_length": baseline_length,
                "consensus_length": len(str(consensus["joined_sequence"])),
                "length_distribution_by_piece": consensus["length_distribution_by_piece"],
                "ambiguous_consensus_sites": consensus["ambiguous_consensus_sites"],
                "consensus_sequence": consensus["sequence"],
                "marked_consensus_vs_wild_like_baseline": comparison["marked"],
                "consensus_mutations_vs_wild_like_baseline": comparison["mutation_string"],
                "consensus_mutation_count_vs_wild_like_baseline": len(tokens),
                "consensus_difference_percent_vs_wild_like_baseline": round(len(tokens) / max(baseline_length, 1) * 100, 3),
                "changed_positions_vs_wild_like_baseline": position_ranges(mutation_positions(tokens)),
                "changed_regions_vs_wild_like_baseline": ";".join(sorted({region_label(pos) for pos in mutation_positions(tokens)})),
                "high_frequency_mutations_ge_50pct": high_frequency_mutations(group_rows),
            })
    return out


def build_frequency_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    totals: Counter[tuple[str, str]] = Counter()
    counts: Counter[tuple[str, str, str]] = Counter()
    for row in rows:
        region = str(row["region"])
        group = str(row["group"])
        totals[(region, group)] += 1
        for token in split_mutations(str(row.get("mutations_vs_wild_like_baseline", ""))):
            counts[(region, group, token)] += 1
    out: list[dict[str, object]] = []
    for (region_key, group, token), count in counts.items():
        region = next(item for item in REGIONS if item.key == region_key)
        pos = mutation_position(token)
        total = totals[(region_key, group)]
        out.append({
            "region": region.key,
            "region_label": region.label,
            "sequence_type": "IR_non_coding_nt",
            "group": group,
            "kg_role": kg_role(group),
            "mutation_vs_wild_like_baseline": token,
            "position": pos if pos is not None else "",
            "position_region": region_label(pos) if pos is not None else "",
            "count": count,
            "n_isolates": total,
            "frequency": round(count / max(total, 1), 6),
            "frequency_percent": round(count / max(total, 1) * 100, 3),
        })
    out.sort(key=lambda row: (
        [region.key for region in REGIONS].index(str(row["region"])),
        GROUP_ORDER.index(str(row["group"])) if str(row["group"]) in GROUP_ORDER else 999,
        mutation_sort_key(str(row["mutation_vs_wild_like_baseline"])),
    ))
    return out


def wrap_sequence(label: str, seq: str, width: int = 90) -> list[str]:
    return [f"{label:<12} {idx + 1:>4} {seq[idx:idx + width]}" for idx in range(0, len(seq), width)] or [f"{label:<12}      "]


def write_alignment_report(out_dir: Path, group_rows: list[dict[str, object]], baseline: dict[str, list[str]]) -> None:
    lines = [
        "# KG3 IR/non-coding sequence alignment",
        "",
        "- This package is for KG3 IR/non-coding interpretation.",
        "- It does not analyze V1 or V2 protein sequence.",
        "- `IR_1_154_NONCODING` is the non-coding IR segment near the V1/CP promoter side; it is not V1/CP amino-acid sequence.",
        "- `.` in MARKED means the base is inside the KG1/KG2 wild-like baseline.",
        "",
    ]
    for region in REGIONS:
        lines.append(f"## {region.label}")
        lines.append("")
        lines.append(f"- {region.description}")
        wild = "|".join(baseline[region.key])
        for row in [item for item in group_rows if item["region"] == region.key]:
            lines.append(f"### {row['group']}")
            lines.append(f"- difference_percent_vs_wild_like_baseline: {row['consensus_difference_percent_vs_wild_like_baseline']}%")
            lines.append(f"- changed_positions_vs_wild_like_baseline: {row['changed_positions_vs_wild_like_baseline'] or 'none'}")
            lines.append(f"- high_frequency_mutations_ge_50pct: {row['high_frequency_mutations_ge_50pct'] or 'none'}")
            lines.append("")
            lines.append("```text")
            lines.extend(wrap_sequence("WILD_KG1/2", wild.replace("|", "")))
            lines.extend(wrap_sequence(str(row["group"]), str(row["consensus_sequence"]).replace("|", "")))
            lines.extend(wrap_sequence("MARKED", str(row["marked_consensus_vs_wild_like_baseline"]).replace("|", "")))
            lines.append("```")
            lines.append("")
    (out_dir / "KG3_IR_NONCODING_ALIGNMENT.md").write_text("\n".join(lines), encoding="utf-8")


def write_brief(out_dir: Path, group_rows: list[dict[str, object]]) -> None:
    lines = [
        "# KG3 IR/non-coding region 정리",
        "",
        "## 핵심 정정",
        "",
        "- KG3는 V1/V2 같은 protein coding 변화로 설명하는 것이 아니라 `IR/non-coding region`으로 봐야 합니다.",
        "- 여기서 `V1/CP promoter-side`라는 표현은 단백질 V1/CP 서열이 아니라, IR 안에서 V1/CP 전사 조절 방향에 인접한 비번역 구간이라는 뜻입니다.",
        "- `KG1`과 `KG2`는 Ty-1 보유 토마토에서 감염 증상이 없는 wild-like baseline으로 두었습니다.",
        "- `KG3`, `KG4`, `KG5`, `KG6`, `REC`는 증상이 있는 group으로 두었습니다.",
        "- KG2 consensus에서 보이는 무증상군 변화는 baseline 허용 변화로 처리하여 후보 변이에서 제외했습니다.",
        "",
        "## 요약",
        "",
    ]
    for region in REGIONS:
        lines.append(f"### {region.label}")
        for row in [item for item in group_rows if item["region"] == region.key]:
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
    lines.append("- KG3에서 관찰되는 핵심 신호는 protein sequence가 아니라 IR/non-coding sequence의 반복 변화입니다.")
    lines.append("- KG3의 `C28G`는 KG3에서 50% 이상 반복되지만 KG4-6/REC에도 존재하므로, KG3만의 단일 고유 변이라고 단정하면 안 됩니다.")
    lines.append("- KG3는 `IR/non-coding signal`을 가지면서 `C4 coding shift`가 거의 없는 조합으로 보는 것이 안전합니다.")
    lines.append("- 따라서 KG3 검증은 V1/V2 단백질 변이보다 full-IR swap 또는 IR/V1 promoter-side reporter가 더 직접적인 접근입니다.")
    (out_dir / "KG3_IR_NONCODING_BRIEF_KO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_guide(out_dir: Path) -> None:
    lines = [
        "# KG3 IR/non-coding notation guide",
        "",
        "- `C28G`는 wild-like baseline의 genome 28번 위치 `C`가 해당 KG에서 `G`로 바뀌었다는 뜻입니다.",
        "- `ins2728ATTCAAT`는 genome 2728번 위치 뒤쪽에 `ATTCAAT` 삽입이 관찰된다는 뜻입니다.",
        "- `A2732del`은 genome 2732번 위치의 `A`가 결실되었다는 뜻입니다.",
        "- 이 자료의 위치 번호는 CDS amino-acid 번호가 아니라 reference genome coordinate입니다.",
        "- `IR_1_154_NONCODING`은 V1/CP 단백질 서열이 아니라 V1/CP promoter-side에 해당하는 IR 비번역 구간입니다.",
    ]
    (out_dir / "KG3_IR_NONCODING_NOTATION_GUIDE_KO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    lines: list[str] = []
    for label, seq in records:
        lines.append(f">{safe_name(label)}")
        for idx in range(0, len(seq), 90):
            lines.append(seq[idx:idx + 90])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def marker_color(char: str) -> str:
    if char == ".":
        return "#FFFFFF"
    if char == "-":
        return "#BDBDBD"
    return {
        "A": "#4C78A8",
        "C": "#54A24B",
        "G": "#F58518",
        "T": "#E45756",
    }.get(char.upper(), "#D55E00")


def build_visualizations(out_dir: Path, group_rows: list[dict[str, object]], baseline: dict[str, list[str]]) -> None:
    viz_dir = out_dir / "visualizations"
    fasta_dir = viz_dir / "msa_diff_fastas"
    viz_dir.mkdir(parents=True, exist_ok=True)
    fasta_dir.mkdir(parents=True, exist_ok=True)

    heat = []
    for group in GROUP_ORDER:
        row = []
        for region in REGIONS:
            found = next(item for item in group_rows if item["group"] == group and item["region"] == region.key)
            row.append(float(found["consensus_difference_percent_vs_wild_like_baseline"]))
        heat.append(row)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    im = ax.imshow(heat, cmap="magma_r", aspect="auto", vmin=0)
    ax.set_xticks(range(len(REGIONS)), [region.key.replace("_NONCODING", "").replace("_", "\n") for region in REGIONS])
    ax.set_yticks(range(len(GROUP_ORDER)), GROUP_ORDER)
    fig.suptitle("KG3 IR/non-coding differences vs KG1/KG2 wild-like baseline", fontsize=13, y=0.97)
    for y_idx, group in enumerate(GROUP_ORDER):
        for x_idx, _ in enumerate(REGIONS):
            value = heat[y_idx][x_idx]
            color = "white" if value > max(max(row) for row in heat) * 0.5 else "black"
            ax.text(x_idx, y_idx, f"{value:.2f}%", ha="center", va="center", color=color, fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("difference percent")
    fig.text(0.5, 0.02, "This is IR/non-coding sequence, not V1/V2 protein sequence.", ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(viz_dir / "kg3_ir_noncoding_difference_heatmap.png", dpi=220, bbox_inches="tight", pad_inches=0.1)
    fig.savefig(viz_dir / "kg3_ir_noncoding_difference_heatmap.svg", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    for region in REGIONS:
        records = [("WILD_KG1KG2_ref", "".join(baseline[region.key]))]
        for group in GROUP_ORDER:
            found = next(item for item in group_rows if item["group"] == group and item["region"] == region.key)
            records.append((group, str(found["marked_consensus_vs_wild_like_baseline"]).replace("|", "")))
        fasta = fasta_dir / f"{region.key}_diff_msa.fa"
        write_fasta(fasta, records)
        viz = MsaViz(
            fasta,
            format="fasta",
            color_scheme="None",
            wrap_length=90,
            show_grid=True,
            show_count=False,
            show_consensus=False,
        )
        viz.set_plot_params(ticks_interval=30, x_unit_size=0.12, y_unit_size=0.27)

        def custom_color_func(row_pos: int, col_pos: int, seq_char: str, msa) -> str | None:
            if row_pos == 0:
                return "#EFEFEF"
            return marker_color(seq_char)

        viz.set_custom_color_func(custom_color_func)
        stem = viz_dir / f"{region.key}_pymsaviz_diff"
        
        viz.savefig(stem.with_suffix(".png"), dpi=220, pad_inches=0.1)
        viz.savefig(stem.with_suffix(".svg"), dpi=220, pad_inches=0.1)
        plt.close()


def write_manifest(out_dir: Path, rows: list[dict[str, object]]) -> None:
    manifest = {
        "created": date.today().isoformat(),
        "purpose": "KG3 IR/non-coding sequence package; no V1/V2 protein interpretation",
        "wild_like_baseline_groups": sorted(WILD_GROUPS),
        "symptomatic_escape_groups": sorted(SYMPTOMATIC_GROUPS),
        "regions": [region.key for region in REGIONS],
        "n_rows": len(rows),
        "outputs": [
            "KG3_IR_NONCODING_BRIEF_KO.md",
            "KG3_IR_NONCODING_ALIGNMENT.md",
            "KG3_IR_NONCODING_NOTATION_GUIDE_KO.md",
            "ir_noncoding_baseline_summary.tsv",
            "ir_noncoding_group_consensus_summary.tsv",
            "ir_noncoding_isolate_sequences_vs_wild_like.tsv",
            "ir_noncoding_mutation_frequency_by_group.tsv",
            "visualizations/",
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

    ref_seq = load_reference()
    rows, ref_by_region = build_rows(ref_seq)
    baseline, allowed, baseline_summary = build_baseline(rows, ref_by_region)
    attach_comparisons(rows, baseline, allowed)
    group_summary = build_group_summary(rows, baseline, allowed, ref_by_region)
    frequency_rows = build_frequency_rows(rows)

    isolate_fields = [
        "group", "record_id", "phenotype", "escape", "symptomatic", "kg_role", "region", "region_label",
        "sequence_type", "length", "sequence", "mutations_vs_wild_like_baseline",
        "mutation_count_vs_wild_like_baseline", "difference_percent_vs_wild_like_baseline",
        "changed_positions_vs_wild_like_baseline", "changed_regions_vs_wild_like_baseline",
        "marked_vs_wild_like_baseline", "description",
    ]
    write_tsv(out_dir / "ir_noncoding_isolate_sequences_vs_wild_like.tsv", rows, isolate_fields)
    write_tsv(out_dir / "ir_noncoding_group_consensus_summary.tsv", group_summary)
    write_tsv(out_dir / "ir_noncoding_mutation_frequency_by_group.tsv", frequency_rows)
    write_tsv(out_dir / "ir_noncoding_baseline_summary.tsv", baseline_summary)
    write_alignment_report(out_dir, group_summary, baseline)
    write_brief(out_dir, group_summary)
    write_guide(out_dir)
    build_visualizations(out_dir, group_summary, baseline)
    write_manifest(out_dir, rows)

    if args.share_dir:
        share_target = args.share_dir.resolve() / out_dir.name
        shutil.copytree(out_dir, share_target, dirs_exist_ok=True)
        print(f"Copied share package: {share_target}")
    print(f"Wrote KG3 IR/non-coding package: {out_dir}")
    print(f"Rows: isolate-region={len(rows)}, group-summary={len(group_summary)}, mutation-frequency={len(frequency_rows)}")


if __name__ == "__main__":
    main()
