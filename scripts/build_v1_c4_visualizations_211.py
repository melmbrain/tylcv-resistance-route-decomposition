#!/usr/bin/env python3
"""
Build visualization assets for the V1/CP and C4 KG1/KG2 wild-like package.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import date
from pathlib import Path

if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from pymsaviz import MsaViz  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESKTOP = PROJECT_ROOT.parent
SHARE_ROOT = DESKTOP / "TYLCV RBrk"
PACKAGE_PREFIX = "v1_c4_aa_nt_alignment_wildKG1KG2_"
NONCODING_PACKAGE_PREFIX = "v2_c4_nt_kg3_noncoding_alignment_"
KG3_IR_PACKAGE_PREFIX = "kg3_ir_noncoding_alignment_wildKG1KG2_"

GROUP_ORDER = ["KG1", "KG2", "KG3", "KG4,5", "REC"]
TARGET_ORDER = ["V1_CP", "C4"]
TARGET_LABEL = {"V1_CP": "V1/CP", "C4": "C4"}
SEQ_LABEL = {"amino_acid": "amino acid", "genome_nt": "genome/CDS nucleotide"}
TARGET_NT_START = {"V1_CP": 315, "C4": 2178}
GROUP_COLORS = {
    "KG1": "#4C78A8",
    "KG2": "#72B7B2",
    "KG3": "#E45756",
    "KG4,5": "#F58518",
    "REC": "#FF9DA6",
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def find_latest_package() -> Path:
    candidates = sorted(
        [path for path in SHARE_ROOT.glob(f"{PACKAGE_PREFIX}*") if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No package folder matching {PACKAGE_PREFIX}* under {SHARE_ROOT}")
    return candidates[0]


def find_latest_noncoding_package() -> Path | None:
    return PROJECT_ROOT.parent / "분석한것" / "KG" / "KG_genetic_protein_differences_2026-06_Final" / "05_visualizations" / "kg3_ir_noncoding"


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip("_"))


def parse_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def parse_ranges(value: str) -> list[int]:
    positions: list[int] = []
    for part in [item.strip() for item in value.split(",") if item.strip()]:
        if "-" in part:
            start, end = [int(piece) for piece in part.split("-", 1)]
            positions.extend(range(start, end + 1))
        else:
            positions.append(int(part))
    return positions


def wrap_sequence(seq: str, width: int = 80) -> list[str]:
    return [seq[idx:idx + width] for idx in range(0, len(seq), width)] or [""]


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    lines: list[str] = []
    for name, seq in records:
        lines.append(f">{safe_name(name)}")
        lines.extend(wrap_sequence(seq))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_group_summaries(package_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    aa_group = read_tsv(package_dir / "amino_acid_group_consensus_summary.tsv")
    nt_group = read_tsv(package_dir / "genome_nt_group_consensus_summary.tsv")
    for row in aa_group:
        row["sequence_type"] = "amino_acid"
    for row in nt_group:
        row["sequence_type"] = "genome_nt"
    return aa_group, nt_group


def load_frequency_rows(package_dir: Path) -> list[dict[str, str]]:
    aa_freq = read_tsv(package_dir / "amino_acid_mutation_frequency_by_group.tsv")
    nt_freq = read_tsv(package_dir / "genome_nt_mutation_frequency_by_group.tsv")
    return aa_freq + nt_freq


def build_heatmap(aa_group: list[dict[str, str]], nt_group: list[dict[str, str]], out_dir: Path) -> list[Path]:
    rows = aa_group + nt_group
    matrix = pd.DataFrame(index=GROUP_ORDER)
    for target in TARGET_ORDER:
        for seq_type in ["amino_acid", "genome_nt"]:
            col = f"{TARGET_LABEL[target]} {SEQ_LABEL[seq_type]}"
            values = {}
            for row in rows:
                if row["target"] == target and row["sequence_type"] == seq_type:
                    values[row["group"]] = parse_float(row["consensus_difference_percent_vs_wild_like_baseline"])
            matrix[col] = [values.get(group, 0.0) for group in GROUP_ORDER]

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    im = ax.imshow(matrix.values, cmap="magma_r", aspect="auto", vmin=0)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    fig.suptitle("KG sequence difference vs KG1/KG2 wild-like baseline", fontsize=14, y=0.97)
    ax.set_xlabel("")
    ax.set_ylabel("")
    for y_idx, group in enumerate(matrix.index):
        for x_idx, col in enumerate(matrix.columns):
            value = matrix.loc[group, col]
            color = "white" if value > matrix.values.max() * 0.55 else "black"
            ax.text(x_idx, y_idx, f"{value:.2f}%", ha="center", va="center", color=color, fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("difference percent")
    fig.text(
        0.5,
        0.025,
        "Baseline: KG1 + KG2 Ty-1 symptomless groups. KG3-6/REC are symptomatic groups.",
        fontsize=9,
        color="#444444",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    png = out_dir / "kg_difference_heatmap.png"
    svg = out_dir / "kg_difference_heatmap.svg"
    fig.savefig(png, dpi=220, bbox_inches="tight", pad_inches=0.1)
    fig.savefig(svg, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return [png, svg]


def marker_color(seq_type: str, char: str) -> str:
    if char == ".":
        return "#FFFFFF"
    if char == "-":
        return "#BDBDBD"
    if seq_type == "genome_nt":
        return {
            "A": "#4C78A8",
            "C": "#54A24B",
            "G": "#F58518",
            "T": "#E45756",
            "N": "#9D9D9D",
        }.get(char.upper(), "#D55E00")
    return "#D55E00"


def make_pymsaviz_diff(
    group_rows: list[dict[str, str]],
    target: str,
    seq_type: str,
    fasta_dir: Path,
    out_dir: Path,
) -> list[Path]:
    target_rows = [row for row in group_rows if row["target"] == target]
    by_group = {row["group"]: row for row in target_rows}
    baseline = by_group["KG1"]["consensus_sequence"]
    records = [("WILD_KG1KG2_ref", baseline)]
    for group in GROUP_ORDER:
        row = by_group[group]
        diff = row.get("marked_consensus_vs_wild_like_baseline", "") or "." * len(baseline)
        records.append((group, diff))

    fasta = fasta_dir / f"{target}_{seq_type}_diff_msa.fa"
    write_fasta(fasta, records)

    changed_positions: set[int] = set()
    for row in target_rows:
        display_positions = parse_ranges(row.get("changed_positions_vs_wild_like_baseline", ""))
        if seq_type == "genome_nt":
            display_positions = [pos - TARGET_NT_START[target] + 1 for pos in display_positions]
        changed_positions.update(pos for pos in display_positions if 1 <= pos <= len(baseline))

    wrap_length = 100 if seq_type == "genome_nt" else 90
    ticks_interval = 50 if seq_type == "genome_nt" else 10
    x_unit_size = 0.09 if seq_type == "genome_nt" else 0.13
    viz = MsaViz(
        fasta,
        format="fasta",
        color_scheme="None",
        wrap_length=wrap_length,
        show_grid=True,
        show_count=False,
        show_consensus=False,
    )
    viz.set_plot_params(ticks_interval=ticks_interval, x_unit_size=x_unit_size, y_unit_size=0.27)

    def custom_color_func(row_pos: int, col_pos: int, seq_char: str, msa) -> str | None:
        if row_pos == 0:
            return "#EFEFEF"
        return marker_color(seq_type, seq_char)

    viz.set_custom_color_func(custom_color_func)
    if 0 < len(changed_positions) <= 120:
        viz.add_markers(sorted(changed_positions), marker="v", color="#333333", size=4)

    label = f"{target}_{seq_type}_pymsaviz_diff"
    png = out_dir / f"{label}.png"
    svg = out_dir / f"{label}.svg"
    
    viz.savefig(png, dpi=220, pad_inches=0.1)
    viz.savefig(svg, dpi=220, pad_inches=0.1)
    return [fasta, png, svg]


def build_lollipop(freq_rows: list[dict[str, str]], target: str, seq_type: str, out_dir: Path) -> list[Path]:
    rows = [
        row for row in freq_rows
        if row["target"] == target
        and row["sequence_type"] == seq_type
        and parse_float(row.get("frequency", "")) >= 0.5
    ]
    rows.sort(key=lambda row: (GROUP_ORDER.index(row["group"]), int(float(row["position"] or 0))))

    fig_width = 12.5 if target == "C4" and seq_type == "genome_nt" else 10.5
    fig, ax = plt.subplots(figsize=(fig_width, 4.2))
    y_positions = {group: idx for idx, group in enumerate(GROUP_ORDER)}

    for row in rows:
        group = row["group"]
        x = int(float(row["position"]))
        y = y_positions[group]
        freq = parse_float(row.get("frequency_percent", ""))
        size = 25 + freq * 1.5
        ax.vlines(x, y - 0.28, y + 0.28, color="#D0D0D0", linewidth=0.8, zorder=1)
        ax.scatter(
            [x],
            [y],
            s=size,
            color=GROUP_COLORS[group],
            edgecolor="black",
            linewidth=0.4,
            alpha=0.92,
            zorder=2,
        )

    if len(rows) <= 18:
        for row in rows:
            x = int(float(row["position"]))
            y = y_positions[row["group"]]
            token = row["mutation_vs_wild_like_baseline"]
            ax.text(x, y + 0.28, token, rotation=45, fontsize=7, ha="left", va="bottom")

    ax.set_yticks(range(len(GROUP_ORDER)), GROUP_ORDER)
    ax.invert_yaxis()
    ax.set_title(f"{TARGET_LABEL[target]} {SEQ_LABEL[seq_type]} high-frequency mutation positions", fontsize=12, pad=10)
    ax.set_xlabel("reference genome coordinate" if seq_type == "genome_nt" else "amino-acid position")
    ax.set_ylabel("")
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.6)
    ax.text(
        0.01,
        -0.23,
        "Only mutations present in >=50% of isolates within a KG group are shown. Point size scales with frequency.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    base = out_dir / f"{target}_{seq_type}_mutation_position_map"
    png = base.with_suffix(".png")
    svg = base.with_suffix(".svg")
    fig.savefig(png, dpi=220, bbox_inches="tight", pad_inches=0.1)
    fig.savefig(svg, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return [png, svg]


def build_kg3_route_contrast(
    aa_group: list[dict[str, str]],
    nt_group: list[dict[str, str]],
    out_dir: Path,
) -> list[Path]:
    noncoding_package = find_latest_noncoding_package()
    if noncoding_package is None:
        return []

    freq_path = noncoding_package / "ir_noncoding_mutation_frequency_by_group.tsv"
    if not freq_path.exists():
        freq_path = noncoding_package / "nt_mutation_frequency_by_group.tsv"
    noncoding_freq = read_tsv(freq_path)
    promoter_c28g = {group: 0.0 for group in GROUP_ORDER}
    ir_c28g = {group: 0.0 for group in GROUP_ORDER}
    for row in noncoding_freq:
        mutation = row.get("mutation_vs_wild_like_baseline") or row.get("mutation_vs_wild_consensus")
        region_key = row.get("region") or row.get("entity")
        if mutation != "C28G":
            continue
        if region_key in {"IR_1_154_NONCODING", "win_v1_promoter"}:
            promoter_c28g[row["group"]] = parse_float(row.get("frequency_percent", ""))
        elif region_key in {"IR_FULL_NONCODING", "win_ir_full"}:
            ir_c28g[row["group"]] = parse_float(row.get("frequency_percent", ""))

    c4_aa = {
        row["group"]: parse_float(row["consensus_difference_percent_vs_wild_like_baseline"])
        for row in aa_group
        if row["target"] == "C4"
    }
    c4_nt = {
        row["group"]: parse_float(row["consensus_difference_percent_vs_wild_like_baseline"])
        for row in nt_group
        if row["target"] == "C4"
    }
    columns = [
        "V1 promoter\nC28G frequency",
        "Full IR\nC28G frequency",
        "C4 amino-acid\ndifference",
        "C4 genome/CDS\ndifference",
    ]
    values = [
        [promoter_c28g[group], ir_c28g[group], c4_aa.get(group, 0.0), c4_nt.get(group, 0.0)]
        for group in GROUP_ORDER
    ]

    fig, ax = plt.subplots(figsize=(10.8, 5.1))
    im = ax.imshow(values, cmap="viridis", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(GROUP_ORDER)), GROUP_ORDER)
    fig.suptitle("KG3 route contrast: noncoding signal without C4 coding shift", fontsize=14, y=0.98)
    for y_idx, group in enumerate(GROUP_ORDER):
        for x_idx, _ in enumerate(columns):
            value = values[y_idx][x_idx]
            color = "white" if value > 45 else "black"
            ax.text(x_idx, y_idx, f"{value:.1f}%", ha="center", va="center", color=color, fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("percent")
    fig.text(
        0.5,
        0.02,
        "KG3 is not defined by a unique coding mutation. It is best read as a noncoding/IR signal with little or no C4 coding shift.",
        fontsize=9,
        color="#444444",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    png = out_dir / "kg3_route_contrast_noncoding_vs_c4.png"
    svg = out_dir / "kg3_route_contrast_noncoding_vs_c4.svg"
    fig.savefig(png, dpi=220, bbox_inches="tight", pad_inches=0.1)
    fig.savefig(svg, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    html = out_dir / "KG3_ROUTE_CONTRAST.html"
    fig_plotly = go.Figure(
        data=go.Heatmap(
            z=values,
            x=[col.replace("\n", "<br>") for col in columns],
            y=GROUP_ORDER,
            colorscale="Viridis",
            zmin=0,
            zmax=100,
            text=[[f"{value:.1f}%" for value in row] for row in values],
            texttemplate="%{text}",
            hovertemplate="group=%{y}<br>metric=%{x}<br>value=%{z:.3f}%<extra></extra>",
            colorbar=dict(title="percent"),
        )
    )
    fig_plotly.update_layout(
        title="KG3 route contrast: noncoding signal without C4 coding shift",
        template="plotly_white",
        width=980,
        height=560,
        margin=dict(l=80, r=40, t=80, b=80),
    )
    fig_plotly.write_html(html, include_plotlyjs=True, full_html=True)

    return [png, svg, html]


def build_plotly_dashboard(
    aa_group: list[dict[str, str]],
    nt_group: list[dict[str, str]],
    freq_rows: list[dict[str, str]],
    out_dir: Path,
) -> Path:
    rows = aa_group + nt_group
    columns = []
    heat_values = []
    for target in TARGET_ORDER:
        for seq_type in ["amino_acid", "genome_nt"]:
            columns.append(f"{TARGET_LABEL[target]}<br>{SEQ_LABEL[seq_type]}")
    for group in GROUP_ORDER:
        heat_row = []
        for target in TARGET_ORDER:
            for seq_type in ["amino_acid", "genome_nt"]:
                found = next(
                    row for row in rows
                    if row["group"] == group and row["target"] == target and row["sequence_type"] == seq_type
                )
                heat_row.append(parse_float(found["consensus_difference_percent_vs_wild_like_baseline"]))
        heat_values.append(heat_row)

    fig = make_subplots(
        rows=3,
        cols=1,
        row_heights=[0.32, 0.34, 0.34],
        vertical_spacing=0.11,
        specs=[[{"type": "heatmap"}], [{"type": "scatter"}], [{"type": "scatter"}]],
        subplot_titles=[
            "KG difference percent vs KG1/KG2 wild-like baseline",
            "Amino-acid mutation positions, frequency >= 50%",
            "Genome/CDS nucleotide mutation positions, frequency >= 50%",
        ],
    )
    fig.add_trace(
        go.Heatmap(
            z=heat_values,
            x=columns,
            y=GROUP_ORDER,
            colorscale="Magma",
            reversescale=True,
            text=[[f"{value:.2f}%" for value in row] for row in heat_values],
            texttemplate="%{text}",
            hovertemplate="group=%{y}<br>target=%{x}<br>difference=%{z:.3f}%<extra></extra>",
            colorbar=dict(title="difference %"),
        ),
        row=1,
        col=1,
    )

    for row_idx, seq_type in [(2, "amino_acid"), (3, "genome_nt")]:
        for target in TARGET_ORDER:
            subset = [
                row for row in freq_rows
                if row["target"] == target
                and row["sequence_type"] == seq_type
                and parse_float(row.get("frequency", "")) >= 0.5
            ]
            if not subset:
                continue
            fig.add_trace(
                go.Scatter(
                    x=[int(float(row["position"])) for row in subset],
                    y=[row["group"] for row in subset],
                    mode="markers",
                    name=f"{TARGET_LABEL[target]} {SEQ_LABEL[seq_type]}",
                    marker=dict(
                        size=[8 + parse_float(row.get("frequency_percent", "")) / 5 for row in subset],
                        color="#D55E00" if target == "C4" else "#0072B2",
                        opacity=0.78,
                        line=dict(width=0.6, color="black"),
                    ),
                    text=[row["mutation_vs_wild_like_baseline"] for row in subset],
                    customdata=[
                        [
                            row["count"],
                            row["n_isolates"],
                            row["frequency_percent"],
                            row.get("position_region", ""),
                        ]
                        for row in subset
                    ],
                    hovertemplate=(
                        "mutation=%{text}<br>group=%{y}<br>position=%{x}<br>"
                        "count=%{customdata[0]}/%{customdata[1]}<br>"
                        "frequency=%{customdata[2]}%<br>region=%{customdata[3]}<extra></extra>"
                    ),
                ),
                row=row_idx,
                col=1,
            )

    fig.update_yaxes(categoryorder="array", categoryarray=GROUP_ORDER, autorange="reversed", row=2, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=GROUP_ORDER, autorange="reversed", row=3, col=1)
    fig.update_xaxes(title_text="amino-acid position", row=2, col=1)
    fig.update_xaxes(title_text="reference genome coordinate", row=3, col=1)
    fig.update_layout(
        title="TYLCV V1/CP and C4 route visualization package",
        height=980,
        width=1180,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        margin=dict(l=80, r=30, t=80, b=120),
    )
    html = out_dir / "KG_ROUTE_VISUAL_DASHBOARD.html"
    fig.write_html(html, include_plotlyjs=True, full_html=True)
    return html


def write_readme(out_dir: Path, package_dir: Path, outputs: list[Path]) -> Path:
    lines = [
        "# V1/C4 시각화 자료",
        "",
        "## 사용한 도구",
        "",
        "- `pyMSAviz`: multiple sequence alignment를 PNG/SVG로 시각화하는 도구입니다. 이번 자료에서는 KG별 alignment diff 그림을 만드는 데 사용했습니다.",
        "- `matplotlib`: KG별 차이율 heatmap과 변이 위치 map을 만드는 데 사용했습니다.",
        "- `plotly`: 마우스를 올려 mutation, 빈도, 위치를 확인할 수 있는 self-contained HTML dashboard를 만드는 데 사용했습니다.",
        "",
        "## 참고 링크",
        "",
        "- pyMSAviz documentation: https://moshi4.github.io/pyMSAviz/api-docs/msaviz/",
        "- pyGenomeViz documentation: https://moshi4.github.io/pyGenomeViz/api-docs/genomeviz/",
        "- Plotly HTML export documentation: https://plotly.com/python/interactive-html-export/",
        "",
        "## 해석 기준",
        "",
        "- `KG1`과 `KG2`는 Ty-1 보유 토마토에서 감염 증상이 없는 wild-like baseline입니다.",
        "- `KG3`, `KG4`, `KG5`, `KG6`, `REC`는 증상이 있는 group입니다.",
        "- 그림과 표에서 표시되는 변화는 KG1/KG2 baseline 밖으로 벗어난 변화입니다.",
        "- `pyMSAviz diff` 그림에서 `.`은 KG1/KG2 baseline 안에 들어가는 상태이고, 글자가 표시된 곳은 baseline 밖으로 벗어난 위치입니다.",
        "- `C4`의 nucleotide 위치는 plus-strand reference genome coordinate이고, amino acid 변화는 reverse-complement CDS 번역 기준입니다.",
        "- C4 KG5/KG6의 `ins98L` 같은 insertion은 baseline coordinate 밖에 놓이므로 alignment diff 그림보다 mutation frequency TSV와 dashboard hover 정보에서 확인하는 것이 정확합니다.",
        "",
        "## 주요 파일",
        "",
        "- `KG_ROUTE_VISUAL_DASHBOARD.html`: heatmap과 mutation-position scatter를 한 화면에서 보는 인터랙티브 HTML입니다.",
        "- `KG3_ROUTE_CONTRAST.html`: KG3가 단일 coding 변이가 아니라 noncoding/IR 신호와 C4 coding-shift 부재의 조합으로 보이는지 확인하는 인터랙티브 HTML입니다.",
        "- `kg_difference_heatmap.png`: KG별 V1/C4 amino-acid 및 genome nucleotide 차이율 요약입니다.",
        "- `kg3_route_contrast_noncoding_vs_c4.png`: V1 promoter/IR C28G 빈도와 C4 coding 차이를 함께 보여주는 KG3 route contrast 그림입니다.",
        "- `*_pymsaviz_diff.png`: KG별 sequence diff alignment 그림입니다.",
        "- `*_mutation_position_map.png`: 50% 이상 반복되는 변이 위치 map입니다.",
        "- `msa_diff_fastas/*.fa`: pyMSAviz에 넣은 diff alignment FASTA입니다.",
        "",
        "## 생성 위치",
        "",
        f"- 원 패키지: `{package_dir.name}`",
        f"- 생성일: `{date.today().isoformat()}`",
        "",
        "## 생성 파일 목록",
        "",
    ]
    for path in sorted(outputs, key=lambda item: str(item)):
        lines.append(f"- `{path.relative_to(out_dir).as_posix()}`")
    readme = out_dir / "VISUALIZATION_README_KO.md"
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return readme


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    package_dir = args.package_dir.resolve() if args.package_dir else find_latest_package().resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else package_dir / "visualizations"
    fasta_dir = out_dir / "msa_diff_fastas"
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_dir.mkdir(parents=True, exist_ok=True)

    aa_group, nt_group = load_group_summaries(package_dir)
    freq_rows = load_frequency_rows(package_dir)

    outputs: list[Path] = []
    outputs.extend(build_heatmap(aa_group, nt_group, out_dir))
    outputs.extend(build_kg3_route_contrast(aa_group, nt_group, out_dir))
    for group_rows, seq_type in [(aa_group, "amino_acid"), (nt_group, "genome_nt")]:
        for target in TARGET_ORDER:
            outputs.extend(make_pymsaviz_diff(group_rows, target, seq_type, fasta_dir, out_dir))
            outputs.extend(build_lollipop(freq_rows, target, seq_type, out_dir))

    dashboard = build_plotly_dashboard(aa_group, nt_group, freq_rows, out_dir)
    outputs.append(dashboard)

    manifest_rows = [
        {
            "file": path.relative_to(out_dir).as_posix(),
            "kind": path.suffix.lstrip(".").lower(),
            "bytes": path.stat().st_size,
        }
        for path in outputs
    ]
    write_tsv(out_dir / "visualization_manifest.tsv", manifest_rows, ["file", "kind", "bytes"])
    outputs.append(out_dir / "visualization_manifest.tsv")
    readme = write_readme(out_dir, package_dir, outputs)
    outputs.append(readme)
    (out_dir / "visualization_manifest.json").write_text(
        json.dumps(
            {
                "created": date.today().isoformat(),
                "package_dir": str(package_dir),
                "tooling": ["pyMSAviz", "matplotlib", "plotly"],
                "outputs": [path.relative_to(out_dir).as_posix() for path in outputs],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    outputs.append(out_dir / "visualization_manifest.json")

    print(f"Wrote visualization assets: {out_dir}")
    print(f"Output files: {len(outputs)}")


if __name__ == "__main__":
    main()
