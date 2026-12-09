from pathlib import Path
import math
import re
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
import pandas as pd

plt.rcParams.update({"svg.fonttype": "none"})

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# This wrote straight into 03_260619_Thesis_Defense/Figure_Table_Assets, which holds
# the assets actually submitted for the 예심. Regenerating there erases the record of
# what was handed in, and the hard-coded path also predates the Master_T reshuffle.
# Output now lands under results/ and the destination can be overridden:
#     python build_submission_asset_pack_2026_06_05.py --out <dir>
_ARG_OUT = None
if "--out" in sys.argv:
    _ARG_OUT = Path(sys.argv[sys.argv.index("--out") + 1])
OUT = _ARG_OUT or (RESULTS / "submission_assets_bonsim_2026-08")
SUPP = OUT / "submission_supplementary_bundle_2026-06-05"
ACC_RE = re.compile(r"[A-Z]{1,4}\d+\.\d+$")


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SUPP.mkdir(parents=True, exist_ok=True)


def save_md_table(df: pd.DataFrame, path: Path) -> None:
    cols = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in df.iterrows():
        vals = []
        for col in cols:
            val = row[col]
            if isinstance(val, float):
                if math.isnan(val):
                    vals.append("")
                else:
                    vals.append(f"{val:.4f}".rstrip("0").rstrip("."))
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def wrap(text: str, width: int = 24) -> str:
    words = str(text).split()
    out = []
    line = []
    count = 0
    for word in words:
        add = len(word) + (1 if line else 0)
        if count + add > width:
            out.append(" ".join(line))
            line = [word]
            count = len(word)
        else:
            line.append(word)
            count += add
    if line:
        out.append(" ".join(line))
    return "\n".join(out)


def route_color(route: str) -> str:
    mapping = {
        "wild_like": "#4C78A8",
        "KG3_like": "#F58518",
        "KG46_REC_like": "#54A24B",
        "escape_unresolved": "#7F7F7F",
        "ambiguous": "#B0B0B0",
        "kg46_like": "#54A24B",
        "kg3_like": "#F58518",
    }
    return mapping.get(route, "#7F7F7F")


def route_label(route: str) -> str:
    """그림 안에 찍히는 이름. 본문 표기와 맞춘다 (코드명 노출 금지)."""
    return {
        "wild_like": "wild-like",
        "KG3_like": "KG3-like",
        "kg3_like": "KG3-like",
        "KG46_REC_like": "KG4,5/REC-like",
        "kg46_like": "KG4,5/REC-like",
        "escape_unresolved": "unresolved",
        "ambiguous": "ambiguous",
    }.get(route, route)


def add_panel_label(ax, label: str) -> None:
    ax.text(-0.02, 1.05, label, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left")


def load_inputs() -> dict[str, pd.DataFrame]:
    return {
        "mechanism": pd.read_csv(RESULTS / "kg_mechanism_model_v2" / "mechanism_dataset.tsv", sep="\t"),
        "route_pred": pd.read_csv(RESULTS / "kg_mechanism_model_v2" / "route_specific_inference" / "all_isolates_predictions.tsv", sep="\t"),
        "strain_manifest": pd.read_csv(RESULTS / "kg_211_update_2026-06-02" / "kg_211_update_publication_harmonized_manifest.tsv", sep="\t"),
        "stage1_prelim": pd.read_csv(RESULTS / "kg_mechanism_model_v2" / "model_selection_and_linear_attribution_2026-06-04" / "stage1_preliminary_model_screen.tsv", sep="\t"),
        "stage3_prelim": pd.read_csv(RESULTS / "kg_mechanism_model_v2" / "model_selection_and_linear_attribution_2026-06-04" / "stage3_preliminary_model_screen.tsv", sep="\t"),
        "val_battery": pd.read_csv(RESULTS / "kg_mechanism_model_v2" / "selected_model_validation_battery_2026-06-04" / "summary.tsv", sep="\t"),
        "stage2_summary": pd.read_csv(RESULTS / "kg_mechanism_model_v2" / "stage2_subtype_results" / "summary.tsv", sep="\t"),
        "direct3": pd.read_csv(RESULTS / "kg_mechanism_model_v2" / "direct_korean_3class_benchmark_2026-06-04" / "summary.tsv", sep="\t"),
        "policy": pd.read_csv(RESULTS / "kg_mechanism_model_v2" / "abstention_benchmark_2026-06-04" / "policy_summary.tsv", sep="\t"),
        "stage2_family": pd.read_csv(RESULTS / "kg_mechanism_model_v2" / "cv_scheme_and_stage2_native_contrib_2026-06-04" / "stage2_xgboost_native_contrib_family_summary.tsv", sep="\t"),
        "kg3_anchor_route": pd.read_csv(RESULTS / "model_review" / "kg3_anchor_vs_routecall_2026-03-31.tsv", sep="\t"),
        "rec_late": pd.read_csv(RESULTS / "rec_breakpoint_analysis" / "transition_consensus" / "rec_late_window_support.tsv", sep="\t"),
        "rec_diag": pd.read_csv(RESULTS / "rec_breakpoint_analysis" / "sequence_snapshot_evidence" / "rec_w47_w49_diagnostic_sites.tsv", sep="\t"),
        "af3": pd.read_csv(RESULTS / "af3_actual_runs_2026-03-31" / "af3_top_model_summary.tsv", sep="\t"),
    }


def manifest_identifier(df: pd.DataFrame) -> pd.Series:
    """The per-isolate identifier, whichever manifest generation is loaded.

    The 194-panel manifest keyed on `record_id`; the 211 update workbook keys on
    `accession` and carries the previous key as `matched_current_record_id`. Prefer
    the old key where it exists so provenance stays comparable with the 예심 table,
    and fall back to the accession for the newly added isolates.
    """
    for col in ("record_id", "matched_current_record_id", "accession"):
        if col in df.columns:
            series = df[col].astype(str)
            if col != "record_id" and "accession" in df.columns:
                series = series.where(series.str.strip().ne("") & series.ne("nan"),
                                      df["accession"].astype(str))
            return series
    raise KeyError("manifest carries none of record_id / matched_current_record_id / accession")


def restrict_manifest_to_panel(manifest: pd.DataFrame, mechanism: pd.DataFrame) -> pd.DataFrame:
    """Keep exactly one manifest row per isolate in the modelled panel.

    The manifest lists all 211 accessions while the panel holds 201 unique
    sequences, because ten accessions are exact duplicates of a record already
    present. Left unfiltered, Table 1 reported `n isolates` from the panel and the
    accession/local split from the manifest, so the two columns disagreed by
    exactly those ten rows (KG1 -2, KG4 -2, KG5 -6).
    """
    ids = set(mechanism["record_id"].astype(str))
    acc = manifest["accession"].astype(str)

    # isolates the panel names by accession match one manifest row each
    direct = manifest[acc.isin(ids)]

    # the rest are named by their original panel record; several accessions can
    # point at one such record, so take one row per record
    remaining = ids - set(direct["accession"].astype(str))
    if "matched_current_record_id" in manifest.columns and remaining:
        via_record = manifest[manifest["matched_current_record_id"].astype(str).isin(remaining)]
        via_record = via_record.drop_duplicates(subset="matched_current_record_id", keep="first")
        return pd.concat([direct, via_record], ignore_index=True)
    return direct


def ensure_strain_publication(df: pd.DataFrame) -> pd.DataFrame:
    """Give a frame a publication-facing strain column if it only carries `group`.

    Only the 211 manifest ships `strain_publication`; the mechanism dataset and the
    route predictions carry `group`. Those are the same labels once KG6 - an
    unpublished internal split of KG5 - is merged, so derive the column rather than
    requiring an upstream step that no script actually produces.
    """
    if "strain_publication" in df.columns:
        return df
    out = df.copy()
    out["strain_publication"] = out["group"].replace({"KG6": "KG5"})
    return out


def make_table1(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    mechanism = ensure_strain_publication(data["mechanism"])
    strain_manifest = ensure_strain_publication(
        restrict_manifest_to_panel(data["strain_manifest"], mechanism)
    )
    route_pred = ensure_strain_publication(data["route_pred"])
    # Provenance is decided by the identifier, not by the strain label. The 04-03
    # build read `record_id`; this line was later pointed at `strain_publication`,
    # which only ever holds "KG1".."REC", so ACC_RE never matched and every group
    # would have been reported as 100% local_project_id.
    strain_manifest["accession_status"] = manifest_identifier(strain_manifest).apply(
        lambda x: "accession_backed" if ACC_RE.search(str(x)) else "local_project_id"
    )
    # One headline route per group. Taking distinct (group, route_call) pairs
    # duplicated a group's row whenever any of its isolates got a different call -
    # KG3 and KG5 each appeared twice, once as their route and once as
    # escape_unresolved. The headline is the majority call.
    route_map = (
        route_pred.groupby("strain_publication")["route_call"]
        .agg(lambda s: s.value_counts().idxmax())
        .rename("headline_route")
        .reset_index()
    )
    route_counts = mechanism.groupby("strain_publication").size().rename("n_isolates").reset_index()
    status_counts = strain_manifest.groupby(["strain_publication", "accession_status"]).size().unstack(fill_value=0).reset_index()
    table1 = route_counts.merge(route_map, on="strain_publication", how="left").merge(status_counts, on="strain_publication", how="left")

    def phenotype_label(strain_publication: str) -> str:
        return "wild-like reference" if strain_publication in {"KG1", "KG2"} else "escape-associated"

    def source_note(row) -> str:
        acc = int(row.get("accession_backed", 0))
        loc = int(row.get("local_project_id", 0))
        if acc and not loc:
            return "accession-backed Korean full genomes"
        if loc and not acc:
            return "project-local Korean sequence collection"
        if acc and loc:
            return "mixed accession-backed and local identifiers"
        return "not resolved"

    table1["phenotype_group"] = table1["strain_publication"].map(phenotype_label)
    table1["source_summary"] = table1.apply(source_note, axis=1)
    table1 = table1[["strain_publication", "n_isolates", "phenotype_group", "headline_route", "accession_backed", "local_project_id", "source_summary"]].sort_values("strain_publication")
    table1.columns = ["Group", "n isolates", "Phenotype grouping", "Headline route", "Accession-backed n", "Local ID n", "Source summary"]
    table1.to_csv(OUT / "table1_korean_panel_summary.tsv", sep="\t", index=False)
    save_md_table(table1, OUT / "table1_korean_panel_summary.md")
    return table1


def _metric_row(df: pd.DataFrame, task: str, model: str, metric: str) -> pd.Series:
    return df[(df["task"] == task) & (df["model"] == model) & (df["metric"] == metric) & (df["section"] == "bootstrap_ci")].iloc[0]


def make_table2(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    val_battery = data["val_battery"]
    stage2_summary = data["stage2_summary"]
    direct3 = data["direct3"]

    s1_auc = _metric_row(val_battery, "stage1_group_pair_compact", "logreg_l2_c1", "roc_auc")
    s1_f1 = _metric_row(val_battery, "stage1_group_pair_compact", "logreg_l2_c1", "f1")
    s1_bal = _metric_row(val_battery, "stage1_group_pair_compact", "logreg_l2_c1", "balanced_accuracy")
    s1e_auc = _metric_row(val_battery, "stage1_group_pair_compact", "extra_trees_shallow", "roc_auc")
    s1e_f1 = _metric_row(val_battery, "stage1_group_pair_compact", "extra_trees_shallow", "f1")
    s1e_bal = _metric_row(val_battery, "stage1_group_pair_compact", "extra_trees_shallow", "balanced_accuracy")
    s3_auc = _metric_row(val_battery, "stage3_kg3_vs_wild_route", "logreg_l2_c1", "roc_auc")
    s3_f1 = _metric_row(val_battery, "stage3_kg3_vs_wild_route", "logreg_l2_c1", "f1")
    s3_bal = _metric_row(val_battery, "stage3_kg3_vs_wild_route", "logreg_l2_c1", "balanced_accuracy")
    stage2_xgb = stage2_summary[(stage2_summary["model"] == "xgboost") & (stage2_summary["feature_set"] == "kg3_route")].iloc[0]
    direct_best = direct3[(direct3["system"] == "direct_multiclass") & (direct3["model"] == "xgboost_multiclass")].iloc[0]
    hier = direct3[direct3["system"] == "hierarchical_forced3class"].iloc[0]

    def fmt_ci(row: pd.Series) -> str:
        return f"[{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]"

    rows = [
        {"Task layer": "Stage 1 general escape", "Selected system": "logreg_l2_c1", "AUC (mean)": round(float(s1_auc["mean"]), 3), "F1 (mean)": round(float(s1_f1["mean"]), 3), "Balanced accuracy": round(float(s1_bal["mean"]), 3), "95% CI note": f"ROC AUC {fmt_ci(s1_auc)}; F1 {fmt_ci(s1_f1)}", "Why retained": "main interpretable reference model"},
        {"Task layer": "Stage 1 non-linear support", "Selected system": "extra_trees_shallow", "AUC (mean)": round(float(s1e_auc["mean"]), 3), "F1 (mean)": round(float(s1e_f1["mean"]), 3), "Balanced accuracy": round(float(s1e_bal["mean"]), 3), "95% CI note": "bootstrap CI available in validation battery", "Why retained": "best broad-screen mean-rank in stage 1"},
        {"Task layer": "Stage 2 escape subtype", "Selected system": "xgboost (kg3_route)", "AUC (mean)": round(float(stage2_xgb["roc_auc_mean"]), 3), "F1 (mean)": round(float(stage2_xgb["f1_mean"]), 3), "Balanced accuracy": round(float(stage2_xgb["balanced_accuracy_mean"]), 3), "95% CI note": "5-fold grouped mean; native contribution exported", "Why retained": "near-ceiling subtype separation with IR-heavy contribution"},
        {"Task layer": "Stage 3 KG3 route recovery", "Selected system": "logreg_l2_c1", "AUC (mean)": round(float(s3_auc["mean"]), 3), "F1 (mean)": round(float(s3_f1["mean"]), 3), "Balanced accuracy": round(float(s3_bal["mean"]), 3), "95% CI note": f"ROC AUC {fmt_ci(s3_auc)}; F1 {fmt_ci(s3_f1)}", "Why retained": "claim-ready KG3 route model"},
        {"Task layer": "Direct Korean-only 3-class benchmark", "Selected system": "xgboost_multiclass", "AUC (mean)": round(float(direct_best["macro_roc_auc_ovr_mean"]), 3), "F1 (mean)": round(float(direct_best["macro_f1_mean"]), 3), "Balanced accuracy": round(float(direct_best["balanced_accuracy_mean"]), 3), "95% CI note": "5-fold grouped mean", "Why retained": "best flat benchmark for sanity check only"},
        {"Task layer": "Hierarchical 3-class comparator", "Selected system": "hierarchical route caller", "AUC (mean)": round(float(hier["macro_roc_auc_ovr_mean"]), 3), "F1 (mean)": round(float(hier["macro_f1_mean"]), 3), "Balanced accuracy": round(float(hier["balanced_accuracy_mean"]), 3), "95% CI note": "5-fold grouped mean", "Why retained": "keeps route interpretation and unresolved state"},
    ]
    table2 = pd.DataFrame(rows)
    table2.to_csv(OUT / "table2_selected_model_metrics.tsv", sep="\t", index=False)
    save_md_table(table2, OUT / "table2_selected_model_metrics.md")
    return table2


def make_table3(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    policy = data["policy"]
    policy_map = {"current_locked_policy": "locked_default", "abstain_only_margin020_escape070": "abstain_only_margin020_escape070", "margin020_escape070": "sensitivity_margin020_escape070"}
    use = policy[policy["policy"].isin(policy_map)].copy()
    use["Policy"] = use["policy"].map(policy_map)
    use["Interpretation role"] = use["Policy"].map({"locked_default": "headline route-calling policy", "abstain_only_margin020_escape070": "strict non-relabeling overlay", "sensitivity_margin020_escape070": "sensitivity-only overlay"})
    use = use[["Policy", "coverage", "unresolved_fraction", "retained_balanced_accuracy", "retained_macro_f1", "Interpretation role"]]
    use.columns = ["Policy", "Coverage", "Unresolved fraction", "Retained balanced accuracy", "Retained macro F1", "Interpretation role"]
    for col in ["Coverage", "Unresolved fraction", "Retained balanced accuracy", "Retained macro F1"]:
        use[col] = use[col].round(4)
    use.to_csv(OUT / "table3_route_policy_comparison.tsv", sep="\t", index=False)
    save_md_table(use, OUT / "table3_route_policy_comparison.md")
    return use

def build_supplementary_bundle(data: dict[str, pd.DataFrame]) -> None:
    strain_manifest = ensure_strain_publication(
        restrict_manifest_to_panel(data["strain_manifest"], ensure_strain_publication(data["mechanism"]))
    )
    strain_manifest["record_id"] = manifest_identifier(strain_manifest)
    strain_manifest["group"] = strain_manifest.get("group", strain_manifest["strain_publication"])
    strain_manifest["accession_status"] = strain_manifest["record_id"].apply(
        lambda x: "accession_backed" if ACC_RE.search(str(x)) else "local_project_id"
    )
    # the 211 workbook names these differently from the 194 manifest
    for want, alts in (
        ("description", ("description", "viral name", "Isolate")),
        ("source_file", ("source_file", "source_workbook")),
        ("phenotype", ("phenotype", "Predicted label", "predicted_label")),
    ):
        if want not in strain_manifest.columns:
            for alt in alts:
                if alt in strain_manifest.columns:
                    strain_manifest[want] = strain_manifest[alt]
                    break
            else:
                strain_manifest[want] = ""
    acc_manifest = strain_manifest[["group", "record_id", "description", "source_file", "phenotype", "accession_status"]].copy()
    acc_manifest.columns = ["Group", "Record ID", "Description", "Source file", "Phenotype", "Accession status"]
    acc_manifest.to_csv(OUT / "submission_isolate_accession_manifest.tsv", sep="\t", index=False)
    acc_manifest.to_csv(SUPP / "Supplementary_Data_S1_Korean_panel_manifest.tsv", sep="\t", index=False)

    fasta_dir = RESULTS / "kg_strain_analysis" / "genomes"
    combined_fasta = SUPP / "Supplementary_Data_S2_Korean_panel_genomes.fasta"
    with combined_fasta.open("w", encoding="utf-8") as out_f:
        for _, row in strain_manifest.sort_values(["group", "record_id"]).iterrows():
            fasta_path = fasta_dir / f"{row['group']}__{row['record_id']}.fasta"
            if fasta_path.exists():
                out_f.write(fasta_path.read_text(encoding="utf-8").strip() + "\n")

    core_table_files = [
        OUT / "table1_korean_panel_summary.tsv",
        OUT / "table2_selected_model_metrics.tsv",
        OUT / "table3_route_policy_comparison.tsv",
        OUT / "submission_isolate_accession_manifest.tsv",
        RESULTS / "kg_mechanism_model_v2" / "model_selection_and_linear_attribution_2026-06-04" / "model_selection_decision_table.tsv",
        RESULTS / "kg_mechanism_model_v2" / "direct_korean_3class_benchmark_2026-06-04" / "summary.tsv",
        RESULTS / "kg_mechanism_model_v2" / "abstention_benchmark_2026-06-04" / "policy_summary.tsv",
        RESULTS / "af3_actual_runs_2026-03-31" / "af3_top_model_summary.tsv",
    ]
    with zipfile.ZipFile(SUPP / "Supplementary_Data_S3_core_result_tables.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for path in core_table_files:
            zf.write(path, arcname=path.name)

    script_paths = [
        ROOT / "scripts" / "analyze_kg_strains.py",
        ROOT / "scripts" / "build_model_selection_and_linear_attribution.py",
        ROOT / "scripts" / "predict_route_specific_escape.py",
        ROOT / "scripts" / "predict_route_specific_escape_from_fasta.py",
        ROOT / "scripts" / "build_submission_asset_pack_2026_04_03.py",
    ]
    with zipfile.ZipFile(SUPP / "Supplementary_Data_S4_analysis_scripts.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for path in script_paths:
            if path.exists():
                zf.write(path, arcname=path.name)

    availability_text = """# Availability of Data and Materials

All Korean phenotype-linked panel manifests, accession-status tables, and full-genome FASTA files used for the supervised analyses are included in the submission supplementary bundle as Supplementary Data S1-S2. Core model-comparison, route-policy, and AF3 summary tables used to generate the main figures and tables are provided as Supplementary Data S3. The analysis scripts used for the submission asset pack and route-calling workflow are provided as Supplementary Data S4. Accession-backed Korean genomes are explicitly listed in the isolate manifest, whereas project-local Korean isolates that currently retain internal identifiers are provided through the packaged FASTA and manifest files distributed with the submission materials.

Public repository release note:
- A GitHub plus Zenodo public mirror can be created from the same bundled files before or at revision if required by the target journal.
- No public repository URL or DOI is inserted here because those records have not yet been minted locally.
"""
    (OUT / "availability_of_data_and_materials_statement_2026-04-03.md").write_text(availability_text, encoding="utf-8")
    (SUPP / "Supplementary_Data_README.md").write_text(availability_text, encoding="utf-8")


def make_figure1(data: dict[str, pd.DataFrame]) -> None:
    mechanism = data["mechanism"]
    fig = plt.figure(figsize=(14, 8), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.5, 0.93, "Korean TYLCV resistance-breaking routes in the supervised panel", ha="center", va="center", fontsize=20, fontweight="bold")
    ax.text(0.5, 0.885, "Sequence-first hierarchical route-calling summary (n = 211)", ha="center", va="center", fontsize=11, color="#555555")
    top_box = FancyBboxPatch((0.28, 0.78), 0.44, 0.08, boxstyle="round,pad=0.012,rounding_size=0.03", fc="#F5F7FA", ec="#D0D6DD", lw=1.5)
    ax.add_patch(top_box)
    ax.text(0.50, 0.82, "Supervised Korean panel", ha="center", va="center", fontsize=16, fontweight="bold")
    ax.text(0.50, 0.795, "phenotype-linked internal framework only", ha="center", va="center", fontsize=10, color="#666666")

    # These counts used to be read from 바탕 화면\분석한것\KG\... , a folder outside the
    # project that no longer exists. Worse, it meant Figure 1 was labelled from a
    # fixed external workbook while Table 1 counted the panel actually being
    # modelled, so the two could disagree. Count the active panel instead.
    group_counts = ensure_strain_publication(data["mechanism"]).groupby("strain_publication").size().to_dict()
    items = [
        ("KG1-2", "wild_like", f"n = {group_counts['KG1'] + group_counts['KG2']}", "wild-like reference\nTy-1 remains effective"),
        ("KG3", "KG3_like", f"n = {group_counts['KG3']}", "IR/V1-weighted\nnoncoding route"),
        ("KG4,5 / REC", "KG4,5/REC-like", f"n = {group_counts.get('KG4', 0) + group_counts.get('KG5', 0) + group_counts.get('KG6', 0) + group_counts.get('REC', 0)}", "C4-centered\ncoding-side route"),
    ]
    xs = [0.16, 0.50, 0.84]
    for x, (title, route, n_text, note) in zip(xs, items):
        color = route_color(route)
        ax.add_patch(FancyArrowPatch((0.50, 0.76), (x, 0.67), arrowstyle="-|>", mutation_scale=18, lw=2.2, color=color, connectionstyle="arc3,rad=0.0"))
        rect = FancyBboxPatch((x - 0.13, 0.58), 0.26, 0.11, boxstyle="round,pad=0.02,rounding_size=0.03", fc=color + "22", ec=color, lw=2)
        ax.add_patch(rect)
        ax.text(x, 0.645, title, ha="center", va="center", fontsize=18, fontweight="bold")
        ax.text(x, 0.612, f"{route}\n{n_text}", ha="center", va="center", fontsize=12)
        ax.text(x, 0.46, note, ha="center", va="center", fontsize=13)

    foot = FancyBboxPatch((0.12, 0.15), 0.76, 0.13, boxstyle="round,pad=0.02,rounding_size=0.02", fc="#FAFBFC", ec="#D9E0E6", lw=1.2)
    ax.add_patch(foot)
    ax.text(0.5, 0.235, "Interpretation", ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(0.5, 0.195, wrap("A single global escape boundary was not sufficient, especially around KG3. The retained framework therefore separates wild_like, KG3_like, and KG4,5/REC-like, while preserving an explicit escape_unresolved state for conservative off-framework or OOD calls.", 100), ha="center", va="center", fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    fig.savefig(OUT / "figure1_route_map_submission.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "figure1_route_map_submission.svg", bbox_inches="tight")
    plt.close(fig)


def make_figure2(data: dict[str, pd.DataFrame]) -> None:
    stage1_prelim = data["stage1_prelim"]
    stage3_prelim = data["stage3_prelim"]
    direct3 = data["direct3"]
    stage2_family = data["stage2_family"]

    direct_best = direct3[(direct3["system"] == "direct_multiclass") & (direct3["model"] == "xgboost_multiclass")].iloc[0]
    hier = direct3[direct3["system"] == "hierarchical_forced3class"].iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor="white")
    fig.suptitle("Twenty-one-model screen and selected-model logic", fontsize=18, fontweight="bold", y=0.98)

    ax = axes[0, 0]
    s1 = stage1_prelim.sort_values("mean_rank").head(6)
    ax.barh(range(len(s1))[::-1], s1["mean_rank"][::-1], color="#4C78A8")
    ax.set_yticks(range(len(s1))[::-1])
    ax.set_yticklabels(s1["model"][::-1])
    ax.set_xlabel("Mean rank (lower is better)")
    ax.set_title("Stage 1 broad screen")
    add_panel_label(ax, "A")

    ax = axes[0, 1]
    s3 = stage3_prelim.sort_values("mean_rank").head(6)
    ax.barh(range(len(s3))[::-1], s3["mean_rank"][::-1], color="#F58518")
    ax.set_yticks(range(len(s3))[::-1])
    ax.set_yticklabels(s3["model"][::-1])
    ax.set_xlabel("Mean rank (lower is better)")
    ax.set_title("Stage 3 broad screen")
    add_panel_label(ax, "B")

    ax = axes[1, 0]
    comp = pd.DataFrame({"System": ["Direct 3-class", "Hierarchical"], "Balanced accuracy": [direct_best["balanced_accuracy_mean"], hier["balanced_accuracy_mean"]], "Macro F1": [direct_best["macro_f1_mean"], hier["macro_f1_mean"]]})
    x = np.arange(len(comp))
    width = 0.34
    ax.bar(x - width / 2, comp["Balanced accuracy"], width, label="Balanced accuracy", color="#54A24B")
    ax.bar(x + width / 2, comp["Macro F1"], width, label="Macro F1", color="#E45756")
    ax.set_xticks(x)
    ax.set_xticklabels(comp["System"])
    ax.set_ylim(0.9, 1.02)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("In-framework 3-class benchmark")
    add_panel_label(ax, "C")

    ax = axes[1, 1]
    fam = stage2_family.sort_values("mean_abs_contribution", ascending=False).head(5)
    ax.barh(range(len(fam))[::-1], fam["mean_abs_contribution"][::-1], color="#72B7B2")
    ax.set_yticks(range(len(fam))[::-1])
    ax.set_yticklabels(fam["family"][::-1])
    ax.set_xlabel("Mean absolute native contribution")
    ax.set_title("Stage 2 xgboost contribution")
    add_panel_label(ax, "D")

    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", color="#EEEEEE", lw=0.8)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "figure2_model_comparison_submission.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "figure2_model_comparison_submission.svg", bbox_inches="tight")
    plt.close(fig)

def make_figure3(data: dict[str, pd.DataFrame]) -> None:
    kg3_anchor_route = data["kg3_anchor_route"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), facecolor="white")
    fig.suptitle("KG3 IR/V1 noncoding block and anchor heterogeneity", fontsize=18, fontweight="bold", y=0.98)

    ax = axes[0, 0]
    ax.set_title("Actionable promoter positions in the locked fragment")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 4)
    ax.hlines([3, 2, 1, 0.2], xmin=5, xmax=96, color="#CCCCCC", lw=2)
    for pos in [28, 45, 84, 96]:
        ax.vlines(pos, ymin=0, ymax=3.4, color="#E0E0E0", lw=1, linestyles="dashed")
    rows = [
        ("KG1 baseline", {28: "C", 45: "A", 84: "G", 96: "G"}, "#4C78A8", 3),
        ("KG3_D35", {28: "G", 45: "G", 84: "G", 96: "G"}, "#F58518", 2),
        ("KG3_IP22", {28: "C", 45: "A", 84: "T", 96: "A"}, "#F58518", 1),
        ("KG4_D10", {28: "G", 45: "G", 84: "G", 96: "G"}, "#54A24B", 0.2),
    ]
    for label, dct, color, y in rows:
        ax.text(2, y, label, va="center", ha="left", fontsize=11, fontweight="bold" if label in {"KG3_D35", "KG3_IP22"} else None)
        for pos, base in dct.items():
            ax.scatter([pos], [y], s=130, color=color, zorder=3)
            ax.text(pos, y, base, ha="center", va="center", fontsize=10, color="white", fontweight="bold")
    for pos in [28, 45, 84, 96]:
        ax.text(pos, 3.6, str(pos), ha="center", va="bottom", fontsize=10)
    ax.axis("off")
    add_panel_label(ax, "A")

    ax = axes[0, 1]
    _k3 = kg3_anchor_route
    _ap = _k3["anchor_pair_positive"].astype(int)
    _nk = len(_k3)
    _vals = [int((_ap == 1).sum()), int(_k3["A45G"].astype(int).sum()), int((_ap == 0).sum())]
    counts = pd.DataFrame({"Signal": ["C28G anchor pair", "A45G", "Anchor-negative KG3"], "n": _vals})
    ax.bar(counts["Signal"], counts["n"], color=["#F58518", "#E45756", "#7F7F7F"])
    ax.set_ylim(0, max(_vals) * 1.45)
    ax.set_ylabel("KG3 complete genomes")
    for idx, val in enumerate(_vals):
        ax.text(idx, val + max(_vals) * 0.03, f"{val}/{_nk}", ha="center", va="bottom", fontsize=11)
    ax.set_title(f"Prevalence inside KG3 (n = {_nk} complete genomes)")
    add_panel_label(ax, "B")

    ax = axes[1, 0]
    anchor_neg = kg3_anchor_route[kg3_anchor_route["anchor_pair_positive"] == 0]
    route_counts_neg = anchor_neg["route_call_locked_default"].value_counts().reindex(["KG3_like", "KG46_REC_like", "wild_like", "escape_unresolved"], fill_value=0)
    ax.bar([route_label(r) for r in route_counts_neg.index], route_counts_neg.values, color=[route_color("KG3_like"), route_color("KG46_REC_like"), route_color("wild_like"), route_color("escape_unresolved")])
    ax.set_ylim(0, max(route_counts_neg.values.max() + 1, 12))
    for idx, val in enumerate(route_counts_neg.values):
        ax.text(idx, val + 0.3, str(int(val)), ha="center", va="bottom", fontsize=11)
    ax.set_title("Anchor-negative KG3 route calls")
    ax.set_ylabel("Isolates")
    ax.tick_params(axis="x", rotation=15)
    add_panel_label(ax, "C")

    ax = axes[1, 1]
    ax.axis("off")
    add_panel_label(ax, "D")
    text = (
        "KG3_D35 represents the anchor-positive core KG3 pattern (28/45 shift), "
        "whereas KG3_IP22 represents the anchor-negative edge-case KG3 pattern (84/96 shift). "
        "All anchor-negative KG3 isolates still route to KG3_like, so KG3 is best written as an "
        "IR/V1-weighted block-level route with internal heterogeneity rather than as one universal promoter SNP story."
    )
    ax.text(0.02, 0.96, wrap(text, 60), ha="left", va="top", fontsize=12,
            linespacing=1.45)
    ax.text(0.02, 0.30, "D35 and KG4_D10 share the practical 28/45 promoter state.\nIP22 instead preserves the KG1-like 28/45 state and shifts at 84/96.", va="top", fontsize=11, linespacing=1.45)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "figure3_kg3_irv1_block_submission.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "figure3_kg3_irv1_block_submission.svg", bbox_inches="tight")
    plt.close(fig)


def make_figure4(data: dict[str, pd.DataFrame]) -> None:
    rec_late = data["rec_late"]
    rec_diag = data["rec_diag"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="white")
    fig.suptitle("REC late-region sequence shift across W47-W49", fontsize=18, fontweight="bold", y=0.98)

    ax = axes[0]
    colors = [route_color(x) for x in rec_late["smoothed_route_call"]]
    ax.bar(rec_late["window_id"], rec_late["mean_margin"], color=colors, edgecolor="#333333", linewidth=0.5)
    for i, row in rec_late.iterrows():
        ax.text(i, max(row["mean_margin"], 0) + 0.003, route_label(row["smoothed_route_call"]), rotation=90, ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Mean margin")
    ax.set_title("Late-window route support")
    ax.set_ylim(0, rec_late["mean_margin"].max() + 0.05)
    ax.axvline(2.5, color="#999999", ls="--", lw=1)
    ax.text(2.6, max(rec_late["mean_margin"].max(), 0.14) * 0.92, "shift begins\nby W48", fontsize=10, color="#444444")
    add_panel_label(ax, "A")

    ax = axes[1]
    diag_sum = rec_diag.groupby("window_id")[["rec_matches_kg46", "rec_matches_wild", "all_three_different"]].sum().reset_index()
    width = 0.24
    x = np.arange(len(diag_sum))
    ax.bar(x - width, diag_sum["rec_matches_kg46"], width, label="REC = KG4,5 only", color="#54A24B")
    ax.bar(x, diag_sum["rec_matches_wild"], width, label="REC = wild only", color="#4C78A8")
    ax.bar(x + width, diag_sum["all_three_different"], width, label="all three different", color="#B279A2")
    ax.set_xticks(x)
    ax.set_xticklabels(diag_sum["window_id"])
    ax.set_ylabel("Diagnostic sites")
    ax.set_title("Representative W47-W49 site patterns")
    ax.legend(frameon=False, fontsize=9)
    add_panel_label(ax, "B")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "figure4_rec_late_region_submission.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "figure4_rec_late_region_submission.svg", bbox_inches="tight")
    plt.close(fig)


def make_figure5(data: dict[str, pd.DataFrame]) -> None:
    af3 = data["af3"].copy()
    pair_col = "pair_name" if "pair_name" in af3.columns else "pair"
    interp_col = (
        "interpretation"
        if "interpretation" in af3.columns
        else ("support_call" if "support_call" in af3.columns else "support_only_class")
    )
    iptm_col = "ipTM" if "ipTM" in af3.columns else "iptm"
    wanted = ["C4_KG4::BAM1", "C4_KG4::BAM2", "V2_KG1::HDA6", "V2_KG3_D35::HDA6", "REP_KG4::MET1", "Ty-1::SGS3_full_length"]
    rows = []
    for key in wanted:
        match = af3[af3[pair_col] == key]
        if not match.empty:
            rows.append(match.iloc[0])
    af3_plot = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), facecolor="white")
    fig.suptitle("AF3 support layer and locked first-pass wet-lab priorities", fontsize=18, fontweight="bold", y=0.98)

    ax = axes[0]
    af3_plot = af3_plot.sort_values(iptm_col, ascending=False).reset_index(drop=True)
    _ys = list(range(len(af3_plot)))[::-1]        # best support at the top
    _CONTACT, _NONE = "#54A24B", "#B0B0B0"
    _cls = [str(v).strip().lower() for v in af3_plot[interp_col]]
    _cols = [_CONTACT if "contact" in c else _NONE for c in _cls]
    ax.barh(_ys, af3_plot[iptm_col].astype(float), color=_cols)
    ax.set_yticks(_ys)
    ax.set_yticklabels(af3_plot[pair_col])
    ax.set_xlabel("AF3 ipTM")
    ax.set_title("Pairwise structural support")
    ax.set_xlim(0, 0.46)
    _has_pae = "min_interchain_pae" in af3_plot.columns
    _best = sorted(af3_plot["min_interchain_pae"].astype(float))[:2] if _has_pae else []
    for _y, (_, row) in zip(_ys, af3_plot.iterrows()):
        _v = float(row[iptm_col])
        ax.text(_v - 0.007, _y, "%.2f" % _v, va="center", ha="right",
                fontsize=9, color="white", fontweight="bold")
        if _has_pae:
            _pae = float(row["min_interchain_pae"])
            _s = _pae in _best
            ax.text(0.45, _y, "PAE %.2f" % _pae, va="center", ha="right",
                    fontsize=9, color="#333333" if _s else "#888888",
                    fontweight="bold" if _s else "normal")
    ax.legend(handles=[Patch(fc=_CONTACT, label="contact without confident interface"),
                       Patch(fc=_NONE, label="no stable interface support")],
              loc="lower right", fontsize=8.5, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#EEEEEE", lw=0.8)
    ax.set_axisbelow(True)
    add_panel_label(ax, "A")

    ax = axes[1]
    ax.axis("off")
    add_panel_label(ax, "B")
    items = [
        ("1", "KG3 full-IR infectious-clone swap", "direct route-transfer test for the IR/V1-centered KG3 path"),
        ("2", "KG4/REC C4 coding-sequence swap", "direct coding-side transfer test for the C4-centered branch"),
        ("3", "Support assays if already lab-ready", "C4-BAM1/BAM2 split-luc or Co-IP first; V2-HDA6 only as a comparison axis"),
    ]
    ys = [0.88, 0.60, 0.32]
    card_colors = ["#F58518", "#54A24B", "#4C78A8"]
    for (rank, title, note), y, color in zip(items, ys, card_colors):
        rect = FancyBboxPatch((0.06, y - 0.12), 0.88, 0.18, boxstyle="round,pad=0.02,rounding_size=0.03", fc=color + "20", ec=color, lw=2)
        ax.add_patch(rect)
        ax.text(0.11, y, rank, fontsize=20, fontweight="bold", color=color, va="center")
        ax.text(0.19, y + 0.03, title, fontsize=13, fontweight="bold", va="center")
        ax.text(0.19, y - 0.04, wrap(note, 44), fontsize=10.5, va="center")
    ax.text(0.06, 0.035, wrap("AF3 remains a support-only layer. It strengthens pair ordering but does not replace the transfer tests or prove stable binding by itself.", 80), fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "figure5_af3_firstpass_submission.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "figure5_af3_firstpass_submission.svg", bbox_inches="tight")
    plt.close(fig)

def write_caption_docs() -> None:
    fig_caps = """# Submission Figure Captions (2026-04-03)

## Fig. 1
Route map of the supervised Korean TYLCV panel. KG1-2 were retained as the wild-like reference arm, KG3 as a distinct KG3_like branch, and KG4,5 together with REC as the KG4,5/REC-like arm. The explicit escape_unresolved state was retained for conservative off-framework or OOD cases.

## Fig. 2
Twenty-one-model family comparison and selected-model logic. Stage 1 and stage 3 broad screens are shown together with the in-framework direct 3-class benchmark and the stage-2 xgboost native family contribution summary. These panels support retention of an interpretable hierarchical route-calling framework rather than a single flat predictor.

## Fig. 3
KG3 IR/V1 noncoding block analysis. The locked promoter-fragment comparison highlights the practical positions 28, 45, 84, and 96 across the KG1 baseline, the anchor-positive core KG3 representative (KG3_D35), the anchor-negative edge-case representative (KG3_IP22), and the KG4_D10 control-context sequence. The figure emphasizes route-level noncoding structure and KG3 internal heterogeneity rather than a universal single-marker story.

## Fig. 4
REC late-region sequence shift across W47-W49. Late-window route support and representative diagnostic-site counts show a stable shift of REC toward the KG4,5 side beginning around W48, consistent with a regional late-sequence transition rather than a formal breakpoint claim.

## Fig. 5
AlphaFold 3 support layer and locked first-pass wet-lab priorities. AF3 pairwise support favors C4-BAM1/BAM2 over the tested V2-HDA6 and large full-length pairs, but all AF3 outputs remain support-only. The same figure summarizes the locked first-pass validation order: KG3 full-IR swap first, KG4/REC C4 swap second, and interaction assays only if the laboratory setup is already ready.
"""
    (OUT / "submission_figure_captions_2026-04-03.md").write_text(fig_caps, encoding="utf-8")

    table_caps = """# Submission Table Captions (2026-04-03)

## Table 1
Composition of the 211-isolate supervised Korean TYLCV panel used for the sequence-first route-calling framework, including phenotype grouping, headline route label, and accession-backed versus local-project provenance counts.

## Table 2
Selected model metrics and retention logic across the main task layers. Metrics are shown for the stage-1 main reference model, the stage-1 non-linear support model, the stage-2 subtype model, the stage-3 KG3 route model, the direct Korean-only 3-class benchmark, and the hierarchical 3-class comparator.

## Table 3
Route-calling policy comparison. The locked_default policy was retained for headline reporting, abstain_only_margin020_escape070 was retained as the strict non-relabeling overlay, and sensitivity_margin020_escape070 was kept as a sensitivity-only policy.
"""
    (OUT / "submission_table_captions_2026-04-03.md").write_text(table_caps, encoding="utf-8")

    readme = """# Manuscript Submission Asset Pack (2026-04-03)

This asset pack closes the main submission blockers for the current manuscript branch:
- final submission figures `Fig.1-Fig.5`
- final submission tables `Table 1-Table 3`
- packaged supplementary data and code bundle for submission-time data availability
- isolate accession manifest for accession-backed and project-local Korean panel entries

Public GitHub or Zenodo URLs are not inserted here because no public records were minted locally. The current submission-ready route is to upload the bundled supplementary files together with the manuscript.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    data = load_inputs()
    make_table1(data)
    make_table2(data)
    make_table3(data)
    build_supplementary_bundle(data)
    make_figure1(data)
    make_figure2(data)
    make_figure3(data)
    make_figure4(data)
    make_figure5(data)
    write_caption_docs()
    print(f"Created submission asset pack at: {OUT}")


if __name__ == "__main__":
    main()
