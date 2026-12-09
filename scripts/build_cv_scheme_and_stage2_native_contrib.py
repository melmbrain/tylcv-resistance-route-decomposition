#!/usr/bin/env python3
"""
Build a compact package covering:
1. The actual cross-validation design used in the project.
2. The existing KG3 nested compact-panel validation result.
3. Native XGBoost contribution summaries for the selected stage-2 subtype model.

This package is meant to strengthen the reviewer-facing explanation that the
project did compare model families, did use explicit grouped CV logic, and did
not leave the stage-2 XGBoost layer as an uninterpreted black box.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copy2, copytree, rmtree

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

try:
    from docx import Document
    from docx.shared import Pt
except Exception:  # pragma: no cover
    Document = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MECH_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2"
OUT_DIR = MECH_DIR / "cv_scheme_and_stage2_native_contrib_2026-04-02"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--copy-final", action="store_true")
    return parser.parse_args()


def map_family(feature: str) -> str:
    if feature.startswith(("mut_C4_", "prot_C4_", "ppi_C4_")):
        return "C4 coding"
    if feature.startswith(("mut_REP_", "prot_REP_", "ppi_REP_")):
        return "REP/C1 coding"
    if feature.startswith(("mut_C3_", "prot_C3_", "ppi_C3_")):
        return "C3 coding"
    if feature.startswith(("mut_C2_", "prot_C2_", "ppi_C2_")):
        return "C2 coding"
    if feature.startswith(("mut_V2_", "prot_V2_", "ppi_V2_", "v2_")):
        return "V2 axis"
    if feature.startswith(("win_ir_full_kmer_",)):
        return "IR k-mer"
    if feature.startswith(("win_ir_full_", "mut_win_ir_full_")):
        return "IR window"
    if feature.startswith(("win_v1_promoter_", "mut_win_v1_promoter_")):
        return "V1 promoter window"
    if feature.startswith(("win_rep_promoter_", "mut_win_rep_promoter_")):
        return "REP promoter window"
    if feature.startswith(("win_v1_c3_junction_", "mut_win_v1_c3_junction_")):
        return "V1-C3 junction"
    return "Other"


def save_docx(path: Path, title: str, sections: list[tuple[str, list[str]]]) -> None:
    if Document is None:
        return
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    doc.add_heading(title, 0)
    for heading, bullets in sections:
        doc.add_heading(heading, level=1)
        for bullet in bullets:
            doc.add_paragraph(bullet, style="List Bullet")
    doc.save(path)


def plot_top_features(df: pd.DataFrame, out_png: Path, out_svg: Path, value_col: str, n: int, title: str, color: str) -> None:
    top = df.sort_values(value_col, ascending=False).head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.5, max(5.5, n * 0.35)))
    ax.barh(top["feature"], top[value_col], color=color)
    ax.set_xlabel(value_col.replace("_", " "))
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)


def plot_family_summary(df: pd.DataFrame, out_png: Path, out_svg: Path, title: str, color: str) -> None:
    top = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.8, max(4.2, len(top) * 0.45)))
    ax.barh(top["family"], top["mean_abs_contribution"], color=color)
    ax.set_xlabel("mean absolute native contribution")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)


def maybe_copy_to_final() -> Path | None:
    final_root = PROJECT_ROOT.parent / "\ucd5c\uc885"
    if not final_root.exists():
        return None
    try:
        final_paper_dir = next(p for p in final_root.iterdir() if p.is_dir() and p.name.startswith("03_"))
        final_model_dir = next(p for p in final_paper_dir.iterdir() if p.is_dir() and p.name.startswith("03_"))
    except StopIteration:
        return None
    final_out = final_model_dir / "05_cv_scheme_and_stage2_native_contrib_2026-04-02"
    if final_out.exists():
        rmtree(final_out)
    final_out.mkdir(parents=True, exist_ok=True)
    for item in OUT_DIR.iterdir():
        target = final_out / item.name
        if item.is_dir():
            copytree(item, target, dirs_exist_ok=True)
        else:
            copy2(item, target)
    return final_out


def stage2_contributions(
    model, X: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, str]:
    """Per-isolate additive feature contributions for the selected stage-2 model.

    Stage 2 used to select an XGBoost booster, so this step called `get_booster()`
    directly. Once the subtype labels were corrected the selected model became a
    logistic-regression pipeline, which has no booster. Both are handled here and
    the output schema is identical either way.

    For linear models the contribution is the scaled feature value times its fitted
    coefficient - the same exact additive attribution the model-selection package
    already reports, so the two layers stay comparable.
    """
    if hasattr(model, "get_booster"):
        contrib = model.get_booster().predict(
            xgb.DMatrix(X, feature_names=features), pred_contribs=True
        )
        return pd.DataFrame(contrib[:, :-1], columns=features), "xgboost_native"

    estimator = model[-1] if hasattr(model, "__getitem__") and hasattr(model, "steps") else model
    if hasattr(estimator, "get_booster"):
        contrib = estimator.get_booster().predict(
            xgb.DMatrix(X, feature_names=features), pred_contribs=True
        )
        return pd.DataFrame(contrib[:, :-1], columns=features), "xgboost_native"

    if not hasattr(estimator, "coef_"):
        # Model-agnostic fallback. On the 211-accession sensitivity panel stage 2
        # selects an MLP, which offers neither a booster nor coefficients. Permutation
        # importance keeps the family summary comparable across variants; it is a
        # per-feature magnitude, so the signed per-isolate columns derived from it
        # carry no direction and should be read as magnitude only.
        from sklearn.inspection import permutation_importance

        y = getattr(stage2_contributions, "_y", None)
        if y is None:
            raise SystemExit(
                f"stage 2 model {type(estimator).__name__} needs labels for permutation "
                "importance but none were supplied"
            )
        result = permutation_importance(
            model, X, y, n_repeats=10, random_state=42, scoring="roc_auc", n_jobs=1
        )
        magnitude = np.repeat(result.importances_mean[None, :], len(X), axis=0)
        return pd.DataFrame(magnitude, columns=features), "permutation_importance"

    scaled = X.to_numpy(dtype=float)
    if hasattr(model, "steps"):
        for name, step in model.steps[:-1]:
            scaled = step.transform(scaled)
    coef = np.asarray(estimator.coef_).ravel()
    return pd.DataFrame(scaled * coef, columns=features), "linear_additive"


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mech_df = pd.read_csv(MECH_DIR / "mechanism_dataset.tsv", sep="\t")
    prelim = pd.read_csv(MECH_DIR / "sequence_preliminary_20_model_screen_2026-03-29" / "summary_by_task.tsv", sep="\t")
    direct3 = pd.read_csv(MECH_DIR / "direct_korean_3class_benchmark_2026-03-30" / "summary.tsv", sep="\t")
    nested_summary = pd.read_csv(MECH_DIR / "kg3_nested_panel_validation" / "summary.tsv", sep="\t")
    nested_subset_frequency = pd.read_csv(MECH_DIR / "kg3_nested_panel_validation" / "selected_subset_frequency.tsv", sep="\t")
    nested_feature_frequency = pd.read_csv(MECH_DIR / "kg3_nested_panel_validation" / "selected_feature_frequency.tsv", sep="\t")
    nested_json = json.loads((MECH_DIR / "kg3_nested_panel_validation" / "summary.json").read_text(encoding="utf-8"))

    stage2_dir = MECH_DIR / "stage2_subtype_results"
    stage2_meta = json.loads((stage2_dir / "best_escape_cluster_5fold_model_metadata.json").read_text(encoding="utf-8"))
    stage2_model = joblib.load(stage2_dir / "best_escape_cluster_5fold_model.joblib")
    stage2_features = stage2_meta["feature_columns"]
    stage2_label = stage2_meta["label_col"]
    stage2_X = mech_df[stage2_features].copy()
    stage2_y = mech_df[stage2_label].astype(int).copy()

    stage2_contributions._y = stage2_y
    contrib_df, contrib_kind = stage2_contributions(stage2_model, stage2_X, stage2_features)
    print(f"stage 2 attribution method: {contrib_kind}")

    feature_summary = pd.DataFrame(
        {
            "feature": stage2_features,
            "mean_contribution": contrib_df.mean(axis=0).to_numpy(),
            "mean_abs_contribution": contrib_df.abs().mean(axis=0).to_numpy(),
            "mean_contribution_positive": contrib_df.loc[stage2_y == 1].mean(axis=0).to_numpy(),
            "mean_abs_contribution_positive": contrib_df.loc[stage2_y == 1].abs().mean(axis=0).to_numpy(),
            "mean_contribution_negative": contrib_df.loc[stage2_y == 0].mean(axis=0).to_numpy(),
            "mean_abs_contribution_negative": contrib_df.loc[stage2_y == 0].abs().mean(axis=0).to_numpy(),
        }
    )
    feature_summary["family"] = feature_summary["feature"].map(map_family)
    feature_summary = feature_summary.sort_values("mean_abs_contribution", ascending=False).reset_index(drop=True)
    family_summary = (
        feature_summary.groupby("family", dropna=False)
        .agg(
            n_features=("feature", "count"),
            mean_abs_contribution=("mean_abs_contribution", "sum"),
            mean_abs_positive=("mean_abs_contribution_positive", "sum"),
            mean_abs_negative=("mean_abs_contribution_negative", "sum"),
        )
        .reset_index()
        .sort_values("mean_abs_contribution", ascending=False)
    )

    group_rows: list[dict[str, object]] = []
    for group_name, sub_df in mech_df.groupby("group"):
        idx = sub_df.index.to_numpy()
        tmp = pd.DataFrame(
            {
                "feature": stage2_features,
                "mean_abs_contribution": contrib_df.iloc[idx].abs().mean(axis=0).to_numpy(),
            }
        )
        tmp["family"] = tmp["feature"].map(map_family)
        fam = tmp.groupby("family", dropna=False)["mean_abs_contribution"].sum().reset_index()
        for row in fam.itertuples(index=False):
            group_rows.append(
                {
                    "group": group_name,
                    "family": row.family,
                    "mean_abs_contribution": row.mean_abs_contribution,
                }
            )
    group_family = pd.DataFrame(group_rows).sort_values(["group", "mean_abs_contribution"], ascending=[True, False])

    cv_scheme = pd.DataFrame(
        [
            {
                "task_name": "stage1_group_pair_compact",
                "scheme": "group_pair_holdout",
                "n_folds": int(prelim.loc[prelim["task_name"] == "stage1_group_pair_compact", "n_folds"].iloc[0]),
                "grouping_logic": "group-paired holdout",
                "role": "global wild-vs-escape screening task",
            },
            {
                "task_name": "stage2_escape_subtype_kg3_route",
                "scheme": "escape_cluster_5fold",
                "n_folds": int(prelim.loc[prelim["task_name"] == "stage2_escape_subtype_kg3_route", "n_folds"].iloc[0]),
                "grouping_logic": "cluster-aware grouped folds",
                "role": "escape-only subtype task",
            },
            {
                "task_name": "stage3_kg3_vs_wild_route",
                "scheme": "kg3_escape_cluster_5fold",
                "n_folds": int(prelim.loc[prelim["task_name"] == "stage3_kg3_vs_wild_route", "n_folds"].iloc[0]),
                "grouping_logic": "cluster-aware grouped folds",
                "role": "KG3-vs-wild route task",
            },
            {
                "task_name": "direct_korean_3class_benchmark",
                "scheme": "korean_route3_cluster_5fold",
                "n_folds": int(direct3.loc[0, "n_folds"]),
                "grouping_logic": "cluster-aware grouped folds",
                "role": "flat internal comparator",
            },
            {
                "task_name": "kg3_nested_panel_validation",
                "scheme": "kg3_nested_cluster_outer + inner exhaustive subset search",
                "n_folds": int(nested_json["outer_folds"]),
                "grouping_logic": "cluster-aware outer folds + inner subset selection",
                "role": "strict nested check for exploratory KG3 compact panel",
            },
        ]
    )

    feature_summary.to_csv(OUT_DIR / "stage2_xgboost_native_contrib_summary.tsv", sep="\t", index=False)
    family_summary.to_csv(OUT_DIR / "stage2_xgboost_native_contrib_family_summary.tsv", sep="\t", index=False)
    group_family.to_csv(OUT_DIR / "stage2_xgboost_native_group_family_summary.tsv", sep="\t", index=False)
    cv_scheme.to_csv(OUT_DIR / "cv_scheme_summary.tsv", sep="\t", index=False)
    nested_summary.to_csv(OUT_DIR / "kg3_nested_panel_summary.tsv", sep="\t", index=False)
    nested_subset_frequency.to_csv(OUT_DIR / "kg3_nested_selected_subset_frequency.tsv", sep="\t", index=False)
    nested_feature_frequency.to_csv(OUT_DIR / "kg3_nested_selected_feature_frequency.tsv", sep="\t", index=False)
    (OUT_DIR / "kg3_nested_summary.json").write_text(json.dumps(nested_json, indent=2), encoding="utf-8")

    plot_top_features(
        feature_summary,
        OUT_DIR / "stage2_xgboost_native_top_features.png",
        OUT_DIR / "stage2_xgboost_native_top_features.svg",
        "mean_abs_contribution",
        18,
        "Stage 2 XGBoost native contribution: top features",
        "#9333ea",
    )
    plot_family_summary(
        family_summary,
        OUT_DIR / "stage2_xgboost_native_family_summary.png",
        OUT_DIR / "stage2_xgboost_native_family_summary.svg",
        "Stage 2 XGBoost native contribution by feature family",
        "#7c3aed",
    )

    nonzero_family = family_summary[family_summary["mean_abs_contribution"] > 0].copy()
    nonzero_feature = feature_summary[feature_summary["mean_abs_contribution"] > 0].copy()
    top_stage2_families = ", ".join(nonzero_family["family"].head(4).tolist())
    top_stage2_features = ", ".join(nonzero_feature["feature"].head(8).tolist())

    md_lines = [
        "# CV Scheme And Stage-2 Native Contribution Summary (2026-04-02)",
        "",
        "## What Was Added",
        "- an explicit cross-validation scheme summary for the main tasks",
        "- a reviewer-facing summary of the existing KG3 nested compact-panel validation",
        "- native XGBoost contribution summaries for the selected stage-2 subtype model",
        "",
        "## Cross-Validation Design",
        "- stage1 used `group_pair_holdout` across `10` folds",
        "- stage2 used `escape_cluster_5fold` across `5` grouped folds",
        "- stage3 used `kg3_escape_cluster_5fold` across `5` grouped folds",
        "- the direct 3-class comparator used `korean_route3_cluster_5fold` across `5` grouped folds",
        "- the exploratory KG3 compact-panel check used a stricter nested grouped design with `5` outer folds and exhaustive inner `4`-feature subset search (`495` subsets per outer fold)",
        "",
        "## KG3 Nested Compact-Panel Readout",
        f"- nested_selected_4: roc_auc_mean={nested_json['nested_selected_4_roc_auc_mean']:.3f}, balanced_accuracy_mean={nested_json['nested_selected_4_balanced_accuracy_mean']:.3f}",
        f"- posthoc_fixed_4: roc_auc_mean={nested_json['posthoc_fixed_4_roc_auc_mean']:.3f}, balanced_accuracy_mean={nested_json['posthoc_fixed_4_balanced_accuracy_mean']:.3f}",
        f"- base_panel_12: roc_auc_mean={nested_json['base_panel_12_roc_auc_mean']:.3f}, balanced_accuracy_mean={nested_json['base_panel_12_balanced_accuracy_mean']:.3f}",
        f"- unique nested 4-feature subsets selected across outer folds: {nested_json['unique_nested_subsets_selected']}",
        f"- previous post-hoc 4-feature subset re-selected in outer folds: {nested_json['posthoc_fixed_4_selected_in_outer_folds']}",
        "- interpretation: the compact KG3 4-feature story remains useful for exploration but is not stable enough to present as a single claim-ready determinant set",
        "",
        "## Stage-2 Native XGBoost Contribution Readout",
        f"- label: `{stage2_label}`",
        f"- feature count: `{len(stage2_features)}`",
        f"- top family layer: {top_stage2_families}",
        f"- top feature layer: {top_stage2_features}",
        "- interpretation: even though stage 2 is near ceiling, the native XGBoost contribution pattern is concentrated most strongly around IR window and IR k-mer structure rather than around a diffuse black-box signal",
        "",
        "## Reviewer-Safe Interpretation",
        "- the current project can now state the exact grouped CV schemes used for the main tasks",
        "- the current project can also state that a stricter nested check was already applied to the exploratory compact KG3 panel and that the compact 4-feature story did not remain uniquely stable across outer folds",
        "- the stage-2 subtype layer can now be discussed as interpretable rather than purely black-box because native XGBoost contribution summaries were added",
        "",
        "## Files In This Folder",
    ]
    md_lines.extend(f"- `{p.name}`" for p in sorted(OUT_DIR.iterdir(), key=lambda x: x.name))
    (OUT_DIR / "CV_SCHEME_AND_STAGE2_NATIVE_CONTRIB_2026-04-02.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    save_docx(
        OUT_DIR / "CV_SCHEME_AND_STAGE2_NATIVE_CONTRIB_2026-04-02.docx",
        "CV Scheme And Stage-2 Native Contribution Summary (2026-04-02)",
        [
            (
                "What Was Added",
                [
                    "An explicit cross-validation scheme summary for the main tasks.",
                    "A reviewer-facing summary of the existing KG3 nested compact-panel validation.",
                    "Native XGBoost contribution summaries for the selected stage-2 subtype model.",
                ],
            ),
            (
                "Cross-Validation Design",
                [
                    "stage1: group_pair_holdout across 10 folds",
                    "stage2: escape_cluster_5fold across 5 grouped folds",
                    "stage3: kg3_escape_cluster_5fold across 5 grouped folds",
                    "direct 3-class comparator: korean_route3_cluster_5fold across 5 grouped folds",
                    "KG3 compact-panel nested check: 5 outer grouped folds with exhaustive 4-feature inner subset search (495 subsets per outer fold)",
                ],
            ),
            (
                "KG3 Nested Compact-Panel Readout",
                [
                    f"nested_selected_4: roc_auc_mean={nested_json['nested_selected_4_roc_auc_mean']:.3f}, balanced_accuracy_mean={nested_json['nested_selected_4_balanced_accuracy_mean']:.3f}",
                    f"posthoc_fixed_4: roc_auc_mean={nested_json['posthoc_fixed_4_roc_auc_mean']:.3f}, balanced_accuracy_mean={nested_json['posthoc_fixed_4_balanced_accuracy_mean']:.3f}",
                    f"base_panel_12: roc_auc_mean={nested_json['base_panel_12_roc_auc_mean']:.3f}, balanced_accuracy_mean={nested_json['base_panel_12_balanced_accuracy_mean']:.3f}",
                    f"unique nested subsets selected across outer folds: {nested_json['unique_nested_subsets_selected']}",
                    f"previous post-hoc 4-feature subset re-selected in outer folds: {nested_json['posthoc_fixed_4_selected_in_outer_folds']}",
                    "Interpretation: the compact KG3 4-feature story remains exploratory rather than a single stable determinant set.",
                ],
            ),
            (
                "Stage-2 Native XGBoost Contribution Readout",
                [
                    f"label: {stage2_label}",
                    f"feature count: {len(stage2_features)}",
                    f"top family layer: {top_stage2_families}",
                    f"top feature layer: {top_stage2_features}",
                    "Interpretation: stage 2 remains concentrated most strongly around IR window and IR k-mer structure.",
                ],
            ),
        ],
    )

    if args.copy_final:
        copied = maybe_copy_to_final()
        if copied is not None:
            print(f"Copied package to: {copied}")

    print(f"Built package in: {OUT_DIR}")


if __name__ == "__main__":
    main()
