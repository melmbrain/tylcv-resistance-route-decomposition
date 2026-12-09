#!/usr/bin/env python3
"""
Build a compact model-selection and linear-attribution package.

This script adds two pieces that were previously missing from the project handoff:
1. A direct comparison summary showing which model families were screened and why
   the final classical-ML hierarchical framework was retained.
2. Panel-level linear contribution summaries for the selected interpretable
   logistic models in stage 1 and stage 3.

The contribution values are computed exactly on the model logit scale as
scaled-feature times coefficient for the standardized logistic pipelines.
That yields the same practical panel-level attribution view that a SHAP summary
plot would provide for these linear models, without adding a separate runtime
dependency.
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

try:
    from docx import Document
    from docx.shared import Pt
except Exception:  # pragma: no cover - optional export helper
    Document = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MECH_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2"
OUT_DIR = MECH_DIR / "model_selection_and_linear_attribution_2026-04-02"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--copy-final",
        action="store_true",
        help="Copy the generated package into the desktop 최종 folder if present.",
    )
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


def build_task_df(dataset: pd.DataFrame, task: str) -> pd.DataFrame:
    if task == "stage1_group_pair_compact":
        return dataset.copy().reset_index(drop=True)
    if task == "stage3_kg3_vs_wild_route":
        task_df = dataset[dataset["group"].isin(["KG1", "KG2", "KG3"])].copy().reset_index(drop=True)
        task_df["label_kg3_escape"] = (task_df["group"] == "KG3").astype(int)
        return task_df
    raise ValueError(task)


def linear_contrib_matrix(model, X: np.ndarray) -> np.ndarray:
    scaler = model.named_steps["scale"]
    clf = model.named_steps["clf"]
    x_scaled = scaler.transform(X)
    coef = clf.coef_.ravel()
    return x_scaled * coef


def summarize_linear_attribution(
    task_name: str,
    dataset: pd.DataFrame,
    model_path: Path,
    meta_path: Path,
    label_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols = meta["feature_columns"]
    model = joblib.load(model_path)
    task_df = build_task_df(dataset, task_name)
    X = task_df[feature_cols].to_numpy(dtype=float)
    contrib = linear_contrib_matrix(model, X)

    summary = pd.DataFrame(
        {
            "feature": feature_cols,
            "mean_contribution": contrib.mean(axis=0),
            "mean_abs_contribution": np.abs(contrib).mean(axis=0),
            "std_contribution": contrib.std(axis=0),
        }
    ).sort_values("mean_abs_contribution", ascending=False).reset_index(drop=True)
    summary["family"] = summary["feature"].map(map_family)

    label_vals = task_df[label_col].to_numpy(dtype=int)
    pos = contrib[label_vals == 1]
    neg = contrib[label_vals == 0]

    summary["mean_contribution_positive"] = pos.mean(axis=0) if len(pos) else np.nan
    summary["mean_abs_contribution_positive"] = np.abs(pos).mean(axis=0) if len(pos) else np.nan
    summary["mean_contribution_negative"] = neg.mean(axis=0) if len(neg) else np.nan
    summary["mean_abs_contribution_negative"] = np.abs(neg).mean(axis=0) if len(neg) else np.nan

    family = (
        summary.groupby("family", dropna=False)
        .agg(
            n_features=("feature", "count"),
            mean_abs_contribution=("mean_abs_contribution", "sum"),
            mean_abs_positive=("mean_abs_contribution_positive", "sum"),
            mean_abs_negative=("mean_abs_contribution_negative", "sum"),
        )
        .reset_index()
        .sort_values("mean_abs_contribution", ascending=False)
    )

    per_group_rows: list[dict[str, object]] = []
    for group_name, sub_df in task_df.groupby("group"):
        idx = sub_df.index.to_numpy()
        group_contrib = contrib[idx]
        tmp = pd.DataFrame(
            {
                "feature": feature_cols,
                "mean_abs_contribution": np.abs(group_contrib).mean(axis=0),
            }
        )
        tmp["family"] = tmp["feature"].map(map_family)
        fam = tmp.groupby("family", dropna=False)["mean_abs_contribution"].sum().reset_index()
        for row in fam.itertuples(index=False):
            per_group_rows.append(
                {
                    "group": group_name,
                    "family": row.family,
                    "mean_abs_contribution": row.mean_abs_contribution,
                }
            )
    per_group = pd.DataFrame(per_group_rows).sort_values(
        ["group", "mean_abs_contribution"], ascending=[True, False]
    )
    return task_df, summary, family, per_group


def plot_top_features(summary: pd.DataFrame, title: str, out_png: Path, out_svg: Path, n: int) -> None:
    top = summary.head(n).iloc[::-1].copy()
    colors = ["#d97706" if x > 0 else "#2563eb" for x in top["mean_contribution"]]
    fig, ax = plt.subplots(figsize=(10.5, max(5.5, n * 0.35)))
    ax.barh(top["feature"], top["mean_abs_contribution"], color=colors)
    ax.set_xlabel("Mean absolute linear contribution (logit scale)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)


def plot_family_summary(family: pd.DataFrame, title: str, out_png: Path, out_svg: Path) -> None:
    top = family.copy().iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.8, max(4.2, len(top) * 0.45)))
    ax.barh(top["family"], top["mean_abs_contribution"], color="#0f766e")
    ax.set_xlabel("Summed mean absolute linear contribution")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)


def plot_model_screen(stage1_df: pd.DataFrame, stage3_df: pd.DataFrame, out_png: Path, out_svg: Path) -> None:
    s1 = stage1_df.head(10).iloc[::-1].copy()
    s3 = stage3_df.head(10).iloc[::-1].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, df, title in [
        (axes[0], s1, "Stage 1 broad screen (top 10 by mean rank)"),
        (axes[1], s3, "Stage 3 broad screen (top 10 by mean rank)"),
    ]:
        labels = df["model"].tolist()
        vals = df["mean_rank"].tolist()
        colors = []
        for model in labels:
            if model == "logreg_l2_c1":
                colors.append("#1d4ed8")
            elif model == "extra_trees_shallow":
                colors.append("#0f766e")
            elif model == "mlp_small":
                colors.append("#d97706")
            else:
                colors.append("#94a3b8")
        ax.barh(labels, vals, color=colors)
        ax.set_title(title)
        ax.set_xlabel("Mean rank (lower is better)")
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)


def plot_stage2_exported_importance(stage2_imp: pd.DataFrame, out_png: Path, out_svg: Path, n: int = 18) -> None:
    value_col = "abs_coefficient" if "abs_coefficient" in stage2_imp.columns else stage2_imp.columns[-1]
    top = stage2_imp.sort_values(value_col, ascending=False).head(n).iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(10.5, max(5.5, n * 0.35)))
    ax.barh(top["feature"], top[value_col], color="#7c3aed")
    ax.set_xlabel("Stored stage-2 feature-importance magnitude")
    ax.set_title("Stage 2 stored feature-importance export")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)


def summarize_stage2_exported_importance(stage2_imp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    value_col = "abs_coefficient" if "abs_coefficient" in stage2_imp.columns else stage2_imp.columns[-1]
    tmp = stage2_imp.copy()
    tmp["family"] = tmp["feature"].map(map_family)
    feature_summary = tmp.sort_values(value_col, ascending=False).reset_index(drop=True)
    family_summary = (
        tmp.groupby("family", dropna=False)
        .agg(
            n_features=("feature", "count"),
            summed_importance=(value_col, "sum"),
            mean_importance=(value_col, "mean"),
        )
        .reset_index()
        .sort_values("summed_importance", ascending=False)
    )
    return feature_summary, family_summary


def plot_stage2_family_summary(stage2_family: pd.DataFrame, out_png: Path, out_svg: Path) -> None:
    top = stage2_family.copy().iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.8, max(4.2, len(top) * 0.45)))
    ax.barh(top["family"], top["summed_importance"], color="#7c3aed")
    ax.set_xlabel("Summed stored feature-importance magnitude")
    ax.set_title("Stage 2 stored feature importance by feature family")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)


def save_docx(out_path: Path, stage1_prelim: pd.DataFrame, stage3_prelim: pd.DataFrame, seed: pd.DataFrame, stage1_summary: pd.DataFrame, stage3_summary: pd.DataFrame, stage3_task_df: pd.DataFrame) -> None:
    if Document is None:
        return
    internal_unresolved = 4 / 194
    external_unresolved = 8 / 24
    seed_mlp = seed[seed["model"] == "mlp_small"].iloc[0]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    doc.add_heading("Model Selection And Linear Attribution Summary (2026-04-02)", 0)

    sections = [
        (
            "What Was Added",
            [
                "Broad-screen comparison tables were consolidated for stage 1, stage 2, and stage 3.",
                "Exact linear contribution summaries were computed for the selected logistic models in stage 1 and stage 3.",
                "Feature-family aggregation plots were added to make the selected route logic easier to read.",
            ],
        ),
        (
            "Model Comparison",
            [
                f"Stage 1 broad screen compared {stage1_prelim['model'].nunique()} model variants on the same compact reference feature set.",
                f"Stage 1 broad-screen top model by mean rank was {stage1_prelim.iloc[0]['model']} (mean rank {stage1_prelim.iloc[0]['mean_rank']:.2f}).",
                "Stage 1 final choice kept logreg_l2_c1 as the main interpretable claim model and extra_trees_shallow as the main non-linear support model.",
                f"mlp_small was not adopted because seed stability was poor (roc_auc_mean={seed_mlp['roc_auc_mean']:.3f}, roc_auc_std={seed_mlp['roc_auc_std']:.3f}).",
                "Stage 2 was near-ceiling across many model families and therefore did not discriminate the final framework strongly.",
                "A stored stage-2 feature-importance export was also added so that the escape-only subtype task is not left as a black box.",
                "Stage 3 had an effectively tied top tier, so logreg_l2_c1 was retained for interpretability and extra_trees_shallow was kept as support.",
            ],
        ),
        (
            "Linear SHAP-Style Attribution",
            [
                "For the selected standardized logistic-regression pipelines, per-isolate additive logit contributions were computed exactly from scaled features and coefficients.",
                f"Stage 1 attribution used {stage1_summary.shape[0]} features across the full 194-isolate panel.",
                f"Stage 3 attribution used {stage3_summary.shape[0]} features across the KG1/KG2/KG3 subset (n={len(stage3_task_df)}).",
                "Stage 1 attribution is coding-side heavy, especially around C4, REP/C1, and V2-linked features.",
                "Stage 3 attribution is IR/V1 heavy, with noncoding windows, IR k-mers, and companion C3/C2 features concentrated near the top.",
            ],
        ),
        (
            "Conservative Claim Layer",
            [
                f"Internal unresolved rate stays low at 4/194 ({internal_unresolved:.4f}).",
                f"External clean-core unresolved rate remains 8/24 ({external_unresolved:.4f}), which is consistent with the support-only framing for external genomes.",
            ],
        ),
    ]

    for heading, bullets in sections:
        doc.add_heading(heading, level=1)
        for bullet in bullets:
            doc.add_paragraph(bullet, style="List Bullet")
    doc.save(out_path)


def write_stage2_note(out_md: Path, out_docx: Path | None, stage2_feature_summary: pd.DataFrame, stage2_family_summary: pd.DataFrame) -> None:
    top_features = stage2_feature_summary.head(12)
    top_families = stage2_family_summary.head(6)
    lines = [
        "# Stage 2 Subtype Feature Interpretation (2026-04-02)",
        "",
        "## Why This Was Added",
        "- stage 2 reached near-ceiling performance across many model families, which made it easy to leave the escape-only subtype task as a black box",
        "- this note records the stored feature-importance pattern so that the subtype layer remains interpretable even though it did not drive framework selection",
        "",
        "## Main Readout",
        "- the stored feature-importance export is dominated by IR k-mer, REP promoter window, and IR window families",
        "- the top-ranked individual features repeatedly map to promoter-bearing noncoding windows rather than to a diffuse model-specific artifact",
        "- this supports the interpretation that the escape-only subtype task is still reading recurrent IR/promoter-side sequence structure",
        "",
        "## Top Feature Families",
    ]
    lines.extend(
        f"- {row.family}: summed_importance={row.summed_importance:.3f} across {int(row.n_features)} features"
        for row in top_families.itertuples(index=False)
    )
    lines.extend(
        [
            "",
            "## Top Stored Features",
        ]
    )
    lines.extend(
        f"- {row.feature}: importance={row.abs_coefficient:.3f}"
        for row in top_features.itertuples(index=False)
    )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if out_docx is not None and Document is not None:
        doc = Document()
        style = doc.styles["Normal"]
        style.font.name = "Calibri"
        style.font.size = Pt(10.5)
        doc.add_heading("Stage 2 Subtype Feature Interpretation (2026-04-02)", 0)
        for heading, bullets in [
            (
                "Why This Was Added",
                [
                    "Stage 2 reached near-ceiling performance across many model families, which made it easy to leave the escape-only subtype task as a black box.",
                    "This note records the stored feature-importance pattern so that the subtype layer remains interpretable even though it did not drive framework selection.",
                ],
            ),
            (
                "Main Readout",
                [
                    "The stored feature-importance export is dominated by IR k-mer, REP promoter window, and IR window families.",
                    "The top-ranked individual features repeatedly map to promoter-bearing noncoding windows rather than to a diffuse model-specific artifact.",
                    "This supports the interpretation that the escape-only subtype task is still reading recurrent IR/promoter-side sequence structure.",
                ],
            ),
            (
                "Top Feature Families",
                [
                    f"{row.family}: summed_importance={row.summed_importance:.3f} across {int(row.n_features)} features"
                    for row in top_families.itertuples(index=False)
                ],
            ),
            (
                "Top Stored Features",
                [f"{row.feature}: importance={row.abs_coefficient:.3f}" for row in top_features.itertuples(index=False)],
            ),
        ]:
            doc.add_heading(heading, level=1)
            for bullet in bullets:
                doc.add_paragraph(bullet, style="List Bullet")
        doc.save(out_docx)


def maybe_copy_to_final() -> Path | None:
    final_root = PROJECT_ROOT.parent / "\ucd5c\uc885"
    if not final_root.exists():
        return None
    try:
        final_paper_dir = next(p for p in final_root.iterdir() if p.is_dir() and p.name.startswith("03_"))
        final_model_dir = next(p for p in final_paper_dir.iterdir() if p.is_dir() and p.name.startswith("03_"))
    except StopIteration:
        return None
    final_out = final_model_dir / "04_model_selection_and_linear_attribution_2026-04-02"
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


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mech_dataset = pd.read_csv(MECH_DIR / "mechanism_dataset.tsv", sep="\t")
    prelim = pd.read_csv(MECH_DIR / "sequence_preliminary_20_model_screen_2026-03-29" / "summary_by_task.tsv", sep="\t")
    deep = pd.read_csv(MECH_DIR / "sequence_shortlist_deep_checks_2026-03-29" / "summary_by_task.tsv", sep="\t")
    seed = pd.read_csv(MECH_DIR / "stage1_shortlist_seed_stability_2026-03-29" / "summary.tsv", sep="\t")
    stage2_exported_imp = pd.read_csv(
        MECH_DIR / "stage2_subtype_results" / "best_escape_cluster_5fold_model_feature_importance.tsv",
        sep="\t",
    )
    stage2_feature_summary, stage2_family_summary = summarize_stage2_exported_importance(stage2_exported_imp)

    stage1_task_df, stage1_summary, stage1_family, stage1_group = summarize_linear_attribution(
        "stage1_group_pair_compact",
        mech_dataset,
        MECH_DIR / "stage1_escape_results" / "best_group_pair_holdout_model.joblib",
        MECH_DIR / "stage1_escape_results" / "best_group_pair_holdout_model_metadata.json",
        "label_escape",
    )
    stage3_task_df, stage3_summary, stage3_family, stage3_group = summarize_linear_attribution(
        "stage3_kg3_vs_wild_route",
        mech_dataset,
        MECH_DIR / "stage3_kg3_vs_wild_results" / "best_kg3_escape_cluster_5fold_model.joblib",
        MECH_DIR / "stage3_kg3_vs_wild_results" / "best_kg3_escape_cluster_5fold_model_metadata.json",
        "label_kg3_escape",
    )

    stage1_summary.to_csv(OUT_DIR / "stage1_linear_shap_style_summary.tsv", sep="\t", index=False)
    stage3_summary.to_csv(OUT_DIR / "stage3_linear_shap_style_summary.tsv", sep="\t", index=False)
    stage1_family.to_csv(OUT_DIR / "stage1_linear_shap_style_family_summary.tsv", sep="\t", index=False)
    stage3_family.to_csv(OUT_DIR / "stage3_linear_shap_style_family_summary.tsv", sep="\t", index=False)
    stage1_group.to_csv(OUT_DIR / "stage1_linear_shap_style_group_family_summary.tsv", sep="\t", index=False)
    stage3_group.to_csv(OUT_DIR / "stage3_linear_shap_style_group_family_summary.tsv", sep="\t", index=False)
    stage2_feature_summary.to_csv(OUT_DIR / "stage2_exported_feature_importance_summary.tsv", sep="\t", index=False)
    stage2_family_summary.to_csv(OUT_DIR / "stage2_exported_feature_importance_family_summary.tsv", sep="\t", index=False)

    stage1_prelim = prelim[prelim["task_name"] == "stage1_group_pair_compact"].copy().sort_values("mean_rank")
    stage2_prelim = prelim[prelim["task_name"] == "stage2_escape_subtype_kg3_route"].copy().sort_values("mean_rank")
    stage3_prelim = prelim[prelim["task_name"] == "stage3_kg3_vs_wild_route"].copy().sort_values("mean_rank")
    stage1_deep = deep[deep["task_name"] == "stage1_group_pair_compact"].copy().sort_values("roc_auc_mean", ascending=False)
    stage2_deep = deep[deep["task_name"] == "stage2_escape_subtype_kg3_route"].copy().sort_values("roc_auc_mean", ascending=False)
    stage3_deep = deep[deep["task_name"] == "stage3_kg3_vs_wild_route"].copy().sort_values("roc_auc_mean", ascending=False)

    selection_df = pd.DataFrame(
        [
            {
                "task_name": "stage1_group_pair_compact",
                "task_description": "global wild-vs-escape screening task",
                "screened_models": int(stage1_prelim["model"].nunique()),
                "broad_screen_top_model": stage1_prelim.iloc[0]["model"],
                "broad_screen_top_mean_rank": stage1_prelim.iloc[0]["mean_rank"],
                "selected_main_model": "logreg_l2_c1",
                "selected_support_model": "extra_trees_shallow",
                "why_selected": "extra_trees_shallow ranked best in the broad screen, but logreg_l2_c1 stayed the main interpretable claim model and mlp_small was rejected because seed stability was poor despite some thresholded gains",
            },
            {
                "task_name": "stage2_escape_subtype_kg3_route",
                "task_description": "escape-only KG3 subtype task",
                "screened_models": int(stage2_prelim["model"].nunique()),
                "broad_screen_top_model": stage2_prelim.iloc[0]["model"],
                "broad_screen_top_mean_rank": stage2_prelim.iloc[0]["mean_rank"],
                "selected_main_model": "xgboost",
                "selected_support_model": "not needed for family discrimination",
                "why_selected": "many model families reached ceiling-level performance, so this task did not separate model families strongly",
            },
            {
                "task_name": "stage3_kg3_vs_wild_route",
                "task_description": "dedicated KG3-vs-wild route task",
                "screened_models": int(stage3_prelim["model"].nunique()),
                "broad_screen_top_model": "top tier tie",
                "broad_screen_top_mean_rank": float(stage3_prelim["mean_rank"].min()),
                "selected_main_model": "logreg_l2_c1",
                "selected_support_model": "extra_trees_shallow",
                "why_selected": "the top tier was effectively tied, so the simpler and more interpretable logistic model was retained as the main route model",
            },
        ]
    )
    selection_df.to_csv(OUT_DIR / "model_selection_decision_table.tsv", sep="\t", index=False)

    for df, name in [
        (stage1_prelim, "stage1_preliminary_model_screen.tsv"),
        (stage2_prelim, "stage2_preliminary_model_screen.tsv"),
        (stage3_prelim, "stage3_preliminary_model_screen.tsv"),
        (stage1_deep, "stage1_shortlist_deep_summary.tsv"),
        (stage2_deep, "stage2_shortlist_deep_summary.tsv"),
        (stage3_deep, "stage3_shortlist_deep_summary.tsv"),
    ]:
        df.to_csv(OUT_DIR / name, sep="\t", index=False)
    seed.to_csv(OUT_DIR / "stage1_seed_stability_summary.tsv", sep="\t", index=False)

    plot_top_features(
        stage1_summary,
        "Stage 1 selected logistic model: top mean absolute linear contributions",
        OUT_DIR / "stage1_top_linear_shap_style_features.png",
        OUT_DIR / "stage1_top_linear_shap_style_features.svg",
        n=15,
    )
    plot_top_features(
        stage3_summary,
        "Stage 3 selected logistic model: top mean absolute linear contributions",
        OUT_DIR / "stage3_top_linear_shap_style_features.png",
        OUT_DIR / "stage3_top_linear_shap_style_features.svg",
        n=18,
    )
    plot_family_summary(
        stage1_family,
        "Stage 1 contribution by feature family",
        OUT_DIR / "stage1_linear_shap_style_family_summary.png",
        OUT_DIR / "stage1_linear_shap_style_family_summary.svg",
    )
    plot_family_summary(
        stage3_family,
        "Stage 3 contribution by feature family",
        OUT_DIR / "stage3_linear_shap_style_family_summary.png",
        OUT_DIR / "stage3_linear_shap_style_family_summary.svg",
    )
    plot_model_screen(
        stage1_prelim,
        stage3_prelim,
        OUT_DIR / "stage1_stage3_broad_screen_top_models.png",
        OUT_DIR / "stage1_stage3_broad_screen_top_models.svg",
    )
    plot_stage2_exported_importance(
        stage2_exported_imp,
        OUT_DIR / "stage2_exported_feature_importance.png",
        OUT_DIR / "stage2_exported_feature_importance.svg",
    )
    plot_stage2_family_summary(
        stage2_family_summary,
        OUT_DIR / "stage2_exported_feature_importance_family_summary.png",
        OUT_DIR / "stage2_exported_feature_importance_family_summary.svg",
    )
    write_stage2_note(
        OUT_DIR / "STAGE2_SUBTYPE_FEATURE_INTERPRETATION_2026-04-02.md",
        OUT_DIR / "STAGE2_SUBTYPE_FEATURE_INTERPRETATION_2026-04-02.docx",
        stage2_feature_summary,
        stage2_family_summary,
    )

    internal_unresolved = 4 / 194
    external_unresolved = 8 / 24
    seed_mlp = seed[seed["model"] == "mlp_small"].iloc[0]
    lines = [
        "# Model Selection And Linear Attribution Summary (2026-04-02)",
        "",
        "## What Was Added",
        "- broad-screen comparison tables were consolidated for stage 1, stage 2, and stage 3",
        "- exact linear contribution summaries were computed for the selected logistic models in stage 1 and stage 3",
        "- feature-family aggregation plots were added to make the selected route logic easier to read",
        "",
        "## Model Comparison",
        f"- Stage 1 broad screen compared {stage1_prelim['model'].nunique()} model variants on the same compact reference feature set.",
        f"- Stage 1 broad-screen top model by mean rank: `{stage1_prelim.iloc[0]['model']}` (mean rank {stage1_prelim.iloc[0]['mean_rank']:.2f}).",
        "- Stage 1 final choice: `logreg_l2_c1` remained the main interpretable claim model, with `extra_trees_shallow` retained as the main non-linear support model.",
        f"- `mlp_small` was not adopted because seed stability was poor (`roc_auc_mean={seed_mlp['roc_auc_mean']:.3f}`, `roc_auc_std={seed_mlp['roc_auc_std']:.3f}`) despite some thresholded balanced-accuracy gains.",
        "- Stage 2 broad screen: many model families reached ceiling-level performance, so this task was not the main discriminator for framework choice.",
        "- A stage-2 stored feature-importance export and a family-level aggregation view were also added so that the escape-only subtype task is not left as a black box even though it was near ceiling across many model families.",
        "- Stage 3 broad screen: the top model family tier was effectively tied; `logreg_l2_c1` was retained because it gave a cleaner interpretable route signal while `extra_trees_shallow` remained available as non-linear support.",
        "",
        "## Linear SHAP-Style Attribution",
        "- Because the selected interpretable models are standardized logistic-regression pipelines, per-isolate additive logit contributions can be computed exactly as scaled-feature times coefficient. This yields a SHAP-style global ranking without adding a separate dependency.",
        f"- Stage 1 selected model uses `{stage1_summary.shape[0]}` features across the full 194-isolate panel.",
        f"- Stage 3 selected model uses `{stage3_summary.shape[0]}` features across the KG1/KG2/KG3 subset (`n={len(stage3_task_df)}`).",
        "- Stage 1 top families are dominated by C4/REP/V2-side coding signals, matching the coding-side interpretation of KG4-6/REC.",
        "- Stage 2 stored importance is dominated by IR k-mer, REP promoter, and IR window families, indicating that the escape-only subtype task is still reading promoter-bearing noncoding structure rather than a diffuse black-box signal.",
        "- Stage 3 top families are dominated by IR/V1 windows, IR k-mers, and companion C3/C2 signals, matching the KG3 IR/V1-weighted route interpretation.",
        "",
        "## Conservative Route Framing Still Holds",
        f"- Internal unresolved rate under the locked default route caller remains low (`4/194 = {internal_unresolved:.4f}`).",
        f"- External clean-core unresolved rate remains intentionally higher (`8/24 = {external_unresolved:.4f}`), which supports the conservative claim that external genomes are still used as support rather than as clean predictive validation.",
        "",
        "## Files In This Folder",
    ]
    lines.extend(f"- `{p.name}`" for p in sorted(OUT_DIR.iterdir(), key=lambda x: x.name))
    (OUT_DIR / "MODEL_SELECTION_AND_LINEAR_ATTRIBUTION_2026-04-02.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    save_docx(
        OUT_DIR / "MODEL_SELECTION_AND_LINEAR_ATTRIBUTION_2026-04-02.docx",
        stage1_prelim,
        stage3_prelim,
        seed,
        stage1_summary,
        stage3_summary,
        stage3_task_df,
    )

    if args.copy_final:
        copied = maybe_copy_to_final()
        if copied is not None:
            print(f"Copied package to: {copied}")

    print(f"Built package in: {OUT_DIR}")


if __name__ == "__main__":
    main()
