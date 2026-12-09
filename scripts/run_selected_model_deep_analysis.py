#!/usr/bin/env python3
"""
Deep follow-up on the selected sequence-side models.

Focus:
- keep only the selected reference and support models
- compute out-of-fold predictions
- compare calibration side-by-side
- quantify family-level permutation importance
- record model agreement / disagreement at isolate level
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "selected_model_deep_analysis_2026-03-29"
RANDOM_STATE = 42
N_PERMUTATIONS = 30

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_escape_subtype_models as mech  # noqa: E402
import run_sequence_preliminary_20_model_screen as prelim  # noqa: E402
import run_sequence_shortlist_deep_checks as deep  # noqa: E402


TASKS = [
    {
        "task_name": "stage1_group_pair_compact",
        "feature_set": "current_compact_reference",
        "label_col": "label_escape",
        "models": ["logreg_l2_c1", "extra_trees_shallow"],
    },
    {
        "task_name": "stage3_kg3_vs_wild_route",
        "feature_set": "kg3_route",
        "label_col": "label_kg3_escape",
        "models": ["logreg_l2_c1", "extra_trees_shallow"],
    },
]


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_roc_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    return roc_auc_score(y_true, prob) if len(np.unique(y_true)) == 2 else float("nan")


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": safe_roc_auc(y_true, prob),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "brier": brier_score_loss(y_true, prob),
    }


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    total = len(y_true)
    for left, right in zip(bins[:-1], bins[1:]):
        if right == 1.0:
            mask = (prob >= left) & (prob <= right)
        else:
            mask = (prob >= left) & (prob < right)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(prob[mask]))
        gap = abs(acc - conf)
        frac = mask.sum() / total
        ece += frac * gap
        mce = max(mce, gap)
    return ece, mce


def build_family_map(task_name: str, metadata: dict, feature_cols: list[str]) -> dict[str, list[str]]:
    blocks = metadata["feature_blocks"]
    fam: dict[str, list[str]] = {}

    def keep(cols: list[str]) -> list[str]:
        return [c for c in cols if c in feature_cols]

    if task_name == "stage1_group_pair_compact":
        for protein in ["V2", "C3", "C4", "REP"]:
            cols = keep(blocks["protein_summary_by_protein"].get(protein, []))
            if cols:
                fam[f"{protein}_summary"] = cols
        for protein in ["V2", "C4", "REP"]:
            cols = keep(blocks["mutation_by_protein"].get(protein, []))
            if cols:
                fam[f"{protein}_mutation"] = cols
        cols = keep(blocks["v2_scalar"])
        if cols:
            fam["V2_scalar"] = cols
    elif task_name == "stage3_kg3_vs_wild_route":
        for protein in ["V2", "C2", "C3"]:
            cols = keep(blocks["protein_summary_by_protein"].get(protein, []))
            if cols:
                fam[f"{protein}_summary"] = cols
        for protein in ["V2", "C2", "C3"]:
            cols = keep(blocks["mutation_by_protein"].get(protein, []))
            if cols:
                fam[f"{protein}_mutation"] = cols
        cols = keep(blocks["window_summary"])
        if cols:
            fam["window_summary"] = cols
        cols = keep(blocks["window_mutation"])
        if cols:
            fam["window_mutation"] = cols
        cols = keep(blocks["window_kmer"])
        if cols:
            fam["ir_kmer"] = cols
        cols = keep(blocks["mechanism_window_scalars"])
        if cols:
            fam["mechanism_scalars"] = cols
        cols = keep(blocks["v2_scalar"])
        if cols:
            fam["V2_scalar"] = cols
    return fam


def permutation_family_importance(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float,
    families: dict[str, list[int]],
    rng: np.random.Generator,
) -> list[dict[str, float]]:
    base_prob = model.predict_proba(X_test)[:, 1]
    base_metrics = compute_metrics(y_test, base_prob, threshold)
    rows: list[dict[str, float]] = []
    for family_name, idxs in families.items():
        if not idxs:
            continue
        roc_deltas = []
        bal_deltas = []
        for _ in range(N_PERMUTATIONS):
            X_perm = X_test.copy()
            perm_order = rng.permutation(X_perm.shape[0])
            X_perm[:, idxs] = X_perm[perm_order][:, idxs]
            prob = model.predict_proba(X_perm)[:, 1]
            metrics = compute_metrics(y_test, prob, threshold)
            roc_deltas.append(base_metrics["roc_auc"] - metrics["roc_auc"])
            bal_deltas.append(base_metrics["balanced_accuracy"] - metrics["balanced_accuracy"])
        rows.append(
            {
                "family": family_name,
                "n_features_in_family": len(idxs),
                "delta_roc_auc_mean": float(np.mean(roc_deltas)),
                "delta_roc_auc_std": float(np.std(roc_deltas)),
                "delta_balanced_accuracy_mean": float(np.mean(bal_deltas)),
                "delta_balanced_accuracy_std": float(np.std(bal_deltas)),
            }
        )
    return rows


def analyze_task(task_spec: dict, dataset: pd.DataFrame, metadata: dict) -> dict:
    task_name = task_spec["task_name"]
    task_df, folds = prelim.build_task_dataset(dataset, task_name)
    stage1_features, stage2_features, stage3_features = mech.build_feature_sets(metadata)
    feature_lookup = {
        "stage1_group_pair_compact": stage1_features,
        "stage2_escape_subtype_kg3_route": stage2_features,
        "stage3_kg3_vs_wild_route": stage3_features,
    }
    feature_cols = feature_lookup[task_name][task_spec["feature_set"]]
    label_col = task_spec["label_col"]
    y_all = task_df[label_col].to_numpy(dtype=int)

    task_dir = OUTPUT_DIR / task_name
    task_dir.mkdir(parents=True, exist_ok=True)

    prediction_rows = []
    fold_rows = []
    importance_rows = []

    for fold in folds:
        train_idx = np.array(fold["train_idx"], dtype=int)
        test_idx = np.array(fold["test_idx"], dtype=int)
        train_df = task_df.iloc[train_idx]
        test_df = task_df.iloc[test_idx]
        y_train = y_all[train_idx]
        y_test = y_all[test_idx]

        fold_feature_cols = mech.select_train_only_dynamic_features(train_df, feature_cols, metadata)
        X_all = task_df[fold_feature_cols].to_numpy(dtype=float)
        groups = train_df["cluster_id"].to_numpy()
        family_map = build_family_map(task_name, metadata, fold_feature_cols)
        family_indices = {
            fam: [fold_feature_cols.index(c) for c in cols if c in fold_feature_cols]
            for fam, cols in family_map.items()
        }

        for model_name in task_spec["models"]:
            threshold_info = deep.calibrate_threshold(X_all[train_idx], y_train, groups, model_name)
            model = prelim.build_model(model_name, y_train)
            model.fit(X_all[train_idx], y_train)
            prob = model.predict_proba(X_all[test_idx])[:, 1]
            threshold = float(threshold_info["threshold"])
            pred = (prob >= threshold).astype(int)
            metrics = compute_metrics(y_test, prob, threshold)

            ece, mce = expected_calibration_error(y_test, prob, n_bins=10)
            fold_rows.append(
                {
                    "task_name": task_name,
                    "fold_name": fold["fold_name"],
                    "test_groups": fold["test_groups"],
                    "model": model_name,
                    "n_features": len(fold_feature_cols),
                    "threshold": threshold,
                    "roc_auc": metrics["roc_auc"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "accuracy": metrics["accuracy"],
                    "f1": metrics["f1"],
                    "brier": metrics["brier"],
                    "ece_10bin": ece,
                    "mce_10bin": mce,
                }
            )

            for (_, sample), p, yh, yp in zip(test_df.iterrows(), prob, y_test, pred):
                prediction_rows.append(
                    {
                        "task_name": task_name,
                        "fold_name": fold["fold_name"],
                        "model": model_name,
                        "record_id": sample["record_id"],
                        "group": sample["group"],
                        "cluster_id": sample["cluster_id"],
                        "y_true": int(yh),
                        "prob": float(p),
                        "threshold": threshold,
                        "pred": int(yp),
                        "correct": int(int(yp) == int(yh)),
                    }
                )

            rng = np.random.default_rng(RANDOM_STATE + abs(hash((task_name, fold["fold_name"], model_name))) % 100000)
            importance = permutation_family_importance(
                model=model,
                X_test=X_all[test_idx],
                y_test=y_test,
                threshold=threshold,
                families=family_indices,
                rng=rng,
            )
            for row in importance:
                importance_rows.append(
                    {
                        "task_name": task_name,
                        "fold_name": fold["fold_name"],
                        "model": model_name,
                        **row,
                    }
                )

    pred_df = pd.DataFrame(prediction_rows)
    fold_df = pd.DataFrame(fold_rows)
    importance_df = pd.DataFrame(importance_rows)

    pred_df.to_csv(task_dir / "fold_predictions.tsv", sep="\t", index=False)
    fold_df.to_csv(task_dir / "fold_metrics.tsv", sep="\t", index=False)
    importance_df.to_csv(task_dir / "family_permutation_importance.tsv", sep="\t", index=False)

    summary_df = (
        fold_df.groupby("model")
        .agg(
            n_folds=("fold_name", "count"),
            roc_auc_mean=("roc_auc", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            accuracy_mean=("accuracy", "mean"),
            f1_mean=("f1", "mean"),
            brier_mean=("brier", "mean"),
            ece_10bin_mean=("ece_10bin", "mean"),
            threshold_mean=("threshold", "mean"),
            n_features_median=("n_features", "median"),
        )
        .reset_index()
        .sort_values(["roc_auc_mean", "balanced_accuracy_mean"], ascending=[False, False])
    )
    summary_df.to_csv(task_dir / "model_summary.tsv", sep="\t", index=False)

    importance_summary = (
        importance_df.groupby(["model", "family"])
        .agg(
            n_folds=("fold_name", "count"),
            n_features_in_family=("n_features_in_family", "median"),
            delta_roc_auc_mean=("delta_roc_auc_mean", "mean"),
            delta_balanced_accuracy_mean=("delta_balanced_accuracy_mean", "mean"),
        )
        .reset_index()
        .sort_values(["model", "delta_roc_auc_mean", "delta_balanced_accuracy_mean"], ascending=[True, False, False])
    )
    importance_summary.to_csv(task_dir / "family_importance_summary.tsv", sep="\t", index=False)

    pivot_pred = pred_df.pivot_table(
        index=["record_id", "group", "cluster_id", "y_true"],
        columns="model",
        values="pred",
        aggfunc="first",
    ).reset_index()
    pivot_prob = pred_df.pivot_table(
        index=["record_id", "group", "cluster_id", "y_true"],
        columns="model",
        values="prob",
        aggfunc="first",
    ).reset_index()
    merged = pivot_pred.merge(pivot_prob, on=["record_id", "group", "cluster_id", "y_true"], suffixes=("_pred", "_prob"))
    models = task_spec["models"]
    if len(models) == 2:
        m1, m2 = models
        merged["agree"] = (merged[f"{m1}_pred"] == merged[f"{m2}_pred"]).astype(int)
        merged["disagreement_direction"] = np.where(
            merged["agree"] == 1,
            "agree",
            np.where(merged[f"{m1}_pred"] > merged[f"{m2}_pred"], f"{m1}_only_positive", f"{m2}_only_positive"),
        )
        agreement_summary = (
            merged.groupby(["group", "y_true", "disagreement_direction"])
            .size()
            .reset_index(name="n")
            .sort_values(["group", "y_true", "disagreement_direction"])
        )
        disagreement_isolates = merged[merged["agree"] == 0].copy()
    else:
        agreement_summary = pd.DataFrame()
        disagreement_isolates = pd.DataFrame()
    agreement_summary.to_csv(task_dir / "agreement_summary.tsv", sep="\t", index=False)
    disagreement_isolates.to_csv(task_dir / "disagreement_isolates.tsv", sep="\t", index=False)

    return {
        "task_name": task_name,
        "summary_df": summary_df,
        "importance_summary_df": importance_summary,
        "agreement_df": agreement_summary,
    }


def write_report(task_outputs: list[dict]) -> None:
    lines = [
        "# Selected Model Deep Analysis",
        "",
        "Date: 2026-03-29",
        "",
        "Purpose:",
        "",
        "- go deeper on the selected sequence-side models before full Results drafting",
        "- compare the selected reference and support models side-by-side",
        "- quantify calibration, family-level importance, and isolate-level agreement",
    ]
    for task in task_outputs:
        lines += [
            "",
            f"## {task['task_name']}",
            "",
            "### Model summary",
            "",
            "| Model | ROC AUC | Bal Acc | Brier | ECE | Threshold |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in task["summary_df"].itertuples(index=False):
            lines.append(
                f"| {row.model} | {row.roc_auc_mean:.3f} | {row.balanced_accuracy_mean:.3f} | "
                f"{row.brier_mean:.3f} | {row.ece_10bin_mean:.3f} | {row.threshold_mean:.2f} |"
            )
        if not task["importance_summary_df"].empty:
            lines += [
                "",
                "### Top family-level importance",
                "",
                "| Model | Family | dROC AUC | dBal Acc |",
                "|---|---|---:|---:|",
            ]
            for model_name, sub in task["importance_summary_df"].groupby("model", sort=False):
                for row in sub.head(5).itertuples(index=False):
                    lines.append(
                        f"| {model_name} | {row.family} | {row.delta_roc_auc_mean:.3f} | {row.delta_balanced_accuracy_mean:.3f} |"
                    )
    (OUTPUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    dataset, metadata = mech.load_inputs()
    task_outputs = []
    for task_spec in TASKS:
        task_outputs.append(analyze_task(task_spec, dataset, metadata))
    write_report(task_outputs)
    print(f"[ok] wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
