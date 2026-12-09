#!/usr/bin/env python3
"""
Deep calibrated follow-up on the preliminary shortlist.

Workflow:
1. wide preliminary screen
2. shortlist top models by task
3. rerun only the shortlisted models with threshold calibration

This script implements step 3.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # pragma: no cover
    StratifiedGroupKFold = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRELIM_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "sequence_preliminary_20_model_screen_2026-03-29"
OUTPUT_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "sequence_shortlist_deep_checks_2026-03-29"
RANDOM_STATE = 42

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_escape_subtype_models as mech  # noqa: E402
import run_sequence_preliminary_20_model_screen as prelim  # noqa: E402


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_inner_splits(y: np.ndarray, groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2 or len(np.unique(y)) < 2:
        return []
    n_splits = min(5, len(unique_groups))
    if n_splits < 2:
        return []
    X = np.arange(len(y))
    if StratifiedGroupKFold is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        return list(splitter.split(X, y, groups))
    splitter = GroupKFold(n_splits=n_splits)
    return list(splitter.split(X, y, groups))


def safe_roc_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    return roc_auc_score(y_true, prob) if len(np.unique(y_true)) == 2 else float("nan")


def safe_average_precision(y_true: np.ndarray, prob: np.ndarray) -> float:
    return average_precision_score(y_true, prob) if int(y_true.sum()) > 0 else float("nan")


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": safe_roc_auc(y_true, prob),
        "average_precision": safe_average_precision(y_true, prob),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def calibrate_threshold(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model_name: str) -> dict[str, float]:
    inner_splits = build_inner_splits(y, groups)
    if not inner_splits:
        return {"threshold": 0.5, "balanced_accuracy": float("nan"), "accuracy": float("nan"), "f1": float("nan")}

    predictions = np.full(len(y), np.nan, dtype=float)
    for inner_train_idx, inner_val_idx in inner_splits:
        y_inner_train = y[inner_train_idx]
        if len(np.unique(y_inner_train)) < 2:
            continue
        model = prelim.build_model(model_name, y_inner_train)
        model.fit(X[inner_train_idx], y_inner_train)
        predictions[inner_val_idx] = model.predict_proba(X[inner_val_idx])[:, 1]

    valid_mask = ~np.isnan(predictions)
    if valid_mask.sum() == 0 or len(np.unique(y[valid_mask])) < 2:
        return {"threshold": 0.5, "balanced_accuracy": float("nan"), "accuracy": float("nan"), "f1": float("nan")}

    y_valid = y[valid_mask]
    p_valid = predictions[valid_mask]
    rows = []
    for threshold in np.linspace(0.05, 0.95, 19):
        pred = (p_valid >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "balanced_accuracy": balanced_accuracy_score(y_valid, pred),
                "accuracy": accuracy_score(y_valid, pred),
                "f1": f1_score(y_valid, pred, zero_division=0),
            }
        )
    threshold_df = pd.DataFrame(rows).sort_values(
        ["balanced_accuracy", "f1", "accuracy"],
        ascending=[False, False, False],
    )
    return threshold_df.iloc[0].to_dict()


def evaluate_task(
    dataset: pd.DataFrame,
    label_col: str,
    feature_cols: list[str],
    folds: list[dict],
    metadata: dict,
    model_names: list[str],
) -> pd.DataFrame:
    rows = []
    y_all = dataset[label_col].to_numpy(dtype=int)
    for fold in folds:
        train_idx = np.array(fold["train_idx"], dtype=int)
        test_idx = np.array(fold["test_idx"], dtype=int)
        y_train = y_all[train_idx]
        y_test = y_all[test_idx]
        if len(np.unique(y_train)) < 2:
            continue

        fold_feature_cols = mech.select_train_only_dynamic_features(
            dataset.iloc[train_idx],
            feature_cols,
            metadata,
        )
        X_all = dataset[fold_feature_cols].to_numpy(dtype=float)
        groups = dataset.iloc[train_idx]["cluster_id"].to_numpy()

        for model_name in model_names:
            threshold_info = calibrate_threshold(X_all[train_idx], y_train, groups, model_name)
            model = prelim.build_model(model_name, y_train)
            model.fit(X_all[train_idx], y_train)
            prob = model.predict_proba(X_all[test_idx])[:, 1]
            metrics = compute_metrics(y_test, prob, threshold=threshold_info["threshold"])
            rows.append(
                {
                    "scheme": fold["scheme"],
                    "fold_name": fold["fold_name"],
                    "test_groups": fold["test_groups"],
                    "model": model_name,
                    "n_features": len(fold_feature_cols),
                    "calibrated_threshold": threshold_info["threshold"],
                    "calibration_balanced_accuracy": threshold_info["balanced_accuracy"],
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def summarize_task(fold_df: pd.DataFrame) -> pd.DataFrame:
    return (
        fold_df.groupby(["scheme", "model"])
        .agg(
            n_folds=("fold_name", "count"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            average_precision_mean=("average_precision", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            accuracy_mean=("accuracy", "mean"),
            f1_mean=("f1", "mean"),
            threshold_mean=("calibrated_threshold", "mean"),
            n_features=("n_features", "median"),
        )
        .reset_index()
        .sort_values(["roc_auc_mean", "balanced_accuracy_mean", "average_precision_mean"], ascending=[False, False, False])
    )


def write_report(task_outputs: list[dict]) -> None:
    lines = [
        "# Shortlist Deep Checks",
        "",
        "Date: 2026-03-29",
        "",
        "Purpose:",
        "",
        "- take the top-5 preliminary models for each task",
        "- rerun them with threshold calibration",
        "- decide which families are worth carrying forward as the main deep-analysis set",
    ]
    for task in task_outputs:
        lines += [
            "",
            f"## {task['task_name']}",
            "",
            "| Model | ROC AUC | Bal Acc | AP | Threshold |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in task["summary_df"].itertuples(index=False):
            lines.append(
                f"| {row.model} | {row.roc_auc_mean:.3f} | {row.balanced_accuracy_mean:.3f} | "
                f"{row.average_precision_mean:.3f} | {row.threshold_mean:.2f} |"
            )
    (OUTPUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    shortlist = pd.read_csv(PRELIM_DIR / "shortlist_top5_by_task.tsv", sep="\t")
    dataset, metadata = mech.load_inputs()
    stage1_features, stage2_features, stage3_features = mech.build_feature_sets(metadata)
    feature_lookup = {
        "stage1_group_pair_compact": stage1_features,
        "stage2_escape_subtype_kg3_route": stage2_features,
        "stage3_kg3_vs_wild_route": stage3_features,
    }

    task_outputs = []
    summary_rows = []
    for task_name, task_short in shortlist.groupby("task_name", sort=False):
        task_spec = next(t for t in prelim.TASKS if t["task_name"] == task_name)
        task_df, folds = prelim.build_task_dataset(dataset, task_name)
        feature_cols = feature_lookup[task_name][task_spec["feature_set"]]
        model_names = task_short["model"].drop_duplicates().tolist()
        fold_df = evaluate_task(task_df, task_spec["label_col"], feature_cols, folds, metadata, model_names)
        summary_df = summarize_task(fold_df)

        task_dir = OUTPUT_DIR / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        fold_df.to_csv(task_dir / "fold_metrics.tsv", sep="\t", index=False)
        summary_df.to_csv(task_dir / "summary.tsv", sep="\t", index=False)

        task_outputs.append({"task_name": task_name, "summary_df": summary_df})
        for row in summary_df.itertuples(index=False):
            summary_rows.append({"task_name": task_name, **row._asdict()})

    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "summary_by_task.tsv", sep="\t", index=False)
    write_report(task_outputs)
    print(f"[ok] wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
