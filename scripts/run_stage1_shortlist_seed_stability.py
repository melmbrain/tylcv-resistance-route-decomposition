#!/usr/bin/env python3
"""
Seed-stability check for the top stage-1 shortlisted models.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # pragma: no cover
    StratifiedGroupKFold = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "stage1_shortlist_seed_stability_2026-03-29"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_escape_subtype_models as mech  # noqa: E402

SEEDS = [11, 23, 42, 57, 91]
MODELS = ["logreg_l2_c1", "extra_trees_shallow", "mlp_small"]


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_model(model_name: str, seed: int):
    if model_name == "logreg_l2_c1":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(solver="liblinear", penalty="l2", C=1.0, class_weight="balanced", max_iter=5000, random_state=seed)),
            ]
        )
    if model_name == "extra_trees_shallow":
        return ExtraTreesClassifier(n_estimators=700, max_depth=4, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=4)
    if model_name == "mlp_small":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, learning_rate_init=1e-3, early_stopping=True, max_iter=500, random_state=seed)),
            ]
        )
    raise ValueError(model_name)


def build_inner_splits(y: np.ndarray, groups: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2 or len(np.unique(y)) < 2:
        return []
    n_splits = min(5, len(unique_groups))
    if n_splits < 2:
        return []
    X = np.arange(len(y))
    if StratifiedGroupKFold is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(X, y, groups))
    splitter = GroupKFold(n_splits=n_splits)
    return list(splitter.split(X, y, groups))


def calibrate_threshold(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model_name: str, seed: int) -> float:
    inner_splits = build_inner_splits(y, groups, seed)
    if not inner_splits:
        return 0.5
    preds = np.full(len(y), np.nan)
    for tr, va in inner_splits:
        y_tr = y[tr]
        if len(np.unique(y_tr)) < 2:
            continue
        model = build_model(model_name, seed)
        model.fit(X[tr], y_tr)
        preds[va] = model.predict_proba(X[va])[:, 1]
    valid = ~np.isnan(preds)
    if valid.sum() == 0:
        return 0.5
    rows = []
    for thr in np.linspace(0.05, 0.95, 19):
        pred = (preds[valid] >= thr).astype(int)
        rows.append((thr, balanced_accuracy_score(y[valid], pred), f1_score(y[valid], pred, zero_division=0), accuracy_score(y[valid], pred)))
    rows.sort(key=lambda x: (x[1], x[2], x[3]), reverse=True)
    return float(rows[0][0])


def main() -> None:
    ensure_dirs()
    dataset, metadata = mech.load_inputs()
    stage1_features, _, _ = mech.build_feature_sets(metadata)
    feature_cols = stage1_features["current_compact_reference"]
    folds = mech.build_group_pair_folds(dataset)
    y_all = dataset["label_escape"].to_numpy(dtype=int)
    rows = []
    for seed in SEEDS:
        for fold in folds:
            train_idx = np.array(fold["train_idx"], dtype=int)
            test_idx = np.array(fold["test_idx"], dtype=int)
            y_train = y_all[train_idx]
            y_test = y_all[test_idx]
            fold_feature_cols = mech.select_train_only_dynamic_features(dataset.iloc[train_idx], feature_cols, metadata)
            X_all = dataset[fold_feature_cols].to_numpy(dtype=float)
            groups = dataset.iloc[train_idx]["cluster_id"].to_numpy()
            for model_name in MODELS:
                thr = calibrate_threshold(X_all[train_idx], y_train, groups, model_name, seed)
                model = build_model(model_name, seed)
                model.fit(X_all[train_idx], y_train)
                prob = model.predict_proba(X_all[test_idx])[:, 1]
                pred = (prob >= thr).astype(int)
                rows.append({
                    "seed": seed,
                    "fold_name": fold["fold_name"],
                    "model": model_name,
                    "roc_auc": roc_auc_score(y_test, prob),
                    "average_precision": average_precision_score(y_test, prob),
                    "balanced_accuracy": balanced_accuracy_score(y_test, pred),
                    "accuracy": accuracy_score(y_test, pred),
                    "f1": f1_score(y_test, pred, zero_division=0),
                    "threshold": thr,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "fold_metrics.tsv", sep="\t", index=False)
    summary = (
        df.groupby("model")
        .agg(
            n_runs=("fold_name", "count"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            average_precision_mean=("average_precision", "mean"),
            f1_mean=("f1", "mean"),
            threshold_mean=("threshold", "mean"),
            threshold_std=("threshold", "std"),
        )
        .reset_index()
        .sort_values(["roc_auc_mean", "balanced_accuracy_mean"], ascending=[False, False])
    )
    summary.to_csv(OUTPUT_DIR / "summary.tsv", sep="\t", index=False)
    report = [
        "# Stage-1 Shortlist Seed Stability",
        "",
        "Models:",
        "",
        "- `logreg_l2_c1`",
        "- `extra_trees_shallow`",
        "- `mlp_small`",
        "",
        f"Seeds: `{SEEDS}`",
        "",
        "| Model | ROC AUC mean | ROC AUC std | Bal Acc mean | Bal Acc std | Threshold mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        report.append(
            f"| {row.model} | {row.roc_auc_mean:.3f} | {row.roc_auc_std:.3f} | {row.balanced_accuracy_mean:.3f} | "
            f"{row.balanced_accuracy_std:.3f} | {row.threshold_mean:.2f} |"
        )
    (OUTPUT_DIR / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"[ok] wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
