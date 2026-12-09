#!/usr/bin/env python3
"""
Preliminary sequence-model screen with ~20 model variants.

This is the broad first-pass screen:
- fixed feature definitions
- many model families / variants
- quick ranking by cross-validated metrics

The goal is not to make the final claim here.
The goal is to shortlist which model families deserve deeper calibrated analysis.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "sequence_preliminary_20_model_screen_2026-03-29"
RANDOM_STATE = 42

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_escape_subtype_models as mech  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)


TASKS = [
    {
        "task_name": "stage1_group_pair_compact",
        "feature_set": "current_compact_reference",
        "label_col": "label_escape",
        "fold_builder": "group_pair_holdout",
        "description": "Global wild-vs-escape compact reference task.",
    },
    {
        "task_name": "stage2_escape_subtype_kg3_route",
        "feature_set": "kg3_route",
        "label_col": "label_subtype_kg3",
        "fold_builder": "escape_cluster_5fold",
        "description": "Escape-only KG3 subtype task.",
    },
    {
        "task_name": "stage3_kg3_vs_wild_route",
        "feature_set": "kg3_route",
        "label_col": "label_kg3_escape",
        "fold_builder": "kg3_escape_cluster_5fold",
        "description": "Dedicated KG3-vs-wild route task.",
    },
]


MODEL_ORDER = [
    "logreg_l2_c1",
    "logreg_l1_c1",
    "logreg_elasticnet_02",
    "logreg_elasticnet_05",
    "svm_linear_c05",
    "svm_linear_c2",
    "svm_rbf_c1",
    "svm_rbf_c3",
    "svm_poly2_c1",
    "random_forest",
    "random_forest_shallow",
    "extra_trees",
    "extra_trees_shallow",
    "hist_gb",
    "gradient_boosting",
    "adaboost",
    "xgboost",
    "xgboost_shallow",
    "mlp_small",
    "mlp_medium",
    "gaussian_nb",
]


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_model(model_name: str, y_train: np.ndarray):
    positives = max(int(y_train.sum()), 1)
    negatives = max(int(len(y_train) - positives), 1)

    if model_name == "logreg_l2_c1":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(solver="liblinear", penalty="l2", C=1.0, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "logreg_l1_c1":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(solver="liblinear", penalty="l1", C=1.0, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "logreg_elasticnet_02":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(solver="saga", penalty="elasticnet", l1_ratio=0.2, class_weight="balanced", max_iter=6000, random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "logreg_elasticnet_05":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(solver="saga", penalty="elasticnet", l1_ratio=0.5, class_weight="balanced", max_iter=6000, random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "svm_linear_c05":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", SVC(kernel="linear", C=0.5, probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "svm_linear_c2":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", SVC(kernel="linear", C=2.0, probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "svm_rbf_c1":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "svm_rbf_c3":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "svm_poly2_c1":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", SVC(kernel="poly", degree=2, C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "random_forest":
        return RandomForestClassifier(n_estimators=600, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=4)
    if model_name == "random_forest_shallow":
        return RandomForestClassifier(n_estimators=600, max_depth=4, min_samples_leaf=3, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=4)
    if model_name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=700, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=4)
    if model_name == "extra_trees_shallow":
        return ExtraTreesClassifier(n_estimators=700, max_depth=4, min_samples_leaf=3, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=4)
    if model_name == "hist_gb":
        return HistGradientBoostingClassifier(learning_rate=0.05, max_depth=3, max_iter=300, min_samples_leaf=5, l2_regularization=1.0, random_state=RANDOM_STATE)
    if model_name == "gradient_boosting":
        return GradientBoostingClassifier(learning_rate=0.05, n_estimators=250, max_depth=2, random_state=RANDOM_STATE)
    if model_name == "adaboost":
        return AdaBoostClassifier(n_estimators=300, learning_rate=0.05, random_state=RANDOM_STATE)
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            min_child_weight=1,
            random_state=RANDOM_STATE,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=negatives / positives,
            n_jobs=4,
        )
    if model_name == "xgboost_shallow":
        return XGBClassifier(
            n_estimators=200,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            min_child_weight=1,
            random_state=RANDOM_STATE,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=negatives / positives,
            n_jobs=4,
        )
    if model_name == "mlp_small":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, learning_rate_init=1e-3, early_stopping=True, max_iter=500, random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "mlp_medium":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, early_stopping=True, max_iter=500, random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "gaussian_nb":
        return GaussianNB()
    raise ValueError(model_name)


def build_task_dataset(dataset: pd.DataFrame, task_name: str) -> tuple[pd.DataFrame, list[dict]]:
    if task_name == "stage1_group_pair_compact":
        task_df = dataset.copy().reset_index(drop=True)
        folds = mech.build_group_pair_folds(task_df)
        return task_df, folds
    if task_name == "stage2_escape_subtype_kg3_route":
        task_df = dataset[dataset["label_escape"] == 1].copy().reset_index(drop=True)
        folds = mech.build_cluster_folds(task_df, "label_subtype_kg3", "escape_cluster_5fold")
        return task_df, folds
    if task_name == "stage3_kg3_vs_wild_route":
        task_df = dataset[dataset["group"].isin(["KG1", "KG2", "KG3"])].copy().reset_index(drop=True)
        task_df["label_kg3_escape"] = (task_df["group"] == "KG3").astype(int)
        folds = mech.build_cluster_folds(task_df, "label_kg3_escape", "kg3_escape_cluster_5fold")
        return task_df, folds
    raise ValueError(task_name)


def safe_roc_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    return roc_auc_score(y_true, prob) if len(np.unique(y_true)) == 2 else float("nan")


def safe_average_precision(y_true: np.ndarray, prob: np.ndarray) -> float:
    return average_precision_score(y_true, prob) if int(y_true.sum()) > 0 else float("nan")


def evaluate_task(
    dataset: pd.DataFrame,
    label_col: str,
    feature_cols: list[str],
    folds: list[dict],
    metadata: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    failures = []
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
        X_train = X_all[train_idx]
        X_test = X_all[test_idx]

        for model_name in MODEL_ORDER:
            try:
                model = build_model(model_name, y_train)
                model.fit(X_train, y_train)
                prob = model.predict_proba(X_test)[:, 1]
                pred = (prob >= 0.5).astype(int)
                rows.append(
                    {
                        "scheme": fold["scheme"],
                        "fold_name": fold["fold_name"],
                        "test_groups": fold["test_groups"],
                        "model": model_name,
                        "n_features": len(fold_feature_cols),
                        "roc_auc": safe_roc_auc(y_test, prob),
                        "average_precision": safe_average_precision(y_test, prob),
                        "balanced_accuracy_05": balanced_accuracy_score(y_test, pred),
                        "f1_05": f1_score(y_test, pred, zero_division=0),
                    }
                )
            except Exception as exc:  # pragma: no cover
                failures.append(
                    {
                        "scheme": fold["scheme"],
                        "fold_name": fold["fold_name"],
                        "model": model_name,
                        "error": repr(exc),
                    }
                )

    return pd.DataFrame(rows), pd.DataFrame(failures)


def summarize_task(fold_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        fold_df.groupby(["scheme", "model"])
        .agg(
            n_folds=("fold_name", "count"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            average_precision_mean=("average_precision", "mean"),
            average_precision_std=("average_precision", "std"),
            balanced_accuracy_05_mean=("balanced_accuracy_05", "mean"),
            balanced_accuracy_05_std=("balanced_accuracy_05", "std"),
            f1_05_mean=("f1_05", "mean"),
            n_features=("n_features", "median"),
        )
        .reset_index()
    )
    summary["rank_roc_auc"] = summary["roc_auc_mean"].rank(method="min", ascending=False)
    summary["rank_ap"] = summary["average_precision_mean"].rank(method="min", ascending=False)
    summary["rank_bal_acc_05"] = summary["balanced_accuracy_05_mean"].rank(method="min", ascending=False)
    summary["mean_rank"] = summary[["rank_roc_auc", "rank_ap", "rank_bal_acc_05"]].mean(axis=1)
    return summary.sort_values(["mean_rank", "roc_auc_mean", "average_precision_mean"], ascending=[True, False, False])


def write_report(task_outputs: list[dict], shortlist_df: pd.DataFrame) -> None:
    lines = [
        "# Preliminary 20+ Model Screen",
        "",
        "Date: 2026-03-29",
        "",
        "Purpose:",
        "",
        "- emulate the common paper workflow of bringing many candidate models into a first-pass screen",
        "- keep this stage broad and lightweight",
        "- use it only to shortlist model families for deeper calibrated analysis",
        "",
        f"Models screened: `{len(MODEL_ORDER)}`",
        "",
        "Screened models:",
        "",
    ]
    lines.extend([f"- `{name}`" for name in MODEL_ORDER])

    for task in task_outputs:
        summary_df = task["summary_df"]
        lines += [
            "",
            f"## {task['task_name']}",
            "",
            task["description"],
            "",
            f"- feature set: `{task['feature_set']}`",
            f"- label: `{task['label_col']}`",
            f"- folds: `{task['n_folds']}`",
            "",
            "| Model | Mean rank | ROC AUC | AP | Bal Acc@0.5 |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in summary_df.head(10).itertuples(index=False):
            lines.append(
                f"| {row.model} | {row.mean_rank:.2f} | {row.roc_auc_mean:.3f} | "
                f"{row.average_precision_mean:.3f} | {row.balanced_accuracy_05_mean:.3f} |"
            )

    lines += [
        "",
        "## Suggested shortlist",
        "",
        "| Task | Model | Mean rank | ROC AUC | AP | Bal Acc@0.5 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in shortlist_df.itertuples(index=False):
        lines.append(
            f"| {row.task_name} | {row.model} | {row.mean_rank:.2f} | {row.roc_auc_mean:.3f} | "
            f"{row.average_precision_mean:.3f} | {row.balanced_accuracy_05_mean:.3f} |"
        )

    lines += [
        "",
        "Use this screen carefully:",
        "",
        "- this is a preliminary ranking layer, not the final claim layer",
        "- final interpretation should still come from deeper calibrated analysis and mechanism consistency checks",
    ]
    (OUTPUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    dataset, metadata = mech.load_inputs()
    stage1_features, stage2_features, stage3_features = mech.build_feature_sets(metadata)
    feature_lookup = {
        "stage1_group_pair_compact": stage1_features,
        "stage2_escape_subtype_kg3_route": stage2_features,
        "stage3_kg3_vs_wild_route": stage3_features,
    }

    manifest_rows = []
    summary_rows = []
    shortlist_rows = []
    task_outputs = []

    for task in TASKS:
        task_df, folds = build_task_dataset(dataset, task["task_name"])
        feature_cols = feature_lookup[task["task_name"]][task["feature_set"]]
        fold_df, fail_df = evaluate_task(task_df, task["label_col"], feature_cols, folds, metadata)
        summary_df = summarize_task(fold_df)

        task_dir = OUTPUT_DIR / task["task_name"]
        task_dir.mkdir(parents=True, exist_ok=True)
        fold_df.to_csv(task_dir / "fold_metrics.tsv", sep="\t", index=False)
        summary_df.to_csv(task_dir / "summary.tsv", sep="\t", index=False)
        if not fail_df.empty:
            fail_df.to_csv(task_dir / "failures.tsv", sep="\t", index=False)

        manifest_rows.append(
            {
                "task_name": task["task_name"],
                "feature_set": task["feature_set"],
                "label_col": task["label_col"],
                "n_rows": len(task_df),
                "n_folds": len(folds),
                "n_models": len(MODEL_ORDER),
                "description": task["description"],
            }
        )
        for row in summary_df.itertuples(index=False):
            summary_rows.append({"task_name": task["task_name"], **row._asdict()})
        for row in summary_df.head(5).itertuples(index=False):
            shortlist_rows.append({"task_name": task["task_name"], **row._asdict()})
        task_outputs.append({**task, "n_folds": len(folds), "summary_df": summary_df})

    manifest_df = pd.DataFrame(manifest_rows)
    summary_by_task_df = pd.DataFrame(summary_rows)
    shortlist_df = pd.DataFrame(shortlist_rows)

    manifest_df.to_csv(OUTPUT_DIR / "task_manifest.tsv", sep="\t", index=False)
    summary_by_task_df.to_csv(OUTPUT_DIR / "summary_by_task.tsv", sep="\t", index=False)
    shortlist_df.to_csv(OUTPUT_DIR / "shortlist_top5_by_task.tsv", sep="\t", index=False)
    write_report(task_outputs, shortlist_df)
    print(f"[ok] wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
