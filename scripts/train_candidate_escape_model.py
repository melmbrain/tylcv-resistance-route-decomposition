#!/usr/bin/env python3
"""
Train candidate-focused KG escape phenotype models.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # pragma: no cover
    StratifiedGroupKFold = None

from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHENO_DIR = PROJECT_ROOT / "results" / "kg_phenotype_model"
V2_DIR = PHENO_DIR / "v2_differential"
OUTPUT_DIR = PHENO_DIR / "candidate_model_results"
RANDOM_STATE = 42

CANDIDATE_PROTEINS = ["V2", "C3", "C4", "REP"]
CORE_CANDIDATE_PROTEINS = ["V2", "C4", "REP"]


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_inputs() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    dataset = pd.read_csv(PHENO_DIR / "phenotype_dataset.tsv", sep="\t")
    metadata = json.loads((PHENO_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    v2_dataset = pd.read_csv(V2_DIR / "v2_differential_dataset.tsv", sep="\t")
    v2_scalar = v2_dataset[["group", "record_id", "v2_ref_cosine", "v2_delta_l2"]].copy()
    merged = dataset.merge(v2_scalar, on=["group", "record_id"], how="left")
    return merged, metadata, v2_scalar


def build_feature_sets(metadata: dict) -> dict[str, list[str]]:
    blocks = metadata["feature_blocks"]
    protein_summary_by_protein = blocks["protein_summary_by_protein"]
    mutation_by_protein = blocks["mutation_by_protein"]
    ppi_by_protein = blocks["ppi_by_protein"]

    def summary_cols(proteins: list[str]) -> list[str]:
        cols = []
        for protein in proteins:
            cols.extend(protein_summary_by_protein.get(protein, []))
        return cols

    def mutation_cols(proteins: list[str]) -> list[str]:
        cols = []
        for protein in proteins:
            cols.extend(mutation_by_protein.get(protein, []))
        return cols

    def ppi_cols(proteins: list[str]) -> list[str]:
        cols = []
        for protein in proteins:
            cols.extend(ppi_by_protein.get(protein, []))
        return cols

    v2_summary = summary_cols(["V2"]) + mutation_cols(["V2"])
    c4_summary = summary_cols(["C4"]) + mutation_cols(["C4"])
    candidate_summary = summary_cols(CANDIDATE_PROTEINS) + mutation_cols(["V2", "C4", "REP"])
    candidate_summary_no_c3 = summary_cols(CORE_CANDIDATE_PROTEINS) + mutation_cols(["V2", "C4", "REP"])
    candidate_ppi = ppi_cols(CANDIDATE_PROTEINS)
    candidate_ppi_no_c3 = ppi_cols(CORE_CANDIDATE_PROTEINS)
    v2_scalar = ["v2_ref_cosine", "v2_delta_l2"]

    return {
        "v2_only_augmented": v2_summary + v2_scalar,
        "c4_only": c4_summary + ppi_cols(["C4"]),
        "v2_c4": v2_summary + c4_summary + v2_scalar,
        "v2_c4_ppi": v2_summary + c4_summary + ppi_cols(["V2", "C4"]) + v2_scalar,
        "candidate_summary": candidate_summary + v2_scalar,
        "candidate_summary_no_c3": candidate_summary_no_c3 + v2_scalar,
        "candidate_summary_ppi": candidate_summary + candidate_ppi + v2_scalar,
        "candidate_summary_ppi_no_c3": candidate_summary_no_c3 + candidate_ppi_no_c3 + v2_scalar,
        "candidate_summary_genome": candidate_summary + v2_scalar + blocks["genome_numeric"],
        "candidate_summary_genome_no_c3": candidate_summary_no_c3 + v2_scalar + blocks["genome_numeric"],
        "candidate_all": candidate_summary + candidate_ppi + v2_scalar + blocks["genome_numeric"],
    }


def build_cluster_folds(dataset: pd.DataFrame) -> list[dict]:
    X = dataset.index.to_numpy()
    y = dataset["label_escape"].to_numpy()
    groups = dataset["cluster_id"].to_numpy()
    if StratifiedGroupKFold is not None:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        splits = list(splitter.split(X, y, groups))
    else:
        splitter = GroupKFold(n_splits=5)
        splits = list(splitter.split(X, y, groups))
    folds = []
    for idx, (train_idx, test_idx) in enumerate(splits, 1):
        folds.append(
            {
                "scheme": "cluster_5fold",
                "fold_name": f"cluster_fold_{idx}",
                "train_idx": train_idx.tolist(),
                "test_idx": test_idx.tolist(),
                "test_groups": ",".join(sorted(dataset.iloc[test_idx]["cluster_id"].unique())),
            }
        )
    return folds


def build_group_pair_folds(dataset: pd.DataFrame) -> list[dict]:
    wild_groups = ["KG1", "KG2"]
    # Derived from the panel rather than hard-coded: the literal used to read
    # ["KG3", "KG4", "KG5", "KG6", "REC"] and a blanket KG6->KG5 rename left
    # "KG5" in the list twice, duplicating the KG5 holdout folds and giving that
    # group double weight in every averaged metric.
    escape_groups = sorted({g for g in dataset["group"] if g not in wild_groups})
    folds = []
    for wild in wild_groups:
        for escape in escape_groups:
            test_mask = dataset["group"].isin([wild, escape]).to_numpy()
            test_idx = np.where(test_mask)[0]
            train_idx = np.where(~test_mask)[0]
            folds.append(
                {
                    "scheme": "group_pair_holdout",
                    "fold_name": f"test_{wild}_{escape}",
                    "train_idx": train_idx.tolist(),
                    "test_idx": test_idx.tolist(),
                    "test_groups": f"{wild},{escape}",
                }
            )
    return folds


def build_model(model_name: str, y_train: np.ndarray):
    if model_name == "logreg":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        solver="liblinear",
                        class_weight="balanced",
                        max_iter=4000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
    if model_name == "mlp":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        alpha=1e-3,
                        learning_rate_init=1e-3,
                        early_stopping=True,
                        max_iter=500,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
    if model_name == "xgboost":
        positives = max(int(y_train.sum()), 1)
        negatives = max(int(len(y_train) - positives), 1)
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
    raise ValueError(f"Unknown model: {model_name}")


def compute_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, prob),
        "average_precision": average_precision_score(y_true, prob),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred),
    }


def evaluate(dataset: pd.DataFrame, feature_sets: dict[str, list[str]], folds: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows = []
    prediction_rows = []
    y_all = dataset["label_escape"].to_numpy()
    model_names = ["logreg", "xgboost", "mlp"]

    for feature_set_name, feature_cols in feature_sets.items():
        X_all = dataset[feature_cols].to_numpy(dtype=float)
        for fold in folds:
            train_idx = np.array(fold["train_idx"], dtype=int)
            test_idx = np.array(fold["test_idx"], dtype=int)
            y_train = y_all[train_idx]
            y_test = y_all[test_idx]
            for model_name in model_names:
                model = build_model(model_name, y_train)
                model.fit(X_all[train_idx], y_train)
                prob = model.predict_proba(X_all[test_idx])[:, 1]
                metrics = compute_metrics(y_test, prob)
                fold_rows.append(
                    {
                        "scheme": fold["scheme"],
                        "fold_name": fold["fold_name"],
                        "test_groups": fold["test_groups"],
                        "feature_set": feature_set_name,
                        "model": model_name,
                        "n_features": len(feature_cols),
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                        **metrics,
                    }
                )
                for row_idx, score in zip(test_idx, prob):
                    prediction_rows.append(
                        {
                            "scheme": fold["scheme"],
                            "fold_name": fold["fold_name"],
                            "feature_set": feature_set_name,
                            "model": model_name,
                            "group": dataset.iloc[row_idx]["group"],
                            "record_id": dataset.iloc[row_idx]["record_id"],
                            "label_escape": int(dataset.iloc[row_idx]["label_escape"]),
                            "prob_escape": float(score),
                        }
                    )
    return pd.DataFrame(fold_rows), pd.DataFrame(prediction_rows)


def summarize_results(fold_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        fold_df.groupby(["scheme", "feature_set", "model"])
        .agg(
            n_folds=("fold_name", "count"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            average_precision_mean=("average_precision", "mean"),
            average_precision_std=("average_precision", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            accuracy_mean=("accuracy", "mean"),
            f1_mean=("f1", "mean"),
            n_features=("n_features", "first"),
        )
        .reset_index()
    )
    return summary.sort_values(
        ["scheme", "roc_auc_mean", "balanced_accuracy_mean", "average_precision_mean"],
        ascending=[True, False, False, False],
    )


def summarize_thresholds(pred_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    thresholds = np.linspace(0.05, 0.95, 19)
    group_cols = ["scheme", "feature_set", "model"]
    for key, sub in pred_df.groupby(group_cols):
        y = sub["label_escape"].to_numpy()
        p = sub["prob_escape"].to_numpy()
        for threshold in thresholds:
            pred = (p >= threshold).astype(int)
            rows.append(
                {
                    "scheme": key[0],
                    "feature_set": key[1],
                    "model": key[2],
                    "threshold": float(threshold),
                    "balanced_accuracy": balanced_accuracy_score(y, pred),
                    "accuracy": accuracy_score(y, pred),
                    "f1": f1_score(y, pred),
                }
            )
    threshold_df = pd.DataFrame(rows)
    best = (
        threshold_df.sort_values(
            ["scheme", "feature_set", "model", "balanced_accuracy", "f1", "accuracy"],
            ascending=[True, True, True, False, False, False],
        )
        .groupby(group_cols)
        .head(1)
        .reset_index(drop=True)
    )
    return threshold_df, best


def select_best(summary_df: pd.DataFrame, scheme: str) -> pd.Series:
    sub = summary_df[summary_df["scheme"] == scheme].copy()
    sub = sub.sort_values(
        ["roc_auc_mean", "balanced_accuracy_mean", "average_precision_mean"],
        ascending=[False, False, False],
    )
    return sub.iloc[0]


def extract_linear_importance(model, feature_cols: list[str]) -> pd.DataFrame | None:
    if not isinstance(model, Pipeline):
        return None
    clf = model.named_steps.get("clf")
    if clf is None or not hasattr(clf, "coef_"):
        return None
    coef = clf.coef_.ravel()
    return (
        pd.DataFrame({"feature": feature_cols, "coefficient": coef, "abs_coefficient": np.abs(coef)})
        .sort_values("abs_coefficient", ascending=False)
        .reset_index(drop=True)
    )


def refit_selected_model(
    dataset: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    best: pd.Series,
    artifact_name: str,
    threshold_row: pd.Series | None,
) -> dict:
    feature_cols = feature_sets[best["feature_set"]]
    X = dataset[feature_cols].to_numpy(dtype=float)
    y = dataset["label_escape"].to_numpy()
    model = build_model(best["model"], y)
    model.fit(X, y)
    dump(model, OUTPUT_DIR / f"{artifact_name}.joblib")
    importance_df = extract_linear_importance(model, feature_cols)
    if importance_df is not None:
        importance_df.to_csv(OUTPUT_DIR / f"{artifact_name}_feature_importance.tsv", sep="\t", index=False)
    payload = {
        "selected_from_scheme": best["scheme"],
        "feature_set": best["feature_set"],
        "model": best["model"],
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "metrics": {
            "roc_auc_mean": float(best["roc_auc_mean"]),
            "balanced_accuracy_mean": float(best["balanced_accuracy_mean"]),
            "average_precision_mean": float(best["average_precision_mean"]),
        },
    }
    if threshold_row is not None:
        payload["recommended_threshold"] = {
            "threshold": float(threshold_row["threshold"]),
            "balanced_accuracy": float(threshold_row["balanced_accuracy"]),
            "accuracy": float(threshold_row["accuracy"]),
            "f1": float(threshold_row["f1"]),
        }
    (OUTPUT_DIR / f"{artifact_name}_metadata.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    ensure_dirs()
    dataset, metadata, _ = load_inputs()
    feature_sets = build_feature_sets(metadata)
    folds = build_cluster_folds(dataset) + build_group_pair_folds(dataset)

    pd.DataFrame(
        [
            {
                "scheme": fold["scheme"],
                "fold_name": fold["fold_name"],
                "test_groups": fold["test_groups"],
                "n_train": len(fold["train_idx"]),
                "n_test": len(fold["test_idx"]),
            }
            for fold in folds
        ]
    ).to_csv(OUTPUT_DIR / "split_summary.tsv", sep="\t", index=False)

    fold_df, pred_df = evaluate(dataset, feature_sets, folds)
    summary_df = summarize_results(fold_df)
    threshold_df, threshold_best_df = summarize_thresholds(pred_df)

    fold_df.to_csv(OUTPUT_DIR / "fold_metrics.tsv", sep="\t", index=False)
    pred_df.to_csv(OUTPUT_DIR / "fold_predictions.tsv", sep="\t", index=False)
    summary_df.to_csv(OUTPUT_DIR / "summary.tsv", sep="\t", index=False)
    threshold_df.to_csv(OUTPUT_DIR / "threshold_sweep.tsv", sep="\t", index=False)
    threshold_best_df.to_csv(OUTPUT_DIR / "threshold_recommendations.tsv", sep="\t", index=False)

    best_cluster = select_best(summary_df, "cluster_5fold")
    best_group_pair = select_best(summary_df, "group_pair_holdout")
    cluster_threshold = threshold_best_df[
        (threshold_best_df["scheme"] == best_cluster["scheme"])
        & (threshold_best_df["feature_set"] == best_cluster["feature_set"])
        & (threshold_best_df["model"] == best_cluster["model"])
    ].iloc[0]
    group_pair_threshold = threshold_best_df[
        (threshold_best_df["scheme"] == best_group_pair["scheme"])
        & (threshold_best_df["feature_set"] == best_group_pair["feature_set"])
        & (threshold_best_df["model"] == best_group_pair["model"])
    ].iloc[0]

    cluster_payload = refit_selected_model(dataset, feature_sets, best_cluster, "best_cluster_model", cluster_threshold)
    group_pair_payload = refit_selected_model(
        dataset,
        feature_sets,
        best_group_pair,
        "best_group_pair_model",
        group_pair_threshold,
    )

    report_lines = [
        "# Candidate-Focused Escape Model Results",
        "",
        "Candidate proteins: `V2`, `C3`, `C4`, validated `REP`",
        "",
        "Evaluation schemes:",
        "- `cluster_5fold`: cluster-aware split using genome similarity clusters",
        "- `group_pair_holdout`: one wild group plus one escape group held out together",
        "",
        "## Top Results",
        "",
        "| Scheme | Feature set | Model | ROC AUC | Bal Acc | AP |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in summary_df.groupby("scheme").head(5).itertuples(index=False):
        report_lines.append(
            f"| {row.scheme} | {row.feature_set} | {row.model} | "
            f"{row.roc_auc_mean:.3f} | {row.balanced_accuracy_mean:.3f} | {row.average_precision_mean:.3f} |"
        )
    report_lines += [
        "",
        "## Selected Full-Data Models",
        "",
        f"- Cluster-best model: `{cluster_payload['model']}` on `{cluster_payload['feature_set']}`",
        f"- Cluster-best ROC AUC mean: `{cluster_payload['metrics']['roc_auc_mean']:.3f}`",
        f"- Cluster-best recommended threshold: `{cluster_payload['recommended_threshold']['threshold']:.2f}`",
        f"- Cross-group-best model: `{group_pair_payload['model']}` on `{group_pair_payload['feature_set']}`",
        f"- Cross-group-best ROC AUC mean: `{group_pair_payload['metrics']['roc_auc_mean']:.3f}`",
        f"- Cross-group-best balanced accuracy mean: `{group_pair_payload['metrics']['balanced_accuracy_mean']:.3f}`",
        f"- Cross-group-best recommended threshold: `{group_pair_payload['recommended_threshold']['threshold']:.2f}`",
        "",
    ]
    (OUTPUT_DIR / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Wrote candidate-focused model results to {OUTPUT_DIR}")
    print(f"Best cluster model: {cluster_payload['model']} | {cluster_payload['feature_set']}")
    print(f"Best cross-group model: {group_pair_payload['model']} | {group_pair_payload['feature_set']}")


if __name__ == "__main__":
    main()
