#!/usr/bin/env python3
"""
Train next-stage mechanism-aware escape models.

Stage 1:
- wild vs escape

Stage 2:
- KG3-like vs non-KG3 escape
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
MECH_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2"
STAGE1_DIR = MECH_DIR / "stage1_escape_results"
STAGE2_DIR = MECH_DIR / "stage2_subtype_results"
STAGE3_DIR = MECH_DIR / "stage3_kg3_vs_wild_results"
RANDOM_STATE = 42
MECHANISM_PROTEINS = ["V2", "C2", "C3", "C4", "REP"]
TRAIN_ONLY_DYNAMIC_PROTEINS = ["C2", "C3"]
MUTATION_MIN_FREQ = 3
MAX_MUT_FEATURES_PER_ENTITY = 40


def ensure_dirs() -> None:
    STAGE1_DIR.mkdir(parents=True, exist_ok=True)
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    STAGE3_DIR.mkdir(parents=True, exist_ok=True)


def dedupe(cols: list[str]) -> list[str]:
    return list(dict.fromkeys(cols))


def load_inputs() -> tuple[pd.DataFrame, dict]:
    dataset = pd.read_csv(MECH_DIR / "mechanism_dataset.tsv", sep="\t")
    metadata = json.loads((MECH_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    return dataset, metadata


def build_feature_sets(metadata: dict) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]]]:
    blocks = metadata["feature_blocks"]
    protein_summary_by_protein = blocks["protein_summary_by_protein"]
    mutation_by_protein = blocks["mutation_by_protein"]
    ppi_by_protein = blocks["ppi_by_protein"]
    window_summary_by_window = blocks["window_summary_by_window"]
    window_mutation_by_window = blocks["window_mutation_by_window"]
    v2_scalar = blocks["v2_scalar"]
    mechanism_scalars = blocks["mechanism_window_scalars"]
    ir_kmers = blocks["window_kmer"]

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

    def window_summary_cols(windows: list[str]) -> list[str]:
        cols = []
        for window_name in windows:
            cols.extend(window_summary_by_window.get(window_name, []))
        return cols

    def window_mutation_cols(windows: list[str]) -> list[str]:
        cols = []
        for window_name in windows:
            cols.extend(window_mutation_by_window.get(window_name, []))
        return cols

    window_names = list(window_summary_by_window)
    noncoding_core = (
        window_summary_cols(window_names)
        + window_mutation_cols(window_names)
        + ir_kmers
        + mechanism_scalars
    )
    coding_mechanism = summary_cols(MECHANISM_PROTEINS) + mutation_cols(MECHANISM_PROTEINS) + v2_scalar
    kg3_route = summary_cols(["V2", "C2", "C3"]) + mutation_cols(["V2", "C2", "C3"]) + noncoding_core + v2_scalar
    c2_noncoding = summary_cols(["C2", "C3"]) + mutation_cols(["C2", "C3"]) + noncoding_core

    stage1 = {
        "current_compact_reference": dedupe(
            summary_cols(["V2", "C3", "C4", "REP"]) + mutation_cols(["V2", "C4", "REP"]) + v2_scalar
        ),
        "coding_mechanism": dedupe(coding_mechanism),
        "coding_mechanism_ppi": dedupe(coding_mechanism + ppi_cols(MECHANISM_PROTEINS)),
        "noncoding_only": dedupe(noncoding_core),
        "c2_noncoding": dedupe(c2_noncoding),
        "kg3_route": dedupe(kg3_route),
        "full_mechanism": dedupe(coding_mechanism + noncoding_core),
        "full_mechanism_ppi": dedupe(coding_mechanism + noncoding_core + ppi_cols(MECHANISM_PROTEINS)),
    }
    stage2 = {
        "kg3_route": dedupe(kg3_route),
        "c2_noncoding": dedupe(c2_noncoding),
        "full_mechanism": dedupe(coding_mechanism + noncoding_core),
        "full_mechanism_ppi": dedupe(coding_mechanism + noncoding_core + ppi_cols(MECHANISM_PROTEINS)),
    }
    stage3 = {
        "kg3_route": dedupe(kg3_route),
        "c2_noncoding": dedupe(c2_noncoding),
        "full_mechanism": dedupe(coding_mechanism + noncoding_core),
        "full_mechanism_ppi": dedupe(coding_mechanism + noncoding_core + ppi_cols(MECHANISM_PROTEINS)),
    }
    return stage1, stage2, stage3


def select_train_only_dynamic_features(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    metadata: dict,
) -> list[str]:
    """Select leakage-prone mutation/window features using training rows only."""
    blocks = metadata["feature_blocks"]
    mutation_by_protein = blocks["mutation_by_protein"]
    window_mutation_by_window = blocks["window_mutation_by_window"]

    dynamic_groups: list[list[str]] = []
    for protein in TRAIN_ONLY_DYNAMIC_PROTEINS:
        dynamic_groups.append([col for col in mutation_by_protein.get(protein, []) if col in feature_cols])
    for window_name in window_mutation_by_window:
        dynamic_groups.append([col for col in window_mutation_by_window.get(window_name, []) if col in feature_cols])

    dynamic_cols = {col for group in dynamic_groups for col in group}
    selected_cols = [col for col in feature_cols if col not in dynamic_cols]

    for group_cols in dynamic_groups:
        if not group_cols:
            continue
        counts = train_df[group_cols].sum(axis=0).sort_values(ascending=False)
        chosen = counts[counts >= MUTATION_MIN_FREQ].head(MAX_MUT_FEATURES_PER_ENTITY).index.tolist()
        selected_cols.extend(chosen)

    return dedupe(selected_cols)


def build_cluster_folds(dataset: pd.DataFrame, label_col: str, scheme_name: str) -> list[dict]:
    X = dataset.index.to_numpy()
    y = dataset[label_col].to_numpy()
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
                "scheme": scheme_name,
                "fold_name": f"{scheme_name}_{idx}",
                "train_idx": train_idx.tolist(),
                "test_idx": test_idx.tolist(),
                "test_groups": ",".join(sorted(dataset.iloc[test_idx]["cluster_id"].unique())),
            }
        )
    return folds


def build_group_pair_folds(dataset: pd.DataFrame) -> list[dict]:
    wild_groups = ["KG1", "KG2"]
    # Derive the escape arm from the panel instead of hard-coding it. The list
    # used to read ["KG3", "KG4", "KG5", "KG6", "REC"]; when KG6 was merged into
    # KG5 for publication-facing labels a blanket rename turned it into
    # ["KG3", "KG4", "KG5", "KG5", "REC"], which emitted test_KG1_KG5 and
    # test_KG2_KG5 twice and gave KG5 double weight in every averaged metric.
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
    return average_precision_score(y_true, prob) if y_true.sum() > 0 else float("nan")


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": safe_roc_auc(y_true, prob),
        "average_precision": safe_average_precision(y_true, prob),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def calibrate_threshold(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_name: str,
) -> dict[str, float]:
    inner_splits = build_inner_splits(y, groups)
    if not inner_splits:
        return {"threshold": 0.5, "balanced_accuracy": float("nan"), "accuracy": float("nan"), "f1": float("nan")}

    rows = []
    predictions = np.full(len(y), np.nan, dtype=float)
    for inner_train_idx, inner_val_idx in inner_splits:
        y_inner_train = y[inner_train_idx]
        if len(np.unique(y_inner_train)) < 2:
            continue
        model = build_model(model_name, y_inner_train)
        model.fit(X[inner_train_idx], y_inner_train)
        predictions[inner_val_idx] = model.predict_proba(X[inner_val_idx])[:, 1]

    valid_mask = ~np.isnan(predictions)
    if valid_mask.sum() == 0 or len(np.unique(y[valid_mask])) < 2:
        return {"threshold": 0.5, "balanced_accuracy": float("nan"), "accuracy": float("nan"), "f1": float("nan")}

    y_valid = y[valid_mask]
    p_valid = predictions[valid_mask]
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


def evaluate(
    dataset: pd.DataFrame,
    label_col: str,
    feature_sets: dict[str, list[str]],
    folds: list[dict],
    model_names: list[str],
    metadata: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows = []
    prediction_rows = []
    y_all = dataset[label_col].to_numpy()

    for feature_set_name, feature_cols in feature_sets.items():
        for fold in folds:
            train_idx = np.array(fold["train_idx"], dtype=int)
            test_idx = np.array(fold["test_idx"], dtype=int)
            y_train = y_all[train_idx]
            y_test = y_all[test_idx]
            if len(np.unique(y_train)) < 2:
                continue
            fold_feature_cols = select_train_only_dynamic_features(
                dataset.iloc[train_idx],
                feature_cols,
                metadata,
            )
            X_all = dataset[fold_feature_cols].to_numpy(dtype=float)
            fold_groups = dataset.iloc[train_idx]["cluster_id"].to_numpy()
            for model_name in model_names:
                threshold_info = calibrate_threshold(
                    X_all[train_idx],
                    y_train,
                    fold_groups,
                    model_name,
                )
                model = build_model(model_name, y_train)
                model.fit(X_all[train_idx], y_train)
                prob = model.predict_proba(X_all[test_idx])[:, 1]
                metrics = compute_metrics(y_test, prob, threshold=threshold_info["threshold"])
                fold_rows.append(
                    {
                        "scheme": fold["scheme"],
                        "fold_name": fold["fold_name"],
                        "test_groups": fold["test_groups"],
                        "feature_set": feature_set_name,
                        "model": model_name,
                        "n_features": len(fold_feature_cols),
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                        "calibrated_threshold": threshold_info["threshold"],
                        "calibration_balanced_accuracy": threshold_info["balanced_accuracy"],
                        "calibration_accuracy": threshold_info["accuracy"],
                        "calibration_f1": threshold_info["f1"],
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
                            label_col: int(dataset.iloc[row_idx][label_col]),
                            "probability": float(score),
                            "applied_threshold": float(threshold_info["threshold"]),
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
        na_position="last",
    )


def summarize_thresholds(fold_df: pd.DataFrame) -> pd.DataFrame:
    return (
        fold_df.groupby(["scheme", "feature_set", "model"])
        .agg(
            n_folds=("fold_name", "count"),
            threshold_mean=("calibrated_threshold", "mean"),
            threshold_median=("calibrated_threshold", "median"),
            calibration_balanced_accuracy_mean=("calibration_balanced_accuracy", "mean"),
            calibration_accuracy_mean=("calibration_accuracy", "mean"),
            calibration_f1_mean=("calibration_f1", "mean"),
        )
        .reset_index()
    )


def select_best(summary_df: pd.DataFrame, scheme: str) -> pd.Series:
    sub = summary_df[summary_df["scheme"] == scheme].copy()
    sub["roc_auc_sort"] = sub["roc_auc_mean"].fillna(-1.0)
    sub = sub.sort_values(
        ["roc_auc_sort", "balanced_accuracy_mean", "average_precision_mean"],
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
    output_dir: Path,
    dataset: pd.DataFrame,
    label_col: str,
    feature_sets: dict[str, list[str]],
    best: pd.Series,
    artifact_name: str,
    threshold_row: pd.Series | None,
    metadata: dict,
) -> dict:
    feature_cols = select_train_only_dynamic_features(
        dataset,
        feature_sets[best["feature_set"]],
        metadata,
    )
    X = dataset[feature_cols].to_numpy(dtype=float)
    y = dataset[label_col].to_numpy()
    threshold_row = calibrate_threshold(
        X,
        y,
        dataset["cluster_id"].to_numpy(),
        best["model"],
    )
    model = build_model(best["model"], y)
    model.fit(X, y)
    dump(model, output_dir / f"{artifact_name}.joblib")
    importance_df = extract_linear_importance(model, feature_cols)
    if importance_df is not None:
        importance_df.to_csv(output_dir / f"{artifact_name}_feature_importance.tsv", sep="\t", index=False)
    payload = {
        "label_col": label_col,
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
    payload["recommended_threshold"] = {
        "threshold": float(threshold_row["threshold"]),
        "balanced_accuracy": float(threshold_row["balanced_accuracy"]),
        "accuracy": float(threshold_row["accuracy"]),
        "f1": float(threshold_row["f1"]),
    }
    (output_dir / f"{artifact_name}_metadata.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def run_stage(
    output_dir: Path,
    title: str,
    dataset: pd.DataFrame,
    label_col: str,
    feature_sets: dict[str, list[str]],
    folds: list[dict],
    report_notes: list[str],
    metadata: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_names = ["logreg", "xgboost", "mlp"]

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
    ).to_csv(output_dir / "split_summary.tsv", sep="\t", index=False)

    fold_df, pred_df = evaluate(dataset, label_col, feature_sets, folds, model_names, metadata)
    summary_df = summarize_results(fold_df)
    threshold_df = summarize_thresholds(fold_df)

    fold_df.to_csv(output_dir / "fold_metrics.tsv", sep="\t", index=False)
    pred_df.to_csv(output_dir / "fold_predictions.tsv", sep="\t", index=False)
    summary_df.to_csv(output_dir / "summary.tsv", sep="\t", index=False)
    threshold_df.to_csv(output_dir / "threshold_sweep.tsv", sep="\t", index=False)
    threshold_df.to_csv(output_dir / "threshold_recommendations.tsv", sep="\t", index=False)

    report_lines = [f"# {title}", "", f"Label column: `{label_col}`", ""]
    report_lines.extend(report_notes)
    report_lines += ["", "## Top Results", "", "| Scheme | Feature set | Model | ROC AUC | Bal Acc | AP |", "|---|---|---|---:|---:|---:|"]
    for row in summary_df.groupby("scheme").head(5).itertuples(index=False):
        report_lines.append(
            f"| {row.scheme} | {row.feature_set} | {row.model} | "
            f"{row.roc_auc_mean:.3f} | {row.balanced_accuracy_mean:.3f} | {row.average_precision_mean:.3f} |"
        )

    schemes = summary_df["scheme"].unique().tolist()
    for scheme in schemes:
        best = select_best(summary_df, scheme)
        payload = refit_selected_model(
            output_dir,
            dataset,
            label_col,
            feature_sets,
            best,
            f"best_{scheme}_model",
            None,
            metadata,
        )
        report_lines += [
            "",
            f"## Selected Model: `{scheme}`",
            "",
            f"- Model: `{payload['model']}` on `{payload['feature_set']}`",
            f"- ROC AUC mean: `{payload['metrics']['roc_auc_mean']:.3f}`",
            f"- Balanced accuracy mean: `{payload['metrics']['balanced_accuracy_mean']:.3f}`",
            f"- Recommended threshold: `{payload['recommended_threshold']['threshold']:.2f}`",
        ]

    (output_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    dataset, metadata = load_inputs()
    stage1_features, stage2_features, stage3_features = build_feature_sets(metadata)

    stage1_folds = build_cluster_folds(dataset, "label_escape", "cluster_5fold") + build_group_pair_folds(dataset)
    run_stage(
        STAGE1_DIR,
        "Stage 1 Escape Model Results",
        dataset,
        "label_escape",
        stage1_features,
        stage1_folds,
        [
            "Evaluation schemes:",
            "- `cluster_5fold`: cluster-aware split using genome similarity clusters",
            "- `group_pair_holdout`: one wild group plus one escape group held out together",
            "",
            "Leakage guard:",
            "- `C2/C3` and noncoding mutation-token features are selected inside each training fold only",
        ],
        metadata,
    )

    escape_dataset = dataset[dataset["label_escape"] == 1].copy().reset_index(drop=True)
    stage2_folds = build_cluster_folds(escape_dataset, "label_subtype_kg3", "escape_cluster_5fold")
    run_stage(
        STAGE2_DIR,
        "Stage 2 KG3 Subtype Model Results",
        escape_dataset,
        "label_subtype_kg3",
        stage2_features,
        stage2_folds,
        [
            "Evaluation scheme:",
            "- `escape_cluster_5fold`: cluster-aware CV within escape isolates only",
            "",
            "Note:",
            "- group-holdout by strain is not valid here because only `KG3` carries the positive subtype label",
            "- `C2/C3` and noncoding mutation-token features are selected inside each training fold only",
        ],
        metadata,
    )

    kg3_escape_dataset = dataset[dataset["group"].isin(["KG1", "KG2", "KG3"])].copy().reset_index(drop=True)
    kg3_escape_dataset["label_kg3_escape"] = (kg3_escape_dataset["group"] == "KG3").astype(int)
    stage3_folds = build_cluster_folds(kg3_escape_dataset, "label_kg3_escape", "kg3_escape_cluster_5fold")
    run_stage(
        STAGE3_DIR,
        "Stage 3 KG3-vs-Wild Escape Model Results",
        kg3_escape_dataset,
        "label_kg3_escape",
        stage3_features,
        stage3_folds,
        [
            "Evaluation scheme:",
            "- `kg3_escape_cluster_5fold`: cluster-aware CV within `KG1`, `KG2`, and `KG3` only",
            "",
            "Purpose:",
            "- estimate whether a dedicated `KG3` detector is feasible even though the global stage-1 model still misses `KG3`",
            "",
            "Leakage guard:",
            "- `C2/C3` and noncoding mutation-token features are selected inside each training fold only",
        ],
        metadata,
    )

    print(f"Wrote stage 1 results to {STAGE1_DIR}")
    print(f"Wrote stage 2 results to {STAGE2_DIR}")
    print(f"Wrote stage 3 results to {STAGE3_DIR}")


if __name__ == "__main__":
    main()
