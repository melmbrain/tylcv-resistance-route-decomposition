#!/usr/bin/env python3
"""
Run a direct Korean-only 3-class benchmark and compare it against the
current hierarchical route-calling framework under matched outer folds.

Classes:
- wild_like      : KG1, KG2
- KG3_like       : KG3
- KG46_REC_like  : KG4, KG5, KG6, REC
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "direct_korean_3class_benchmark_2026-03-30"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_escape_subtype_models as mech  # noqa: E402

ROUTE_LABELS = ["wild_like", "KG3_like", "KG46_REC_like"]
KEEP_GROUPS = ["KG1", "KG2", "KG3", "KG4", "KG5", "KG6", "REC"]
DIRECT_MODEL_ORDER = ["logreg_multinomial", "extra_trees_shallow", "xgboost_multiclass"]


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def dedupe(cols: list[str]) -> list[str]:
    return list(dict.fromkeys(cols))


def route_from_group(group: str) -> str:
    if group in {"KG1", "KG2"}:
        return "wild_like"
    if group == "KG3":
        return "KG3_like"
    return "KG46_REC_like"


def load_korean_dataset() -> tuple[pd.DataFrame, dict, dict[str, list[str]]]:
    dataset, metadata = mech.load_inputs()
    dataset = dataset[dataset["group"].isin(KEEP_GROUPS)].copy().reset_index(drop=True)
    dataset["route3_label"] = dataset["group"].map(route_from_group)
    stage1_sets, _stage2_sets, stage3_sets = mech.build_feature_sets(metadata)
    route_hybrid = dedupe(stage1_sets["current_compact_reference"] + stage3_sets["kg3_route"])
    feature_sets = {
        "direct_stage1_compact": stage1_sets["current_compact_reference"],
        "direct_kg3_route": stage3_sets["kg3_route"],
        "direct_route_hybrid": route_hybrid,
    }
    return dataset, metadata, feature_sets


def build_outer_folds(dataset: pd.DataFrame) -> list[dict]:
    X = np.arange(len(dataset))
    y = dataset["route3_label"].to_numpy()
    groups = dataset["cluster_id"].to_numpy()
    if mech.StratifiedGroupKFold is not None:
        splitter = mech.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=mech.RANDOM_STATE)
        splits = list(splitter.split(X, y, groups))
    else:
        splitter = mech.GroupKFold(n_splits=5)
        splits = list(splitter.split(X, y, groups))
    folds = []
    for idx, (train_idx, test_idx) in enumerate(splits, 1):
        folds.append(
            {
                "scheme": "korean_route3_cluster_5fold",
                "fold_name": f"korean_route3_cluster_5fold_{idx}",
                "train_idx": train_idx,
                "test_idx": test_idx,
                "test_groups": ",".join(sorted(dataset.iloc[test_idx]["group"].unique())),
            }
        )
    return folds


def build_direct_model(model_name: str, y_train: np.ndarray):
    classes, counts = np.unique(y_train, return_counts=True)
    class_weight = {int(cls): len(y_train) / (len(classes) * int(count)) for cls, count in zip(classes, counts)}
    if model_name == "logreg_multinomial":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        solver="lbfgs",
                        class_weight=class_weight,
                        max_iter=8000,
                        random_state=mech.RANDOM_STATE,
                    ),
                ),
            ]
        )
    if model_name == "extra_trees_shallow":
        return ExtraTreesClassifier(
            n_estimators=800,
            max_depth=4,
            min_samples_leaf=3,
            class_weight=class_weight,
            random_state=mech.RANDOM_STATE,
            n_jobs=4,
        )
    if model_name == "xgboost_multiclass":
        return XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            min_child_weight=1,
            random_state=mech.RANDOM_STATE,
            objective="multi:softprob",
            eval_metric="mlogloss",
            num_class=3,
            n_jobs=4,
        )
    raise ValueError(model_name)


def safe_multiclass_roc_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    try:
        return roc_auc_score(y_true, prob, multi_class="ovr", average="macro")
    except ValueError:
        return float("nan")


def safe_multiclass_log_loss(y_true: np.ndarray, prob: np.ndarray, labels: list[int]) -> float:
    try:
        return log_loss(y_true, prob, labels=labels)
    except ValueError:
        return float("nan")


def compute_multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, prob: np.ndarray, labels: list[int]) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "macro_roc_auc_ovr": safe_multiclass_roc_auc(y_true, prob),
        "multiclass_log_loss": safe_multiclass_log_loss(y_true, prob, labels=labels),
    }


def evaluate_direct_models(dataset: pd.DataFrame, metadata: dict, feature_sets: dict[str, list[str]], folds: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    encoder = LabelEncoder()
    encoder.fit(ROUTE_LABELS)
    y_all = encoder.transform(dataset["route3_label"])
    wild_idx = encoder.transform(["wild_like"])[0]
    kg3_idx = encoder.transform(["KG3_like"])[0]
    kg46_idx = encoder.transform(["KG46_REC_like"])[0]

    metric_rows = []
    pred_rows = []
    for feature_set_name, feature_cols in feature_sets.items():
        for fold in folds:
            train_idx = np.array(fold["train_idx"], dtype=int)
            test_idx = np.array(fold["test_idx"], dtype=int)
            fold_feature_cols = mech.select_train_only_dynamic_features(dataset.iloc[train_idx], feature_cols, metadata)
            X = dataset[fold_feature_cols].to_numpy(dtype=float)
            y_train = y_all[train_idx]
            y_test = y_all[test_idx]
            for model_name in DIRECT_MODEL_ORDER:
                model = build_direct_model(model_name, y_train)
                model.fit(X[train_idx], y_train)
                prob = model.predict_proba(X[test_idx])
                pred = model.predict(X[test_idx])
                metrics = compute_multiclass_metrics(y_test, pred, prob, labels=list(range(len(encoder.classes_))))
                metric_rows.append(
                    {
                        "scheme": fold["scheme"],
                        "fold_name": fold["fold_name"],
                        "system": "direct_multiclass",
                        "feature_set": feature_set_name,
                        "model": model_name,
                        "n_features": len(fold_feature_cols),
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                        **metrics,
                    }
                )
                for offset, row_idx in enumerate(test_idx):
                    row = dataset.iloc[row_idx]
                    pred_rows.append(
                        {
                            "scheme": fold["scheme"],
                            "fold_name": fold["fold_name"],
                            "system": "direct_multiclass",
                            "feature_set": feature_set_name,
                            "model": model_name,
                            "group": row["group"],
                            "record_id": row["record_id"],
                            "true_route3": row["route3_label"],
                            "pred_route3": encoder.inverse_transform([int(pred[offset])])[0],
                            "prob_wild_like": float(prob[offset, wild_idx]),
                            "prob_KG3_like": float(prob[offset, kg3_idx]),
                            "prob_KG46_REC_like": float(prob[offset, kg46_idx]),
                        }
                    )
    return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows)


def train_hierarchical_fold_models(dataset: pd.DataFrame, metadata: dict, train_idx: np.ndarray) -> dict:
    train_df = dataset.iloc[train_idx].copy()
    stage1_sets, stage2_sets, stage3_sets = mech.build_feature_sets(metadata)

    stage1_feature_cols = mech.select_train_only_dynamic_features(train_df, stage1_sets["current_compact_reference"], metadata)
    X_stage1 = dataset[stage1_feature_cols].to_numpy(dtype=float)
    y_stage1 = dataset["label_escape"].to_numpy()
    threshold_stage1 = mech.calibrate_threshold(X_stage1[train_idx], y_stage1[train_idx], dataset.iloc[train_idx]["cluster_id"].to_numpy(), "logreg")
    stage1_model = mech.build_model("logreg", y_stage1[train_idx])
    stage1_model.fit(X_stage1[train_idx], y_stage1[train_idx])

    escape_train_mask = train_df["label_escape"] == 1
    stage2_train_df = train_df[escape_train_mask].copy()
    stage2_feature_cols = mech.select_train_only_dynamic_features(stage2_train_df, stage2_sets["c2_noncoding"], metadata)
    X_stage2 = dataset[stage2_feature_cols].to_numpy(dtype=float)
    y_stage2 = dataset["label_subtype_kg3"].to_numpy()
    stage2_train_idx = train_idx[escape_train_mask.to_numpy()]
    stage2_model = mech.build_model("xgboost", y_stage2[stage2_train_idx])
    stage2_model.fit(X_stage2[stage2_train_idx], y_stage2[stage2_train_idx])

    kg3_train_mask = train_df["group"].isin(["KG1", "KG2", "KG3"])
    stage3_train_df = train_df[kg3_train_mask].copy()
    stage3_feature_cols = mech.select_train_only_dynamic_features(stage3_train_df, stage3_sets["kg3_route"], metadata)
    X_stage3 = dataset[stage3_feature_cols].to_numpy(dtype=float)
    stage3_train_idx = train_idx[kg3_train_mask.to_numpy()]
    y_stage3 = (dataset["group"] == "KG3").astype(int).to_numpy()
    threshold_stage3 = mech.calibrate_threshold(X_stage3[stage3_train_idx], y_stage3[stage3_train_idx], dataset.iloc[stage3_train_idx]["cluster_id"].to_numpy(), "logreg")
    stage3_model = mech.build_model("logreg", y_stage3[stage3_train_idx])
    stage3_model.fit(X_stage3[stage3_train_idx], y_stage3[stage3_train_idx])

    return {
        "stage1_model": stage1_model,
        "stage1_feature_cols": stage1_feature_cols,
        "stage1_threshold": float(threshold_stage1["threshold"]),
        "stage2_model": stage2_model,
        "stage2_feature_cols": stage2_feature_cols,
        "stage3_model": stage3_model,
        "stage3_feature_cols": stage3_feature_cols,
        "stage3_threshold": float(threshold_stage3["threshold"]),
    }


def score_hierarchical_fold(dataset: pd.DataFrame, test_idx: np.ndarray, bundle: dict) -> pd.DataFrame:
    rows = dataset.iloc[test_idx].copy()
    X1 = rows[bundle["stage1_feature_cols"]].to_numpy(dtype=float)
    X2 = rows[bundle["stage2_feature_cols"]].to_numpy(dtype=float)
    X3 = rows[bundle["stage3_feature_cols"]].to_numpy(dtype=float)

    p1 = bundle["stage1_model"].predict_proba(X1)[:, 1]
    p2 = bundle["stage2_model"].predict_proba(X2)[:, 1]
    p3 = bundle["stage3_model"].predict_proba(X3)[:, 1]

    pred_stage1 = (p1 >= bundle["stage1_threshold"]).astype(int)
    pred_stage3 = (p3 >= bundle["stage3_threshold"]).astype(int)
    pred_escape_any = ((pred_stage1 == 1) | (pred_stage3 == 1)).astype(int)

    route_preference = np.where(p2 >= 0.5, "KG3_like", "KG46_REC_like")
    route_call = np.where(
        pred_escape_any == 0,
        "wild_like",
        np.where(
            p2 >= 0.80,
            "KG3_like",
            np.where((p2 <= 0.20) & (p1 >= 0.80), "KG46_REC_like", "escape_unresolved"),
        ),
    )
    forced_route3 = np.where(pred_escape_any == 0, "wild_like", route_preference)

    out = rows[["group", "record_id", "route3_label"]].copy()
    out["prob_escape_general"] = p1
    out["prob_subtype_kg3_like"] = p2
    out["prob_escape_kg3_route"] = p3
    out["pred_escape_any"] = pred_escape_any
    out["route_preference"] = route_preference
    out["forced_route3"] = forced_route3
    out["route_call"] = route_call
    out["route_subtype_margin_from_midpoint"] = np.abs(p2 - 0.5)
    out["stage1_threshold"] = bundle["stage1_threshold"]
    out["stage3_threshold"] = bundle["stage3_threshold"]
    return out


def evaluate_hierarchical_comparator(dataset: pd.DataFrame, metadata: dict, folds: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    encoder = LabelEncoder()
    encoder.fit(ROUTE_LABELS)
    metric_rows = []
    pred_rows = []
    for fold in folds:
        train_idx = np.array(fold["train_idx"], dtype=int)
        test_idx = np.array(fold["test_idx"], dtype=int)
        bundle = train_hierarchical_fold_models(dataset, metadata, train_idx)
        scored = score_hierarchical_fold(dataset, test_idx, bundle)

        y_true = encoder.transform(scored["route3_label"])
        y_pred_forced = encoder.transform(scored["forced_route3"])
        prob_lookup = {
            "wild_like": np.where(scored["pred_escape_any"] == 0, 1.0, 0.0),
            "KG3_like": np.where(scored["pred_escape_any"] == 1, scored["prob_subtype_kg3_like"], 0.0),
            "KG46_REC_like": np.where(scored["pred_escape_any"] == 1, 1.0 - scored["prob_subtype_kg3_like"], 0.0),
        }
        prob_forced = np.column_stack([prob_lookup[label] for label in encoder.classes_])
        metrics = compute_multiclass_metrics(y_true, y_pred_forced, prob_forced, labels=list(range(len(encoder.classes_))))
        coverage = float((scored["route_call"] != "escape_unresolved").mean())
        retained_mask = scored["route_call"] != "escape_unresolved"
        retained_accuracy = float("nan")
        retained_balanced_accuracy = float("nan")
        retained_macro_f1 = float("nan")
        if retained_mask.any():
            y_retained = encoder.transform(scored.loc[retained_mask, "route3_label"])
            pred_retained = encoder.transform(scored.loc[retained_mask, "route_call"])
            retained_accuracy = accuracy_score(y_retained, pred_retained)
            retained_balanced_accuracy = balanced_accuracy_score(y_retained, pred_retained)
            retained_macro_f1 = f1_score(y_retained, pred_retained, average="macro")

        metric_rows.append({
            "scheme": fold["scheme"],
            "fold_name": fold["fold_name"],
            "system": "hierarchical_forced3class",
            "feature_set": "stage1+stage2+stage3_locked",
            "model": "locked_route_framework",
            "n_features": np.nan,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            **metrics,
            "abstention_coverage": coverage,
            "retained_accuracy": retained_accuracy,
            "retained_balanced_accuracy": retained_balanced_accuracy,
            "retained_macro_f1": retained_macro_f1,
        })

        for _, row in scored.iterrows():
            pred_rows.append({
                "scheme": fold["scheme"],
                "fold_name": fold["fold_name"],
                "system": "hierarchical_forced3class",
                "feature_set": "stage1+stage2+stage3_locked",
                "model": "locked_route_framework",
                "group": row["group"],
                "record_id": row["record_id"],
                "true_route3": row["route3_label"],
                "pred_route3": row["forced_route3"],
                "route_call": row["route_call"],
                "prob_wild_like": float(1.0 if row["pred_escape_any"] == 0 else 0.0),
                "prob_KG3_like": float(row["prob_subtype_kg3_like"] if row["pred_escape_any"] == 1 else 0.0),
                "prob_KG46_REC_like": float((1.0 - row["prob_subtype_kg3_like"]) if row["pred_escape_any"] == 1 else 0.0),
                "prob_escape_general": float(row["prob_escape_general"]),
                "prob_subtype_kg3_like": float(row["prob_subtype_kg3_like"]),
                "prob_escape_kg3_route": float(row["prob_escape_kg3_route"]),
                "route_subtype_margin_from_midpoint": float(row["route_subtype_margin_from_midpoint"]),
            })
    return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows)


def summarize(metric_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        metric_df.groupby(["system", "feature_set", "model"])
        .agg(
            n_folds=("fold_name", "count"),
            accuracy_mean=("accuracy", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_roc_auc_ovr_mean=("macro_roc_auc_ovr", "mean"),
            multiclass_log_loss_mean=("multiclass_log_loss", "mean"),
            abstention_coverage_mean=("abstention_coverage", "mean"),
            retained_accuracy_mean=("retained_accuracy", "mean"),
            retained_balanced_accuracy_mean=("retained_balanced_accuracy", "mean"),
            retained_macro_f1_mean=("retained_macro_f1", "mean"),
            n_features=("n_features", "first"),
        )
        .reset_index()
    )
    return summary.sort_values(["balanced_accuracy_mean", "macro_f1_mean", "accuracy_mean"], ascending=[False, False, False])


def build_confusion(pred_df: pd.DataFrame, system: str, feature_set: str | None = None, model: str | None = None, pred_col: str = "pred_route3") -> pd.DataFrame:
    sub = pred_df[pred_df["system"] == system].copy()
    if feature_set is not None:
        sub = sub[sub["feature_set"] == feature_set]
    if model is not None:
        sub = sub[sub["model"] == model]
    return pd.crosstab(sub["true_route3"], sub[pred_col], dropna=False).reset_index()


def choose_best_direct(summary_df: pd.DataFrame) -> pd.Series:
    sub = summary_df[summary_df["system"] == "direct_multiclass"].copy()
    sub = sub.sort_values(["balanced_accuracy_mean", "macro_f1_mean", "accuracy_mean"], ascending=[False, False, False])
    return sub.iloc[0]


def main() -> None:
    ensure_dirs()
    dataset, metadata, feature_sets = load_korean_dataset()
    folds = build_outer_folds(dataset)

    direct_metric_df, direct_pred_df = evaluate_direct_models(dataset, metadata, feature_sets, folds)
    hierarchical_metric_df, hierarchical_pred_df = evaluate_hierarchical_comparator(dataset, metadata, folds)

    metric_df = pd.concat([direct_metric_df, hierarchical_metric_df], ignore_index=True)
    pred_df = pd.concat([direct_pred_df, hierarchical_pred_df], ignore_index=True, sort=False)
    summary_df = summarize(metric_df)

    best_direct = choose_best_direct(summary_df)
    best_direct_confusion = build_confusion(pred_df, "direct_multiclass", feature_set=best_direct["feature_set"], model=best_direct["model"])
    hierarchical_confusion = build_confusion(pred_df, "hierarchical_forced3class", feature_set="stage1+stage2+stage3_locked", model="locked_route_framework")
    hierarchical_retained_confusion = build_confusion(pred_df[pred_df["route_call"] != "escape_unresolved"].copy(), "hierarchical_forced3class", feature_set="stage1+stage2+stage3_locked", model="locked_route_framework", pred_col="route_call")

    fold_path = OUTPUT_DIR / "fold_metrics.tsv"
    pred_path = OUTPUT_DIR / "fold_predictions.tsv"
    summary_path = OUTPUT_DIR / "summary.tsv"
    best_direct_path = OUTPUT_DIR / "best_direct_model_summary.tsv"
    direct_conf_path = OUTPUT_DIR / "best_direct_confusion.tsv"
    hier_conf_path = OUTPUT_DIR / "hierarchical_forced3class_confusion.tsv"
    hier_ret_conf_path = OUTPUT_DIR / "hierarchical_retained_confusion.tsv"

    metric_df.to_csv(fold_path, sep="\t", index=False)
    pred_df.to_csv(pred_path, sep="\t", index=False)
    summary_df.to_csv(summary_path, sep="\t", index=False)
    pd.DataFrame([best_direct]).to_csv(best_direct_path, sep="\t", index=False)
    best_direct_confusion.to_csv(direct_conf_path, sep="\t", index=False)
    hierarchical_confusion.to_csv(hier_conf_path, sep="\t", index=False)
    hierarchical_retained_confusion.to_csv(hier_ret_conf_path, sep="\t", index=False)

    hier_summary = summary_df[summary_df["system"] == "hierarchical_forced3class"].iloc[0]
    report_lines = [
        "# Direct Korean 3-Class Benchmark",
        "",
        f"- Isolates: `{len(dataset)}`",
        f"- Route counts: `{dataset['route3_label'].value_counts().to_dict()}`",
        f"- Outer folds: `{len(folds)}` cluster-stratified folds",
        "",
        "## Best Direct Model",
        "",
        f"- Feature set: `{best_direct['feature_set']}`",
        f"- Model: `{best_direct['model']}`",
        f"- balanced_accuracy_mean: `{best_direct['balanced_accuracy_mean']:.4f}`",
        f"- macro_f1_mean: `{best_direct['macro_f1_mean']:.4f}`",
        f"- accuracy_mean: `{best_direct['accuracy_mean']:.4f}`",
        "",
        "## Hierarchical Comparator",
        "",
        f"- balanced_accuracy_mean: `{hier_summary['balanced_accuracy_mean']:.4f}`",
        f"- macro_f1_mean: `{hier_summary['macro_f1_mean']:.4f}`",
        f"- accuracy_mean: `{hier_summary['accuracy_mean']:.4f}`",
        f"- abstention_coverage_mean: `{hier_summary['abstention_coverage_mean']:.4f}`",
        f"- retained_accuracy_mean: `{hier_summary['retained_accuracy_mean']:.4f}`",
        "",
        "## Output Files",
        "",
        f"- summary: `{summary_path.relative_to(PROJECT_ROOT)}`",
        f"- fold metrics: `{fold_path.relative_to(PROJECT_ROOT)}`",
        f"- fold predictions: `{pred_path.relative_to(PROJECT_ROOT)}`",
        f"- best direct confusion: `{direct_conf_path.relative_to(PROJECT_ROOT)}`",
        f"- hierarchical confusion: `{hier_conf_path.relative_to(PROJECT_ROOT)}`",
        f"- hierarchical retained confusion: `{hier_ret_conf_path.relative_to(PROJECT_ROOT)}`",
    ]
    (OUTPUT_DIR / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
