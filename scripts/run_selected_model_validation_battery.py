#!/usr/bin/env python3
"""
Validation battery for selected sequence-side models.

Uses out-of-fold predictions and fold-level family importance from the selected-model
deep analysis to quantify:
- pooled OOF performance
- bootstrap confidence intervals
- threshold robustness
- permutation sanity checks on pooled OOF scores
- family-rank stability across folds
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "selected_model_deep_analysis_2026-03-29"
OUTPUT_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "selected_model_validation_battery_2026-03-29"
RANDOM_STATE = 42
N_BOOT = 1000
N_PERM = 500

TASK_MODELS = {
    "stage1_group_pair_compact": ["logreg_l2_c1", "extra_trees_shallow"],
    "stage3_kg3_vs_wild_route": ["logreg_l2_c1", "extra_trees_shallow"],
}


def ensure_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_roc_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, prob))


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
    return float(ece), float(mce)


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    ece, mce = expected_calibration_error(y_true, prob)
    return {
        "roc_auc": safe_roc_auc(y_true, prob),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, prob)),
        "ece": ece,
        "mce": mce,
    }


def bootstrap_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    n = len(y_true)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        sample_y = y_true[idx]
        sample_p = prob[idx]
        if len(np.unique(sample_y)) < 2:
            continue
        rows.append(compute_metrics(sample_y, sample_p, threshold))
    return pd.DataFrame(rows)


def summarize_bootstrap(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ["roc_auc", "balanced_accuracy", "accuracy", "f1", "brier", "ece", "mce"]:
        vals = df[metric].dropna().to_numpy()
        rows.append(
            {
                "metric": metric,
                "mean": float(np.mean(vals)),
                "ci_lower": float(np.quantile(vals, 0.025)),
                "ci_upper": float(np.quantile(vals, 0.975)),
                "n_boot_valid": int(len(vals)),
            }
        )
    return pd.DataFrame(rows)


def threshold_sweep(y_true: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
    rows = []
    for threshold in np.linspace(0.05, 0.95, 37):
        metrics = compute_metrics(y_true, prob, float(threshold))
        rows.append({"threshold": float(threshold), **metrics})
    df = pd.DataFrame(rows)
    best_bal = float(df["balanced_accuracy"].max())
    df["within_0.01_balacc_of_best"] = (df["balanced_accuracy"] >= best_bal - 0.01).astype(int)
    return df


def permutation_test(y_true: np.ndarray, prob: np.ndarray, threshold: float, rng: np.random.Generator) -> pd.DataFrame:
    observed = compute_metrics(y_true, prob, threshold)
    null_rows = []
    for _ in range(N_PERM):
        perm_y = rng.permutation(y_true)
        null_rows.append(compute_metrics(perm_y, prob, threshold))
    null_df = pd.DataFrame(null_rows)
    rows = []
    for metric in ["roc_auc", "balanced_accuracy", "accuracy", "f1"]:
        obs = observed[metric]
        null = null_df[metric].to_numpy()
        p_value = float((1 + np.sum(null >= obs)) / (len(null) + 1))
        rows.append(
            {
                "metric": metric,
                "observed": float(obs),
                "null_mean": float(np.mean(null)),
                "null_std": float(np.std(null)),
                "p_value": p_value,
                "n_permutations": int(len(null)),
            }
        )
    return pd.DataFrame(rows)


def groupwise_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (group, y_true), sub in df.groupby(["group", "y_true"], sort=True):
        metrics = compute_metrics(sub["y_true"].to_numpy(), sub["prob"].to_numpy(), float(sub["threshold"].iloc[0]))
        rows.append(
            {
                "group": group,
                "y_true": int(y_true),
                "n": int(len(sub)),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def family_rank_stability(task: str, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(INPUT_DIR / task / "family_permutation_importance.tsv", sep="\t")
    sub = df[df["model"] == model].copy()
    sub["rank_in_fold"] = sub.groupby("fold_name")["delta_roc_auc_mean"].rank(method="min", ascending=False)
    stability = (
        sub.groupby("family")
        .agg(
            n_folds=("fold_name", "nunique"),
            top1_count=("rank_in_fold", lambda s: int(np.sum(np.array(s) <= 1))),
            top3_count=("rank_in_fold", lambda s: int(np.sum(np.array(s) <= 3))),
            mean_rank=("rank_in_fold", "mean"),
            delta_roc_auc_mean=("delta_roc_auc_mean", "mean"),
            delta_balanced_accuracy_mean=("delta_balanced_accuracy_mean", "mean"),
        )
        .reset_index()
        .sort_values(["top3_count", "delta_roc_auc_mean", "mean_rank"], ascending=[False, False, True])
    )
    fold_top = (
        sub.sort_values(["fold_name", "delta_roc_auc_mean"], ascending=[True, False])
        .groupby("fold_name")
        .head(5)
        .reset_index(drop=True)
    )
    return stability, fold_top


def write_task_report(task: str, task_rows: list[str]) -> None:
    (OUTPUT_DIR / task / "report.md").write_text("\n".join(task_rows) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dir()
    summary_rows = []
    for task, models in TASK_MODELS.items():
        task_dir = OUTPUT_DIR / task
        task_dir.mkdir(parents=True, exist_ok=True)
        pred_df = pd.read_csv(INPUT_DIR / task / "fold_predictions.tsv", sep="\t")
        report_lines = [f"# Validation Battery: {task}", "", f"Date: 2026-03-29", ""]

        for model in models:
            sub = pred_df[pred_df["model"] == model].copy()
            y_true = sub["y_true"].to_numpy(dtype=int)
            prob = sub["prob"].to_numpy(dtype=float)
            threshold = float(sub["threshold"].median())
            rng = np.random.default_rng(RANDOM_STATE + abs(hash((task, model))) % 100000)

            pooled = pd.DataFrame([{"metric": k, "value": v} for k, v in compute_metrics(y_true, prob, threshold).items()])
            pooled.to_csv(task_dir / f"{model}_pooled_metrics.tsv", sep="\t", index=False)

            boot_df = bootstrap_metrics(y_true, prob, threshold, rng)
            boot_df.to_csv(task_dir / f"{model}_bootstrap_samples.tsv", sep="\t", index=False)
            boot_summary = summarize_bootstrap(boot_df)
            boot_summary.to_csv(task_dir / f"{model}_bootstrap_summary.tsv", sep="\t", index=False)

            sweep_df = threshold_sweep(y_true, prob)
            sweep_df.to_csv(task_dir / f"{model}_threshold_sweep.tsv", sep="\t", index=False)

            perm_df = permutation_test(y_true, prob, threshold, rng)
            perm_df.to_csv(task_dir / f"{model}_permutation_summary.tsv", sep="\t", index=False)

            group_df = groupwise_summary(sub)
            group_df.to_csv(task_dir / f"{model}_groupwise_summary.tsv", sep="\t", index=False)

            family_stability_df, fold_top_df = family_rank_stability(task, model)
            family_stability_df.to_csv(task_dir / f"{model}_family_rank_stability.tsv", sep="\t", index=False)
            fold_top_df.to_csv(task_dir / f"{model}_family_top_by_fold.tsv", sep="\t", index=False)

            best_bal = float(sweep_df["balanced_accuracy"].max())
            robust_band = sweep_df[sweep_df["within_0.01_balacc_of_best"] == 1]["threshold"]
            band_text = (
                f"{robust_band.min():.2f}-{robust_band.max():.2f}" if not robust_band.empty else "n/a"
            )
            top_families = ", ".join(family_stability_df.head(3)["family"].tolist())

            report_lines.extend(
                [
                    f"## {model}",
                    "",
                    f"- pooled ROC AUC: `{float(pooled.loc[pooled['metric']=='roc_auc', 'value'].iloc[0]):.3f}`",
                    f"- pooled balanced accuracy: `{float(pooled.loc[pooled['metric']=='balanced_accuracy', 'value'].iloc[0]):.3f}`",
                    f"- pooled Brier: `{float(pooled.loc[pooled['metric']=='brier', 'value'].iloc[0]):.3f}`",
                    f"- pooled ECE: `{float(pooled.loc[pooled['metric']=='ece', 'value'].iloc[0]):.3f}`",
                    f"- threshold robustness band within 0.01 of best balanced accuracy: `{band_text}`",
                    f"- top stable families: `{top_families}`",
                    "",
                ]
            )

            for row in boot_summary.itertuples(index=False):
                summary_rows.append(
                    {
                        "task": task,
                        "model": model,
                        "section": "bootstrap_ci",
                        "metric": row.metric,
                        "mean": row.mean,
                        "ci_lower": row.ci_lower,
                        "ci_upper": row.ci_upper,
                    }
                )
            for row in perm_df.itertuples(index=False):
                summary_rows.append(
                    {
                        "task": task,
                        "model": model,
                        "section": "permutation_test",
                        "metric": row.metric,
                        "observed": row.observed,
                        "null_mean": row.null_mean,
                        "null_std": row.null_std,
                        "p_value": row.p_value,
                        "n_permutations": row.n_permutations,
                    }
                )

        write_task_report(task, report_lines)

    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "summary.tsv", sep="\t", index=False)

    top_lines = [
        "# Selected Model Validation Battery",
        "",
        "Date: 2026-03-29",
        "",
        "Purpose:",
        "",
        "- extend the selected-model deep analysis with an explicit validation ladder",
        "- quantify confidence intervals, threshold robustness, permutation sanity, and family-rank stability",
        "",
        "Per-task reports:",
        "",
        "- `stage1_group_pair_compact/report.md`",
        "- `stage3_kg3_vs_wild_route/report.md`",
    ]
    (OUTPUT_DIR / "report.md").write_text("\n".join(top_lines) + "\n", encoding="utf-8")
    print(f"[ok] wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
