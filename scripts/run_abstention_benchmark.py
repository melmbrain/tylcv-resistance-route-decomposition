#!/usr/bin/env python3
"""
Formal abstention benchmark for the locked hierarchical route caller.

This script consumes the fold-level hierarchical predictions from the direct
Korean 3-class benchmark and compares several abstention policies.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "direct_korean_3class_benchmark_2026-03-30" / "fold_predictions.tsv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2" / "abstention_benchmark_2026-03-30"


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_hierarchical_predictions() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH, sep="\t")
    return df[df["system"] == "hierarchical_forced3class"].copy().reset_index(drop=True)


def apply_policy(df: pd.DataFrame, policy_name: str) -> pd.DataFrame:
    out = df.copy()
    pred_escape_any = (out["prob_wild_like"] < 0.5).astype(int)
    route_preference = np.where(out["prob_KG3_like"] >= out["prob_KG46_REC_like"], "KG3_like", "KG46_REC_like")
    escape_evidence = out[["prob_escape_general", "prob_escape_kg3_route"]].max(axis=1)
    margin = out["route_subtype_margin_from_midpoint"]

    if policy_name == "forced_3class_no_abstain":
        out["policy_route_call"] = np.where(pred_escape_any == 0, "wild_like", route_preference)
        return out

    if policy_name == "current_locked_policy":
        out["policy_route_call"] = out["route_call"]
        return out

    if policy_name == "abstain_only_margin020_escape070":
        out["policy_route_call"] = out["route_call"]
        demote_mask = (
            out["policy_route_call"].isin(["KG3_like", "KG46_REC_like"])
            & (pred_escape_any == 1)
            & ((margin < 0.20) | (escape_evidence < 0.70))
        )
        out.loc[demote_mask, "policy_route_call"] = "escape_unresolved"
        return out

    policy_grid = {
        "margin_only_0.20": {"margin_min": 0.20, "escape_evidence_min": None},
        "margin_only_0.25": {"margin_min": 0.25, "escape_evidence_min": None},
        "margin_only_0.30": {"margin_min": 0.30, "escape_evidence_min": None},
        "margin020_escape070": {"margin_min": 0.20, "escape_evidence_min": 0.70},
        "margin025_escape080": {"margin_min": 0.25, "escape_evidence_min": 0.80},
        "margin030_escape080": {"margin_min": 0.30, "escape_evidence_min": 0.80},
    }
    if policy_name not in policy_grid:
        raise ValueError(policy_name)

    spec = policy_grid[policy_name]
    unresolved_mask = (pred_escape_any == 1) & (margin < spec["margin_min"])
    if spec["escape_evidence_min"] is not None:
        unresolved_mask |= (pred_escape_any == 1) & (escape_evidence < spec["escape_evidence_min"])
    out["policy_route_call"] = np.where(
        pred_escape_any == 0,
        "wild_like",
        np.where(unresolved_mask, "escape_unresolved", route_preference),
    )
    return out


def summarize_policy(df: pd.DataFrame, policy_name: str) -> dict:
    scored = apply_policy(df, policy_name)
    retained = scored[scored["policy_route_call"] != "escape_unresolved"].copy()
    coverage = len(retained) / len(scored)

    summary = {
        "policy": policy_name,
        "n_total": len(scored),
        "n_retained": len(retained),
        "coverage": coverage,
        "unresolved_fraction": 1.0 - coverage,
        "overall_accuracy_treating_unresolved_as_wrong": accuracy_score(
            scored["true_route3"],
            np.where(scored["policy_route_call"] == "escape_unresolved", "__wrong__", scored["policy_route_call"]),
        ),
    }

    if retained.empty:
        summary.update(
            {
                "retained_accuracy": float("nan"),
                "retained_balanced_accuracy": float("nan"),
                "retained_macro_f1": float("nan"),
            }
        )
        return summary

    summary.update(
        {
            "retained_accuracy": accuracy_score(retained["true_route3"], retained["policy_route_call"]),
            "retained_balanced_accuracy": balanced_accuracy_score(retained["true_route3"], retained["policy_route_call"]),
            "retained_macro_f1": f1_score(retained["true_route3"], retained["policy_route_call"], average="macro"),
        }
    )
    return summary


def main() -> None:
    ensure_dirs()
    df = load_hierarchical_predictions()
    policies = [
        "forced_3class_no_abstain",
        "current_locked_policy",
        "abstain_only_margin020_escape070",
        "margin_only_0.20",
        "margin_only_0.25",
        "margin_only_0.30",
        "margin020_escape070",
        "margin025_escape080",
        "margin030_escape080",
    ]

    summary_rows = []
    all_rows = []
    for policy_name in policies:
        scored = apply_policy(df, policy_name)
        summary_rows.append(summarize_policy(df, policy_name))
        scored["policy"] = policy_name
        all_rows.append(scored)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["retained_balanced_accuracy", "coverage", "retained_macro_f1"],
        ascending=[False, False, False],
        na_position="last",
    )
    detailed_df = pd.concat(all_rows, ignore_index=True)

    by_fold = (
        detailed_df.groupby(["policy", "fold_name"])
        .apply(
            lambda sub: pd.Series(
                {
                    "coverage": (sub["policy_route_call"] != "escape_unresolved").mean(),
                    "retained_accuracy": accuracy_score(
                        sub.loc[sub["policy_route_call"] != "escape_unresolved", "true_route3"],
                        sub.loc[sub["policy_route_call"] != "escape_unresolved", "policy_route_call"],
                    )
                    if (sub["policy_route_call"] != "escape_unresolved").any()
                    else float("nan"),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )

    best_policy = summary_df.iloc[0]
    best_df = detailed_df[detailed_df["policy"] == best_policy["policy"]].copy()
    retained_conf = pd.crosstab(
        best_df.loc[best_df["policy_route_call"] != "escape_unresolved", "true_route3"],
        best_df.loc[best_df["policy_route_call"] != "escape_unresolved", "policy_route_call"],
        dropna=False,
    ).reset_index()

    summary_path = OUTPUT_DIR / "policy_summary.tsv"
    detailed_path = OUTPUT_DIR / "policy_detailed_predictions.tsv"
    by_fold_path = OUTPUT_DIR / "policy_by_fold.tsv"
    retained_conf_path = OUTPUT_DIR / "best_policy_retained_confusion.tsv"

    summary_df.to_csv(summary_path, sep="\t", index=False)
    detailed_df.to_csv(detailed_path, sep="\t", index=False)
    by_fold.to_csv(by_fold_path, sep="\t", index=False)
    retained_conf.to_csv(retained_conf_path, sep="\t", index=False)
    (OUTPUT_DIR / "policy_summary.json").write_text(json.dumps(summary_df.to_dict(orient="records"), indent=2), encoding="utf-8")

    report_lines = [
        "# Abstention Benchmark",
        "",
        f"- Input predictions: `{INPUT_PATH.relative_to(PROJECT_ROOT)}`",
        f"- Total Korean test rows across folds: `{len(df)}`",
        "",
        "## Best Policy",
        "",
        f"- policy: `{best_policy['policy']}`",
        f"- coverage: `{best_policy['coverage']:.4f}`",
        f"- retained_balanced_accuracy: `{best_policy['retained_balanced_accuracy']:.4f}`",
        f"- retained_macro_f1: `{best_policy['retained_macro_f1']:.4f}`",
        f"- overall_accuracy_treating_unresolved_as_wrong: `{best_policy['overall_accuracy_treating_unresolved_as_wrong']:.4f}`",
        "",
        "## Output Files",
        "",
        f"- summary: `{summary_path.relative_to(PROJECT_ROOT)}`",
        f"- detailed predictions: `{detailed_path.relative_to(PROJECT_ROOT)}`",
        f"- fold summary: `{by_fold_path.relative_to(PROJECT_ROOT)}`",
        f"- retained confusion: `{retained_conf_path.relative_to(PROJECT_ROOT)}`",
    ]
    (OUTPUT_DIR / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
