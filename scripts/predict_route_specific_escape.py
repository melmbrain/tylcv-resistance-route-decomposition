#!/usr/bin/env python3
"""
Run route-specific escape inference on processed isolates.

This combines:
- the global stage-1 escape model
- the dedicated KG3-vs-wild route model
- the escape-subtype model
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MECH_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2"
STAGE1_DIR = MECH_DIR / "stage1_escape_results"
STAGE2_DIR = MECH_DIR / "stage2_subtype_results"
STAGE3_DIR = MECH_DIR / "stage3_kg3_vs_wild_results"
AXIS_SCORE_PATH = PROJECT_ROOT / "results" / "kg_candidate_axis_scores" / "axis_scores.tsv"
AXIS_AUG_STAGE1_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2_axis_augmented" / "stage1_escape_results"
OUTPUT_DIR = MECH_DIR / "route_specific_inference"

KG3_CONFIDENT_SUBTYPE_THRESHOLD = 0.80
KG46_REC_CONFIDENT_SUBTYPE_THRESHOLD = 0.20
KG46_REC_CONFIDENT_GENERAL_THRESHOLD = 0.80
REVIEW_MARGIN_MIN = 0.20
REVIEW_ESCAPE_EVIDENCE_MIN = 0.70
ABSTENTION_POLICIES = (
    "locked_default",
    "review_margin020_escape070",
    "sensitivity_margin020_escape070",
    "abstain_only_margin020_escape070",
)
POLICY_ALIASES = {
    "sensitivity_margin020_escape070": "review_margin020_escape070",
}


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def canonicalize_policy(policy: str) -> str:
    return POLICY_ALIASES.get(policy, policy)


def load_dataset() -> pd.DataFrame:
    dataset = pd.read_csv(MECH_DIR / "mechanism_dataset.tsv", sep="\t")
    if AXIS_SCORE_PATH.exists():
        axis_df = pd.read_csv(AXIS_SCORE_PATH, sep="\t")
        axis_pivot = (
            axis_df[["group", "record_id", "axis_id", "primary_score"]]
            .pivot_table(index=["group", "record_id"], columns="axis_id", values="primary_score", aggfunc="first")
            .reset_index()
        )
        axis_cols = [col for col in axis_pivot.columns if col not in {"group", "record_id"}]
        axis_pivot = axis_pivot.rename(columns={col: f"axis_primary__{col}" for col in axis_cols})
        dataset = dataset.merge(axis_pivot, on=["group", "record_id"], how="left")
        aug_cols = [col for col in dataset.columns if col.startswith("axis_primary__")]
        if aug_cols:
            dataset[aug_cols] = dataset[aug_cols].fillna(0.0)
    return dataset


def load_artifact(model_dir: Path, stem: str) -> tuple[Pipeline, dict]:
    model = load(model_dir / f"{stem}.joblib")
    metadata = json.loads((model_dir / f"{stem}_metadata.json").read_text(encoding="utf-8"))
    return model, metadata


def select_rows(dataset: pd.DataFrame, *, group: str | None, record_id: str | None, score_all: bool) -> pd.DataFrame:
    if score_all:
        return dataset.copy()
    if group is None or record_id is None:
        raise SystemExit("Use --all or provide both --group and --record-id.")
    sub = dataset[(dataset["group"] == group) & (dataset["record_id"] == record_id)].copy()
    if sub.empty:
        raise SystemExit(f"Isolate not found: group={group} record_id={record_id}")
    return sub


def score_model(rows: pd.DataFrame, model: Pipeline, metadata: dict, prob_name: str) -> pd.DataFrame:
    feature_cols = metadata["feature_columns"]
    X = rows[feature_cols].to_numpy(dtype=float)
    probs = model.predict_proba(X)[:, 1]
    threshold = metadata["recommended_threshold"]["threshold"]
    out = rows[["group", "record_id", "phenotype", "label_escape"]].copy()
    out[prob_name] = probs
    out[f"{prob_name}_threshold"] = threshold
    out[f"{prob_name}_pred"] = (probs >= threshold).astype(int)
    return out


def compute_linear_contributions(model: Pipeline, X: np.ndarray, feature_cols: list[str]) -> pd.DataFrame | None:
    if not isinstance(model, Pipeline):
        return None
    scaler = model.named_steps.get("scale")
    clf = model.named_steps.get("clf")
    if scaler is None or clf is None or not hasattr(clf, "coef_"):
        return None
    x_scaled = scaler.transform(X)
    coef = clf.coef_.ravel()
    contrib = x_scaled[0] * coef
    return (
        pd.DataFrame({"feature": feature_cols, "contribution": contrib, "abs_contribution": np.abs(contrib)})
        .sort_values("abs_contribution", ascending=False)
        .reset_index(drop=True)
    )


def apply_review_mode_policy(merged: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    review_unresolved = (
        (merged["pred_escape_any"] == 1)
        & (
            (merged["route_subtype_margin_from_midpoint"] < REVIEW_MARGIN_MIN)
            | (merged["prob_escape_any"] < REVIEW_ESCAPE_EVIDENCE_MIN)
        )
    )
    route_call = np.where(
        merged["pred_escape_any"] == 0,
        "wild_like",
        np.where(review_unresolved, "escape_unresolved", merged["route_preference"]),
    )
    reliability_state = np.where(
        merged["pred_escape_any"] == 0,
        "not_escape",
        np.where(review_unresolved, "escape_unresolved", "in_framework_review_confident"),
    )
    assignment_reason = np.where(
        merged["pred_escape_any"] == 0,
        "not_escape",
        np.where(
            review_unresolved,
            "review_mode_low_margin_or_escape_evidence",
            np.where(
                merged["route_preference"] == "KG3_like",
                "review_mode_kg3_preference",
                "review_mode_kg46_rec_preference",
            ),
        ),
    )
    return route_call, reliability_state, assignment_reason


def apply_abstain_only_policy(merged: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    demote_to_unresolved = (
        merged["route_call_locked_default"].isin(["KG3_like", "KG46_REC_like"])
        & (
            (merged["route_subtype_margin_from_midpoint"] < REVIEW_MARGIN_MIN)
            | (merged["prob_escape_any"] < REVIEW_ESCAPE_EVIDENCE_MIN)
        )
    )
    route_call = np.where(
        merged["route_call_locked_default"] == "wild_like",
        "wild_like",
        np.where(
            merged["route_call_locked_default"] == "escape_unresolved",
            "escape_unresolved",
            np.where(demote_to_unresolved, "escape_unresolved", merged["route_call_locked_default"]),
        ),
    )
    reliability_state = np.where(
        route_call == "wild_like",
        "not_escape",
        np.where(
            route_call == "escape_unresolved",
            np.where(demote_to_unresolved, "review_abstained", "escape_unresolved"),
            "in_framework_review_confident",
        ),
    )
    assignment_reason = np.where(
        route_call == "wild_like",
        "not_escape",
        np.where(
            demote_to_unresolved,
            "abstain_only_overlay_low_margin_or_escape_evidence",
            np.where(
                merged["route_call_locked_default"] == "escape_unresolved",
                "abstain_only_overlay_kept_locked_unresolved",
                "abstain_only_overlay_kept_locked_route",
            ),
        ),
    )
    return route_call, reliability_state, assignment_reason, demote_to_unresolved.astype(int)


def combine_scores(
    rows: pd.DataFrame,
    stage1_scored: pd.DataFrame,
    stage2_scored: pd.DataFrame,
    stage3_scored: pd.DataFrame,
    axis_review_scored: pd.DataFrame | None = None,
    abstention_policy: str = "locked_default",
) -> pd.DataFrame:
    abstention_policy = canonicalize_policy(abstention_policy)
    merged = (
        rows[["group", "record_id", "phenotype", "label_escape"]]
        .merge(
            stage1_scored[["group", "record_id", "prob_escape_general", "prob_escape_general_threshold", "prob_escape_general_pred"]],
            on=["group", "record_id"],
            how="left",
        )
        .merge(
            stage2_scored[["group", "record_id", "prob_subtype_kg3_like", "prob_subtype_kg3_like_threshold", "prob_subtype_kg3_like_pred"]],
            on=["group", "record_id"],
            how="left",
        )
        .merge(
            stage3_scored[["group", "record_id", "prob_escape_kg3_route", "prob_escape_kg3_route_threshold", "prob_escape_kg3_route_pred"]],
            on=["group", "record_id"],
            how="left",
        )
    )
    if axis_review_scored is not None:
        merged = merged.merge(
            axis_review_scored[
                [
                    "group",
                    "record_id",
                    "prob_escape_axis_route_review",
                    "prob_escape_axis_route_review_threshold",
                    "prob_escape_axis_route_review_pred",
                ]
            ],
            on=["group", "record_id"],
            how="left",
        )
    merged["prob_escape_any"] = merged[["prob_escape_general", "prob_escape_kg3_route"]].max(axis=1)
    merged["pred_escape_any"] = (
        (merged["prob_escape_general_pred"] == 1) | (merged["prob_escape_kg3_route_pred"] == 1)
    ).astype(int)
    merged["legacy_route_preference"] = np.where(
        merged["prob_escape_kg3_route"] >= merged["prob_escape_general"],
        "KG3_like",
        "other_escape_like",
    )
    merged["legacy_route_call"] = np.where(
        merged["pred_escape_any"] == 0,
        "wild_like",
        np.where(
            merged["prob_subtype_kg3_like_pred"] == 1,
            "KG3_like",
            "other_escape_like",
        ),
    )

    merged["route_preference"] = np.where(
        merged["prob_subtype_kg3_like"] >= 0.5,
        "KG3_like",
        "KG46_REC_like",
    )
    merged["route_subtype_margin_from_midpoint"] = np.abs(merged["prob_subtype_kg3_like"] - 0.5)
    merged["kg3_route_confident"] = (
        (merged["pred_escape_any"] == 1)
        & (merged["prob_subtype_kg3_like"] >= KG3_CONFIDENT_SUBTYPE_THRESHOLD)
    ).astype(int)
    merged["kg46_rec_route_confident"] = (
        (merged["pred_escape_any"] == 1)
        & (merged["prob_subtype_kg3_like"] <= KG46_REC_CONFIDENT_SUBTYPE_THRESHOLD)
        & (merged["prob_escape_general"] >= KG46_REC_CONFIDENT_GENERAL_THRESHOLD)
    ).astype(int)
    merged["route_call_locked_default"] = np.where(
        merged["pred_escape_any"] == 0,
        "wild_like",
        np.where(
            merged["kg3_route_confident"] == 1,
            "KG3_like",
            np.where(
                merged["kg46_rec_route_confident"] == 1,
                "KG46_REC_like",
                "escape_unresolved",
            ),
        ),
    )
    merged["route_reliability_state_locked_default"] = np.where(
        merged["pred_escape_any"] == 0,
        "not_escape",
        np.where(
            merged["route_call_locked_default"] == "escape_unresolved",
            "escape_unresolved",
            "in_framework_confident",
        ),
    )
    merged["route_assignment_reason_locked_default"] = np.where(
        merged["pred_escape_any"] == 0,
        "not_escape",
        np.where(
            merged["kg3_route_confident"] == 1,
            "confident_kg3_subtype",
            np.where(
                merged["kg46_rec_route_confident"] == 1,
                "confident_kg46_rec_subtype",
                "escape_without_clean_in_framework_match",
            ),
        ),
    )
    review_call, review_state, review_reason = apply_review_mode_policy(merged)
    merged["route_call_review_margin020_escape070"] = review_call
    merged["route_reliability_state_review_margin020_escape070"] = review_state
    merged["route_assignment_reason_review_margin020_escape070"] = review_reason
    # Preferred alias for manuscript-facing and user-facing outputs.
    merged["route_call_sensitivity_margin020_escape070"] = review_call
    merged["route_reliability_state_sensitivity_margin020_escape070"] = review_state
    merged["route_assignment_reason_sensitivity_margin020_escape070"] = review_reason
    merged["review_margin020_escape070_trigger"] = (
        (merged["pred_escape_any"] == 1)
        & (
            (merged["route_subtype_margin_from_midpoint"] < REVIEW_MARGIN_MIN)
            | (merged["prob_escape_any"] < REVIEW_ESCAPE_EVIDENCE_MIN)
        )
    ).astype(int)
    merged["sensitivity_margin020_escape070_trigger"] = merged["review_margin020_escape070_trigger"]
    merged["review_margin_min"] = REVIEW_MARGIN_MIN
    merged["review_escape_evidence_min"] = REVIEW_ESCAPE_EVIDENCE_MIN
    abstain_only_call, abstain_only_state, abstain_only_reason, abstain_only_trigger = apply_abstain_only_policy(merged)
    merged["route_call_abstain_only_margin020_escape070"] = abstain_only_call
    merged["route_reliability_state_abstain_only_margin020_escape070"] = abstain_only_state
    merged["route_assignment_reason_abstain_only_margin020_escape070"] = abstain_only_reason
    merged["abstain_only_margin020_escape070_trigger"] = abstain_only_trigger

    if abstention_policy == "locked_default":
        merged["route_call"] = merged["route_call_locked_default"]
        merged["route_reliability_state"] = merged["route_reliability_state_locked_default"]
        merged["route_assignment_reason"] = merged["route_assignment_reason_locked_default"]
    elif abstention_policy == "review_margin020_escape070":
        merged["route_call"] = merged["route_call_review_margin020_escape070"]
        merged["route_reliability_state"] = merged["route_reliability_state_review_margin020_escape070"]
        merged["route_assignment_reason"] = merged["route_assignment_reason_review_margin020_escape070"]
    elif abstention_policy == "abstain_only_margin020_escape070":
        merged["route_call"] = merged["route_call_abstain_only_margin020_escape070"]
        merged["route_reliability_state"] = merged["route_reliability_state_abstain_only_margin020_escape070"]
        merged["route_assignment_reason"] = merged["route_assignment_reason_abstain_only_margin020_escape070"]
    else:
        raise ValueError(f"Unknown abstention policy: {abstention_policy}")
    merged["abstention_policy"] = abstention_policy
    # The subtype model is trained only within escape isolates.
    # Use it only after the isolate is already called escape-like by the
    # primary experts.
    if axis_review_scored is not None:
        merged["axis_route_review_flag"] = (
            (merged["pred_escape_any"] == 0) & (merged["prob_escape_axis_route_review_pred"] == 1)
        ).astype(int)
    else:
        merged["axis_route_review_flag"] = 0
    return merged


def write_single_isolate_report(
    row: pd.Series,
    general_contrib: pd.DataFrame | None,
    kg3_contrib: pd.DataFrame | None,
    subtype_contrib: pd.DataFrame | None,
) -> Path:
    slug = f"{row['group']}__{row['record_id']}"
    out_path = OUTPUT_DIR / f"{slug}.md"
    lines = [
        "# Route-Specific Escape Inference",
        "",
        "- Model scope: `processed isolates only`",
        "- Caution: these are full-data refit inference scores, not out-of-fold estimates",
        "",
        f"- Group: `{row['group']}`",
        f"- Record ID: `{row['record_id']}`",
        f"- Known label: `{int(row['label_escape'])}`",
        f"- prob_escape_general: `{float(row['prob_escape_general']):.4f}`",
        f"- prob_escape_kg3_route: `{float(row['prob_escape_kg3_route']):.4f}`",
        f"- prob_subtype_kg3_like: `{float(row['prob_subtype_kg3_like']):.4f}`",
        f"- prob_escape_any: `{float(row['prob_escape_any']):.4f}`",
        f"- route_preference: `{row['route_preference']}`",
        f"- abstention_policy: `{row['abstention_policy']}`",
        f"- abstention_policy_canonical: `{row.get('abstention_policy_canonical', row['abstention_policy'])}`",
        f"- abstention_policy_requested: `{row.get('abstention_policy_requested', row['abstention_policy'])}`",
        f"- route_call: `{row['route_call']}`",
        f"- route_call_locked_default: `{row['route_call_locked_default']}`",
        f"- route_call_sensitivity_margin020_escape070: `{row.get('route_call_sensitivity_margin020_escape070', row['route_call_review_margin020_escape070'])}`",
        f"- route_call_abstain_only_margin020_escape070: `{row['route_call_abstain_only_margin020_escape070']}`",
        f"- route_reliability_state: `{row['route_reliability_state']}`",
        f"- route_assignment_reason: `{row['route_assignment_reason']}`",
        f"- legacy_route_call: `{row['legacy_route_call']}`",
        "- Note: `prob_subtype_kg3_like` is only interpreted after the isolate is already called escape-like, and low-confidence escape calls are now allowed to remain `escape_unresolved`.",
        "",
    ]
    if "prob_escape_axis_route_review" in row.index:
        lines.extend(
            [
                "## Review-Only Axis Expert",
                "",
                f"- prob_escape_axis_route_review: `{float(row['prob_escape_axis_route_review']):.4f}`",
                f"- axis_route_review_flag: `{int(row['axis_route_review_flag'])}`",
                "- This expert does not override `route_call`; it is only a review signal.",
                "",
            ]
        )

    def add_contrib_block(title: str, contrib: pd.DataFrame | None) -> None:
        if contrib is None:
            return
        lines.extend([f"## {title}", "", "| Feature | Contribution |", "|---|---:|"])
        for rec in contrib.head(12).itertuples(index=False):
            lines.append(f"| {rec.feature} | {rec.contribution:.4f} |")
        lines.append("")

    add_contrib_block("General Escape Expert", general_contrib)
    add_contrib_block("KG3 Route Expert", kg3_contrib)
    add_contrib_block("Subtype Expert", subtype_contrib)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run route-specific escape inference on processed isolates.")
    parser.add_argument("--group", help="Group name such as KG1, KG3, REC")
    parser.add_argument("--record-id", help="Record identifier inside the processed mechanism dataset")
    parser.add_argument("--all", action="store_true", help="Score all isolates in the processed mechanism dataset")
    parser.add_argument(
        "--abstention-policy",
        default="locked_default",
        choices=ABSTENTION_POLICIES,
        help="Route-call abstention policy to apply after scoring.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    dataset = load_dataset()
    rows = select_rows(dataset, group=args.group, record_id=args.record_id, score_all=args.all)
    requested_policy = args.abstention_policy
    canonical_policy = canonicalize_policy(requested_policy)

    general_model, general_meta = load_artifact(STAGE1_DIR, "best_group_pair_holdout_model")
    subtype_model, subtype_meta = load_artifact(STAGE2_DIR, "best_escape_cluster_5fold_model")
    kg3_model, kg3_meta = load_artifact(STAGE3_DIR, "best_kg3_escape_cluster_5fold_model")
    axis_review_model = None
    axis_review_meta = None
    axis_review_stem = "experimental_axis_route_expert"
    if (AXIS_AUG_STAGE1_DIR / f"{axis_review_stem}.joblib").exists():
        axis_review_model, axis_review_meta = load_artifact(AXIS_AUG_STAGE1_DIR, axis_review_stem)

    general_scored = score_model(rows, general_model, general_meta, "prob_escape_general")
    subtype_scored = score_model(rows, subtype_model, subtype_meta, "prob_subtype_kg3_like")
    kg3_scored = score_model(rows, kg3_model, kg3_meta, "prob_escape_kg3_route")
    axis_review_scored = None
    if axis_review_model is not None and axis_review_meta is not None:
        axis_review_scored = score_model(rows, axis_review_model, axis_review_meta, "prob_escape_axis_route_review")
    combined = combine_scores(
        rows,
        general_scored,
        subtype_scored,
        kg3_scored,
        axis_review_scored,
        abstention_policy=canonical_policy,
    )
    combined["abstention_policy_canonical"] = canonical_policy
    combined["abstention_policy_requested"] = requested_policy
    if axis_review_scored is not None and "prob_escape_axis_route_review" not in combined.columns:
        combined = combined.merge(
            axis_review_scored[
                [
                    "group",
                    "record_id",
                    "prob_escape_axis_route_review",
                    "prob_escape_axis_route_review_threshold",
                    "prob_escape_axis_route_review_pred",
                ]
            ],
            on=["group", "record_id"],
            how="left",
        )
        combined["axis_route_review_flag"] = (
            (combined["pred_escape_any"] == 0) & (combined["prob_escape_axis_route_review_pred"] == 1)
        ).astype(int)

    if args.all:
        out_name = "all_isolates_predictions.tsv"
        if requested_policy != "locked_default":
            out_name = f"all_isolates_predictions__{requested_policy}.tsv"
        out_path = OUTPUT_DIR / out_name
        combined.to_csv(out_path, sep="	", index=False)
        print(f"Wrote predictions to {out_path}")
        print(f"Rows: {len(combined)}")
        print(f"abstention_policy_canonical={canonical_policy}")
        print(f"abstention_policy_requested={requested_policy}")
        return

    general_contrib = compute_linear_contributions(
        general_model,
        rows[general_meta["feature_columns"]].to_numpy(dtype=float),
        general_meta["feature_columns"],
    )
    kg3_contrib = compute_linear_contributions(
        kg3_model,
        rows[kg3_meta["feature_columns"]].to_numpy(dtype=float),
        kg3_meta["feature_columns"],
    )
    subtype_contrib = compute_linear_contributions(
        subtype_model,
        rows[subtype_meta["feature_columns"]].to_numpy(dtype=float),
        subtype_meta["feature_columns"],
    )
    report_path = write_single_isolate_report(
        combined.iloc[0],
        general_contrib,
        kg3_contrib,
        subtype_contrib,
    )
    print(f"Wrote inference report to {report_path}")
    print(f"abstention_policy_canonical={combined.iloc[0].get('abstention_policy_canonical', combined.iloc[0]['abstention_policy'])}")
    print(f"abstention_policy_requested={requested_policy}")
    print(f"prob_escape_any={float(combined.iloc[0]['prob_escape_any']):.4f}")
    print(f"route_call={combined.iloc[0]['route_call']}")


if __name__ == "__main__":
    main()
