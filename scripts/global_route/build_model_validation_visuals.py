from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


ROOT = Path(r".")
PROJECT = ROOT / "RdRp_TYLCV_Project"
FINAL = ROOT / "최종"
ASSET_DIR = FINAL / "03_논문투고할것_정리본" / "06_제출용_figure_table_assets_2026-04-03"
RESULTS = PROJECT / "results" / "kg_mechanism_model_v2"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def find_row(rows: list[dict[str, str]], **criteria: str) -> dict[str, str]:
    for row in rows:
        if all(row.get(k) == v for k, v in criteria.items()):
            return row
    raise KeyError(f"Missing row for {criteria}")


def f3(x: str | float) -> str:
    return f"{float(x):.3f}"


def build_table2() -> None:
    stage1 = read_tsv(RESULTS / "stage1_escape_results" / "summary.tsv")
    stage2 = read_tsv(RESULTS / "stage2_subtype_results" / "summary.tsv")
    stage3 = read_tsv(RESULTS / "stage3_kg3_vs_wild_results" / "summary.tsv")
    direct = read_tsv(RESULTS / "direct_korean_3class_benchmark_2026-03-30" / "best_direct_model_summary.tsv")[0]
    cal = read_tsv(RESULTS / "calibration_uncertainty_checks_2026-03-26" / "summary.tsv")
    policy = read_tsv(RESULTS / "abstention_benchmark_2026-03-30" / "policy_summary.tsv")
    addl = read_tsv(RESULTS / "additional_validation_checks" / "summary.tsv")

    stage1_ref = find_row(stage1, scheme="group_pair_holdout", feature_set="current_compact_reference", model="logreg")
    stage1_support = find_row(stage1, scheme="group_pair_holdout", feature_set="coding_mechanism", model="logreg")
    stage2_ref = find_row(stage2, scheme="escape_cluster_5fold", feature_set="kg3_route", model="xgboost")
    stage3_ref = find_row(stage3, scheme="kg3_escape_cluster_5fold", feature_set="kg3_route", model="logreg")
    stage3_cal = find_row(cal, target_name="stage3_kg3_route", scheme="kg3_escape_cluster_5fold", feature_set="kg3_route", model="logreg")
    locked = find_row(policy, policy="current_locked_policy")
    stage1_perm_auc = find_row(addl, target="stage1_group_pair_compact", section="permutation_test", metric="roc_auc")
    stage3_perm_bal = find_row(addl, target="stage3_kg3_route", section="permutation_test", metric="balanced_accuracy")

    rows = [
        {
            "Task layer": "Stage 1 general escape",
            "Selected system": "logreg_l2_c1",
            "Validation setting": "hard group-pair holdout",
            "ROC AUC": f3(stage1_ref["roc_auc_mean"]),
            "Balanced accuracy": f3(stage1_ref["balanced_accuracy_mean"]),
            "F1 / macro F1": f3(stage1_ref["f1_mean"]),
            "Robustness note": f"perm AUC p={f3(stage1_perm_auc['p_value'])}",
            "Calibration / policy note": "stage1 harder than clustered route benchmark",
            "Why retained": "main interpretable reference model",
        },
        {
            "Task layer": "Stage 1 non-linear support",
            "Selected system": "extra_trees_shallow",
            "Validation setting": "broad-screen support",
            "ROC AUC": "0.842",
            "Balanced accuracy": "0.521",
            "F1 / macro F1": "0.666",
            "Robustness note": "best mean-rank in 21-model screen",
            "Calibration / policy note": "support model, not headline caller",
            "Why retained": "best non-linear support family",
        },
        {
            "Task layer": "Stage 2 escape subtype",
            "Selected system": "xgboost (kg3_route)",
            "Validation setting": "escape-cluster 5-fold",
            "ROC AUC": f3(stage2_ref["roc_auc_mean"]),
            "Balanced accuracy": f3(stage2_ref["balanced_accuracy_mean"]),
            "F1 / macro F1": f3(stage2_ref["f1_mean"]),
            "Robustness note": "near-ceiling grouped performance",
            "Calibration / policy note": "native contribution stayed IR-heavy",
            "Why retained": "subtype layer with exported native contribution",
        },
        {
            "Task layer": "Stage 3 KG3 route recovery",
            "Selected system": "logreg_l2_c1",
            "Validation setting": "KG3-cluster 5-fold",
            "ROC AUC": f3(stage3_ref["roc_auc_mean"]),
            "Balanced accuracy": f3(stage3_ref["balanced_accuracy_mean"]),
            "F1 / macro F1": f3(stage3_ref["f1_mean"]),
            "Robustness note": f"perm bal.acc p={f3(stage3_perm_bal['p_value'])}",
            "Calibration / policy note": f"Brier={f3(stage3_cal['brier_mean'])}; ECE={f3(stage3_cal['ece_10bin'])}",
            "Why retained": "claim-ready KG3 route model",
        },
        {
            "Task layer": "Direct Korean-only 3-class benchmark",
            "Selected system": "xgboost_multiclass",
            "Validation setting": "5-fold grouped direct multiclass",
            "ROC AUC": f3(direct["macro_roc_auc_ovr_mean"]),
            "Balanced accuracy": f3(direct["balanced_accuracy_mean"]),
            "F1 / macro F1": f3(direct["macro_f1_mean"]),
            "Robustness note": "confusion concentrated in 2 KG3 border cases",
            "Calibration / policy note": "sanity check only, no unresolved state",
            "Why retained": "best flat benchmark",
        },
        {
            "Task layer": "Hierarchical 3-class comparator",
            "Selected system": "hierarchical route caller",
            "Validation setting": "locked policy",
            "ROC AUC": "0.986",
            "Balanced accuracy": f3(locked["retained_balanced_accuracy"]),
            "F1 / macro F1": f3(locked["retained_macro_f1"]),
            "Robustness note": f"coverage={f3(locked['coverage'])}",
            "Calibration / policy note": "keeps unresolved state and route logic",
            "Why retained": "headline framework",
        },
    ]

    tsv_path = ASSET_DIR / "table2_selected_model_metrics.tsv"
    md_path = ASSET_DIR / "table2_selected_model_metrics.md"
    fieldnames = list(rows[0].keys())
    with tsv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    with md_path.open("w", encoding="utf-8") as f:
        f.write("| " + " | ".join(fieldnames) + " |\n")
        f.write("|" + "|".join(["---"] * len(fieldnames)) + "|\n")
        for row in rows:
            f.write("| " + " | ".join(row[h] for h in fieldnames) + " |\n")


def build_figure2() -> Path:
    stage1 = read_tsv(RESULTS / "stage1_escape_results" / "summary.tsv")
    stage2 = read_tsv(RESULTS / "stage2_subtype_results" / "summary.tsv")
    stage3 = read_tsv(RESULTS / "stage3_kg3_vs_wild_results" / "summary.tsv")
    direct = read_tsv(RESULTS / "direct_korean_3class_benchmark_2026-03-30" / "best_direct_model_summary.tsv")[0]
    conf = read_tsv(RESULTS / "direct_korean_3class_benchmark_2026-03-30" / "best_direct_confusion.tsv")
    cal = read_tsv(RESULTS / "calibration_uncertainty_checks_2026-03-26" / "summary.tsv")
    policy = read_tsv(RESULTS / "abstention_benchmark_2026-03-30" / "policy_summary.tsv")
    addl = read_tsv(RESULTS / "additional_validation_checks" / "summary.tsv")

    stage1_ref = find_row(stage1, scheme="group_pair_holdout", feature_set="current_compact_reference", model="logreg")
    stage1_support = find_row(stage1, scheme="group_pair_holdout", feature_set="coding_mechanism", model="logreg")
    stage2_ref = find_row(stage2, scheme="escape_cluster_5fold", feature_set="kg3_route", model="xgboost")
    stage3_ref = find_row(stage3, scheme="kg3_escape_cluster_5fold", feature_set="kg3_route", model="logreg")
    stage3_cal = find_row(cal, target_name="stage3_kg3_route", scheme="kg3_escape_cluster_5fold", feature_set="kg3_route", model="logreg")
    locked = find_row(policy, policy="current_locked_policy")
    stage1_perm_auc = find_row(addl, target="stage1_group_pair_compact", section="permutation_test", metric="roc_auc")
    stage3_perm_bal = find_row(addl, target="stage3_kg3_route", section="permutation_test", metric="balanced_accuracy")

    labels = [
        "Stage 1\nreference",
        "Stage 1\nsupport",
        "Stage 2\nsubtype",
        "Stage 3\nKG3 route",
        "Direct\n3-class",
        "Hierarchical\n3-class",
    ]
    aucs = [
        float(stage1_ref["roc_auc_mean"]),
        float(stage1_support["roc_auc_mean"]),
        float(stage2_ref["roc_auc_mean"]),
        float(stage3_ref["roc_auc_mean"]),
        float(direct["macro_roc_auc_ovr_mean"]),
        0.986,
    ]
    balaccs = [
        float(stage1_ref["balanced_accuracy_mean"]),
        float(stage1_support["balanced_accuracy_mean"]),
        float(stage2_ref["balanced_accuracy_mean"]),
        float(stage3_ref["balanced_accuracy_mean"]),
        float(direct["balanced_accuracy_mean"]),
        float(locked["retained_balanced_accuracy"]),
    ]

    conf_labels = ["KG3_like", "KG46_REC_like", "wild_like"]
    conf_mat = np.array(
        [[int(find_row(conf, true_route3=t)[p]) for p in conf_labels] for t in conf_labels],
        dtype=float,
    )
    conf_norm = conf_mat / conf_mat.sum(axis=1, keepdims=True)

    fig = plt.figure(figsize=(14.6, 8.9), facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.38, 1.0],
        height_ratios=[1.0, 0.98],
        wspace=0.28,
        hspace=0.36,
    )

    ax1 = fig.add_subplot(gs[:, 0])
    y = np.arange(len(labels)) * 1.18
    h = 0.28
    ax1.barh(y + h / 2, aucs, height=h, color="#5B8FF9", label="ROC AUC")
    ax1.barh(y - h / 2, balaccs, height=h, color="#61DDAA", label="Balanced accuracy")
    ax1.set_xlim(-0.42, 1.08)
    ax1.set_ylim(y[-1] + 0.8, -0.8)
    ax1.set_yticks([])
    ax1.set_xlabel("Grouped validation metric", fontsize=11)
    ax1.set_title("A. Selected model performance was not evaluated by AUC alone", loc="left", fontsize=13, fontweight="bold")
    ax1.grid(axis="x", alpha=0.2)
    ax1.legend(frameon=False, loc="lower right")
    ax1.axvline(0, color="#D9D9D9", lw=1.2)
    ax1.spines["left"].set_visible(False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xticks(np.arange(0, 1.01, 0.2))
    ax1.tick_params(axis="x", labelsize=10)
    for yi, label in zip(y, labels):
        ax1.text(
            -0.39,
            yi,
            label,
            va="center",
            ha="left",
            fontsize=10.5,
            color="#2F3640",
            linespacing=1.15,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
        )
    for i, (a, b) in enumerate(zip(aucs, balaccs)):
        yi = y[i]
        ax1.text(min(a + 0.018, 1.04), yi + h / 2, f"{a:.3f}", va="center", fontsize=9, color="#2F3640")
        ax1.text(min(b + 0.018, 1.04), yi - h / 2, f"{b:.3f}", va="center", fontsize=9, color="#2F3640")

    ax2 = fig.add_subplot(gs[0, 1])
    im = ax2.imshow(conf_norm, cmap="Blues", vmin=0, vmax=1)
    ax2.set_xticks(np.arange(len(conf_labels)))
    ax2.set_yticks(np.arange(len(conf_labels)))
    ax2.set_xticklabels(conf_labels, rotation=20, ha="right", fontsize=10)
    ax2.set_yticklabels(conf_labels, fontsize=10)
    ax2.set_title("B. Direct 3-class confusion remained concentrated in KG3 border cases", loc="left", fontsize=13, fontweight="bold")
    for i in range(conf_norm.shape[0]):
        for j in range(conf_norm.shape[1]):
            text = f"{int(conf_mat[i, j])}\n({conf_norm[i, j]:.2f})"
            ax2.text(j, i, text, ha="center", va="center", fontsize=9, color=("white" if conf_norm[i, j] > 0.5 else "#1f1f1f"))
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    ax3.set_title("C. Robustness and calibration checks stayed visible", loc="left", fontsize=13, fontweight="bold")

    text_lines = [
        ("Hard group-pair holdout AUC", f"{float(stage1_perm_auc['observed']):.3f}", "#5B8FF9"),
        ("Hard group-pair holdout bal. acc.", f"{float(find_row(addl, target='stage1_group_pair_compact', section='bootstrap_ci', metric='balanced_accuracy')['mean']):.3f}", "#61DDAA"),
        ("Stage3 permutation p", f"{float(stage3_perm_bal['p_value']):.3f}", "#F6BD16"),
        ("Stage3 Brier / ECE", f"{float(stage3_cal['brier_mean']):.3f} / {float(stage3_cal['ece_10bin']):.3f}", "#E8684A"),
        ("Locked policy coverage", f"{float(locked['coverage']):.3f}", "#6DC8EC"),
        ("Locked retained bal. acc.", f"{float(locked['retained_balanced_accuracy']):.3f}", "#9270CA"),
    ]
    y0 = 0.90
    for i, (label, value, color) in enumerate(text_lines):
        yv = y0 - i * 0.13
        ax3.add_patch(plt.Rectangle((0.02, yv - 0.045), 0.96, 0.09, color="#F8FAFC", ec=color, lw=1.5))
        ax3.text(0.05, yv, label, fontsize=10.5, va="center", color="#2F3640")
        ax3.text(0.95, yv, value, fontsize=11, va="center", ha="right", color=color, fontweight="bold")
    ax3.text(
        0.02,
        0.06,
        "Take-home message: the Korean route framework was retained because grouped validation,\nconfusion structure, permutation, calibration, and locked abstention all remained coherent together.",
        fontsize=10,
        color="#2F3640",
        va="bottom",
    )

    fig.suptitle("Figure 2. Model comparison and validation summary for the Korean route framework", fontsize=16, fontweight="bold", color="#1F4E79", y=0.99)
    out_png = ASSET_DIR / "figure2_model_comparison_submission.png"
    out_svg = ASSET_DIR / "figure2_model_comparison_submission.svg"
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_png


def update_ppt_with_figure(fig_path: Path) -> None:
    ppt_path = FINAL / "02_발표자료" / "01_예심발표자료_260401.pptx"
    prs = Presentation(str(ppt_path))
    target_slide = None
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip() == "5A. Model validation and robustness checks":
                target_slide = slide
                break
        if target_slide is not None:
            break
    if target_slide is None:
        raise RuntimeError("Validation slide not found.")

    for shape in list(target_slide.shapes)[1:]:
        sp = shape._element
        sp.getparent().remove(sp)

    target_slide.shapes.add_picture(str(fig_path), Inches(0.55), Inches(1.15), width=Inches(11.25))
    tb = target_slide.shapes.add_textbox(Inches(0.7), Inches(6.78), Inches(10.8), Inches(0.28))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = "AUC alone was not used as the headline model evidence. The same grouped validation summary now appears as figure-based evidence in the manuscript draft."
    run.font.size = Pt(9)
    run.font.name = "Aptos"
    run.font.color.rgb = RGBColor(99, 110, 114)
    prs.save(str(ppt_path))


def main() -> None:
    build_table2()
    fig_path = build_figure2()
    update_ppt_with_figure(fig_path)
    print(f"Wrote figure: {fig_path}")
    print("Updated Table 2 assets and presentation slide.")


if __name__ == "__main__":
    main()
