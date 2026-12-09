"""Collect permutation-null results into one comparison table.

Every headline metric in this project is an out-of-fold mean, and with 1,582
features over ~200 isolates the interesting question is not the metric itself but
its distance from the label-shuffled null. This script pulls the permutation
summaries for both panel variants and the archived 194-era run, computes the
z distance from the null, and applies a single explicit verdict rule.

`p_value` from 500 permutations bottoms out at 1/501, so the p column saturates;
the z column is what separates a marginal result from a decisive one.

Outputs `results/kg_mechanism_model_v2/panel_variants/permutation_zscore_table.{tsv,md}`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MECH_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2"
VARIANTS = MECH_DIR / "panel_variants"
BATTERY = "selected_model_validation_battery_2026-03-29"
LEGACY = PROJECT_ROOT / "results" / "_backup_pre_rerun_2026-08-12" / "original_194_era" / BATTERY

TASKS = {
    "stage1_group_pair_compact": "Stage 1 (wild vs escape, group-pair holdout)",
    "stage3_kg3_vs_wild_route": "Stage 3 (KG3 vs wild)",
}
MODELS = ["logreg_l2_c1", "extra_trees_shallow"]

# z >= 3 is the bar for "distinguishable from the shuffled-label null".
Z_BAR = 3.0


def collect(root: Path, source: str) -> list[dict]:
    rows = []
    for task_dir, task_label in TASKS.items():
        for model in MODELS:
            path = root / task_dir / f"{model}_permutation_summary.tsv"
            if not path.exists():
                continue
            df = pd.read_csv(path, sep="\t")
            for r in df.itertuples():
                null_std = float(r.null_std)
                z = (float(r.observed) - float(r.null_mean)) / null_std if null_std > 0 else float("nan")
                rows.append(
                    {
                        "source": source,
                        "task": task_label,
                        "model": model,
                        "metric": r.metric,
                        "observed": round(float(r.observed), 4),
                        "null_mean": round(float(r.null_mean), 4),
                        "null_sd": round(null_std, 4),
                        "effect": round(float(r.observed) - float(r.null_mean), 4),
                        "z": round(z, 1),
                        "p": float(r.p_value),
                        "n_perm": int(r.n_permutations),
                        "verdict": "signal" if z >= Z_BAR else "not distinguishable",
                    }
                )
    return rows


def main() -> None:
    rows: list[dict] = []
    rows += collect(LEGACY, "194 (pre-fix)")
    for variant in ("201_unique", "211_all"):
        rows += collect(VARIANTS / variant / BATTERY, variant)

    if not rows:
        raise SystemExit("no permutation summaries found")

    out = pd.DataFrame(rows)
    out.to_csv(VARIANTS / "permutation_zscore_table.tsv", sep="\t", index=False)

    lines = [
        "# Permutation-null comparison",
        "",
        f"Verdict rule: z >= {Z_BAR} against the label-shuffled null.",
        "p saturates at 1/(n_perm+1), so read z, not p.",
        "",
    ]
    for task in out["task"].unique():
        lines += [f"## {task}", ""]
        sub = out[out["task"] == task]
        lines.append("| panel | model | metric | observed | null (mean±sd) | effect | z | verdict |")
        lines.append("|---|---|---|---:|---|---:|---:|---|")
        for r in sub.itertuples():
            mark = "signal" if r.verdict == "signal" else "**not distinguishable**"
            lines.append(
                f"| {r.source} | {r.model} | {r.metric} | {r.observed:.3f} | "
                f"{r.null_mean:.3f} ± {r.null_sd:.3f} | {r.effect:+.3f} | {r.z:.1f} | {mark} |"
            )
        lines.append("")

    (VARIANTS / "permutation_zscore_table.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"rows: {len(out)}")
    print(out.to_string(index=False))
    print(f"\nwrote permutation_zscore_table.tsv / .md under {VARIANTS}")


if __name__ == "__main__":
    main()
