"""Re-run the eight downstream analysis packages against a panel variant.

These scripts write into fixed, date-stamped directories that hold the 194-era
results the 예심 thesis was built from. Those directories were copied to
`results/_backup_pre_rerun_2026-08-12/original_194_era/` first; this runner
archives each fresh run under `panel_variants/<variant>/` so the variants stay
side by side, and `--restore` puts the 194-era directories back afterwards.

Order matters: `build_model_selection_and_linear_attribution.py` aggregates the
preliminary screen, the shortlist deep checks and the seed-stability run, so it
goes last.

Usage:
    python scripts/run_downstream_chain_2026_08.py 201_unique
    python scripts/run_downstream_chain_2026_08.py --restore
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = PROJECT_ROOT / "scripts"
MECH_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2"
VARIANTS = MECH_DIR / "panel_variants"
BACKUP_194 = PROJECT_ROOT / "results" / "_backup_pre_rerun_2026-08-12" / "original_194_era"

STAGE_DIRS = [
    "stage1_escape_results",
    "stage2_subtype_results",
    "stage3_kg3_vs_wild_results",
]

# (script, output directory it writes into)
CHAIN = [
    ("run_sequence_preliminary_20_model_screen.py", "sequence_preliminary_20_model_screen_2026-03-29"),
    ("run_sequence_shortlist_deep_checks.py", "sequence_shortlist_deep_checks_2026-03-29"),
    ("run_stage1_shortlist_seed_stability.py", "stage1_shortlist_seed_stability_2026-03-29"),
    # The validation battery does not refit; it reads fold_predictions.tsv out of
    # selected_model_deep_analysis. Leaving this step out meant the battery - and so
    # every permutation null - silently reported the 2026-03-29 numbers no matter
    # which panel variant was active.
    ("run_selected_model_deep_analysis.py", "selected_model_deep_analysis_2026-03-29"),
    ("run_selected_model_validation_battery.py", "selected_model_validation_battery_2026-03-29"),
    ("run_direct_korean_3class_benchmark.py", "direct_korean_3class_benchmark_2026-03-30"),
    ("run_abstention_benchmark.py", "abstention_benchmark_2026-03-30"),
    ("build_cv_scheme_and_stage2_native_contrib.py", "cv_scheme_and_stage2_native_contrib_2026-04-02"),
    ("build_model_selection_and_linear_attribution.py", "model_selection_and_linear_attribution_2026-04-02"),
]


def mirror(src: Path, dest: Path) -> None:
    """Copy src over dest without deleting dest first.

    OneDrive keeps handles open on synced folders, so `rmtree` intermittently
    fails with WinError 5. Every filename here is deterministic, so overwriting
    in place is equivalent and does not trip the lock.
    """
    shutil.copytree(src, dest, dirs_exist_ok=True)


def restore_194() -> None:
    for _, out in CHAIN:
        src = BACKUP_194 / out
        if not src.exists():
            continue
        mirror(src, MECH_DIR / out)
        print(f"[restore] {out}")
    print("[restore] 194-era directories restored")


def activate(variant: str) -> None:
    shutil.copy2(VARIANTS / f"mechanism_dataset_{variant}.tsv", MECH_DIR / "mechanism_dataset.tsv")
    shutil.copy2(VARIANTS / f"feature_metadata_{variant}.json", MECH_DIR / "feature_metadata.json")
    for d in STAGE_DIRS:
        src = VARIANTS / variant / d
        if not src.exists():
            raise SystemExit(f"missing archived stage dir: {src}")
        mirror(src, MECH_DIR / d)
    print(f"[activate] {variant}: dataset + stage1/2/3 in place")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    arg = sys.argv[1]
    if arg == "--restore":
        restore_194()
        return

    variant = arg
    activate(variant)
    dest_root = VARIANTS / variant
    dest_root.mkdir(parents=True, exist_ok=True)

    results = []
    for script, out in CHAIN:
        print(f"\n[run] {script}")
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / script)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        dt = time.time() - t0
        ok = proc.returncode == 0
        results.append((script, ok, dt))
        if ok:
            print(f"[run] ok in {dt:.1f}s")
            src = MECH_DIR / out
            if src.exists():
                mirror(src, dest_root / out)
                print(f"[archive] {out}")
            else:
                print(f"[archive] WARNING: {out} not produced")
        else:
            print(f"[run] FAILED ({proc.returncode}) in {dt:.1f}s")
            print((proc.stderr or "")[-3000:])

    print(f"\n=== {variant} summary ===")
    for script, ok, dt in results:
        print(f"  {'OK  ' if ok else 'FAIL'}  {dt:7.1f}s  {script}")
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"  {len(results) - n_fail}/{len(results)} succeeded")


if __name__ == "__main__":
    main()
