"""Run the stage1/2/3 trainer against a named panel variant.

`train_escape_subtype_models.py` reads `mechanism_dataset.tsv` and
`feature_metadata.json` from a fixed location, so this runner swaps the chosen
variant into place, trains, then archives the three stage directories under
`panel_variants/<variant>/` so the runs stay side by side instead of
overwriting each other.

Usage:
    python scripts/run_panel_variant_pipeline.py 201_unique
    python scripts/run_panel_variant_pipeline.py 211_all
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

STAGE_DIRS = [
    "stage1_escape_results",
    "stage2_subtype_results",
    "stage3_kg3_vs_wild_results",
]


def activate(variant: str) -> None:
    ds = VARIANTS / f"mechanism_dataset_{variant}.tsv"
    md = VARIANTS / f"feature_metadata_{variant}.json"
    if not ds.exists() or not md.exists():
        raise SystemExit(f"variant files missing for {variant!r}")
    shutil.copy2(ds, MECH_DIR / "mechanism_dataset.tsv")
    shutil.copy2(md, MECH_DIR / "feature_metadata.json")
    print(f"[activate] {variant}: {ds.name} -> mechanism_dataset.tsv")


def archive(variant: str) -> None:
    # OneDrive holds handles on synced folders, so `rmtree` intermittently fails
    # with WinError 5. Filenames are deterministic, so overwrite in place instead.
    dest_root = VARIANTS / variant
    dest_root.mkdir(parents=True, exist_ok=True)
    for d in STAGE_DIRS:
        src = MECH_DIR / d
        if not src.exists():
            print(f"[archive] WARNING: {d} not produced")
            continue
        shutil.copytree(src, dest_root / d, dirs_exist_ok=True)
        print(f"[archive] {d} -> panel_variants/{variant}/{d}")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    variant = sys.argv[1]

    activate(variant)
    print(f"[train] running train_escape_subtype_models.py for {variant} ...")
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "train_escape_subtype_models.py")],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    dt = time.time() - t0
    print(proc.stdout[-4000:] if proc.stdout else "(no stdout)")
    if proc.returncode != 0:
        print("--- STDERR ---")
        print(proc.stderr[-6000:])
        raise SystemExit(f"trainer failed for {variant} (exit {proc.returncode})")
    print(f"[train] done in {dt:.1f}s")

    archive(variant)
    print(f"[ok] {variant} complete")


if __name__ == "__main__":
    main()
