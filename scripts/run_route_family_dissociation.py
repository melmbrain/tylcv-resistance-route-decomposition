"""Does each route actually depend on the genomic region the paper assigns to it?

The route claim is directional: KG3 is read as an IR/V1 noncoding route and
KG4/5/REC as a C4-led coding route. That predicts a double dissociation - remove
the IR/V1 features and KG3 detection should fall while KG4/5/REC detection holds,
remove the C4 features and the reverse should happen. If both tasks survive either
removal, the region assignment is not carried by the data and the wording has to
weaken.

Three tasks are needed for that to be a dissociation rather than a single
observation:

    kg3_vs_wild        KG1/KG2 vs KG3            expect IR/V1 dependence
    kg46rec_vs_wild    KG1/KG2 vs KG4/KG5/REC    expect C4 dependence
    kg3_vs_kg46rec     KG3 vs KG4/KG5/REC        expect IR/V1 dependence

The middle task does not exist as a named stage in the pipeline; without it the
C4 half of the claim is never tested.

The test is sufficiency - train on one family alone - rather than necessity.
Removal was tried first and cannot work here: the feature space is heavily
redundant, and `select_train_only_dynamic_features` already caps window mutations
at 40 per window above frequency 3, so deleting all 542 IR/V1 columns left the
effective training set almost unchanged and every delta came out at 0.0000.
Asking whether a region can carry the split on its own avoids both problems.

The two families are very different sizes (IR/V1 ~540 features, C4 ~79), and a
larger set has an inherent advantage when used alone, so each family is scored
against size-matched random feature subsets drawn from outside it. The question is
whether the region beats a random set of the same size, not whether it scores high.

Only the interpretable reference model (logreg) is used - this asks where the
signal lives, not which architecture scores highest.

Usage:
    python scripts/run_route_family_dissociation.py 201_unique [blocks|coords|both]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import train_escape_subtype_models as mech  # noqa: E402

MECH_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2"
VARIANTS = MECH_DIR / "panel_variants"

WILD = ["KG1", "KG2"]
KG46REC = ["KG4", "KG5", "REC"]

N_RANDOM = 20
N_SPLITS = 5
SEED = 42

# Genome coordinate windows for the coords-based definition. IR/V1 covers the
# intergenic region and the V1 promoter that sits inside it; C4 is read from its
# ORF span. Coordinates follow the project's reference-guided harmonisation.
COORD_SPANS = {
    "irv1_noncoding": [("win_ir_full", None), ("win_v1_promoter", None)],
    "c4_coding": [("C4", None)],
}


def build_families(metadata: dict, mode: str) -> dict[str, list[str]]:
    b = metadata["feature_blocks"]
    if mode == "blocks":
        irv1 = []
        for block in ("window_summary_by_window", "window_mutation_by_window", "window_kmer_by_window"):
            for win in ("win_ir_full", "win_v1_promoter"):
                irv1 += b.get(block, {}).get(win, [])
        c4 = (
            b.get("mutation_by_protein", {}).get("C4", [])
            + b.get("protein_summary_by_protein", {}).get("C4", [])
            + b.get("ppi_by_protein", {}).get("C4", [])
        )
        return {"irv1_noncoding": sorted(set(irv1)), "c4_coding": sorted(set(c4))}

    # coords: match on the feature name carrying the window / ORF tag. This picks up
    # any feature derived from those spans even if it was filed under another block.
    allf = b["all_features"]
    irv1 = [f for f in allf if "win_ir_full" in f or "win_v1_promoter" in f]
    c4 = [f for f in allf if "_C4_" in f or f.endswith("_C4") or "C4_" in f]
    return {"irv1_noncoding": sorted(set(irv1)), "c4_coding": sorted(set(c4))}


def make_tasks(ds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tasks = {}

    kg3_wild = ds[ds["group"].isin(WILD + ["KG3"])].copy()
    kg3_wild["_y"] = (kg3_wild["group"] == "KG3").astype(int)
    tasks["kg3_vs_wild"] = kg3_wild

    kg46_wild = ds[ds["group"].isin(WILD + KG46REC)].copy()
    kg46_wild["_y"] = kg46_wild["group"].isin(KG46REC).astype(int)
    tasks["kg46rec_vs_wild"] = kg46_wild

    escape = ds[ds["group"].isin(["KG3"] + KG46REC)].copy()
    escape["_y"] = (escape["group"] == "KG3").astype(int)
    tasks["kg3_vs_kg46rec"] = escape

    return tasks


def cv_auc(df: pd.DataFrame, cols: list[str], metadata: dict) -> float:
    """Cluster-aware 5-fold ROC AUC, with the leakage-prone features selected
    inside each training fold exactly as the main trainer does."""
    y = df["_y"].to_numpy()
    groups = df["cluster_id"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    aucs = []
    for tr, te in splitter.split(df.index.to_numpy(), y, groups):
        train_df = df.iloc[tr]
        fold_cols = mech.select_train_only_dynamic_features(train_df, cols, metadata)
        fold_cols = [c for c in fold_cols if c in df.columns]
        if not fold_cols or len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        model = mech.build_model("logreg", y[tr])
        model.fit(train_df[fold_cols].to_numpy(float), y[tr])
        prob = model.predict_proba(df.iloc[te][fold_cols].to_numpy(float))[:, 1]
        auc = mech.safe_roc_auc(y[te], prob)
        if not np.isnan(auc):
            aucs.append(auc)
    return float(np.mean(aucs)) if aucs else float("nan")


def main() -> None:
    variant = sys.argv[1] if len(sys.argv) > 1 else "201_unique"
    mode_arg = sys.argv[2] if len(sys.argv) > 2 else "both"
    modes = ["blocks", "coords"] if mode_arg == "both" else [mode_arg]

    ds = pd.read_csv(VARIANTS / f"mechanism_dataset_{variant}.tsv", sep="\t")
    metadata = json.loads((VARIANTS / f"feature_metadata_{variant}.json").read_text(encoding="utf-8"))
    base_features = [c for c in metadata["feature_blocks"]["all_features"] if c in ds.columns]
    tasks = make_tasks(ds)

    print(f"panel variant : {variant}")
    for name, df in tasks.items():
        print(f"  {name:18s} n={len(df):4d}  positives={int(df['_y'].sum()):4d}")
    print(f"  features      : {len(base_features)}")

    rows = []
    rng = np.random.default_rng(SEED)

    for mode in modes:
        families = build_families(metadata, mode)
        families = {k: [f for f in v if f in ds.columns] for k, v in families.items()}
        print(f"\n=== family definition: {mode} ===")
        for k, v in families.items():
            print(f"  {k:18s} {len(v)} features")

        for task_name, df in tasks.items():
            base = cv_auc(df, base_features, metadata)
            print(f"\n  [{task_name}] baseline AUC = {base:.4f}")
            rows.append(
                {"mode": mode, "task": task_name, "family_only": "(full model)",
                 "n_features": len(base_features), "auc": round(base, 4),
                 "auc_full_model": round(base, 4), "random_subset_auc_mean": np.nan,
                 "random_subset_auc_sd": np.nan, "z_vs_random": np.nan}
            )

            for fam_name, fam_cols in families.items():
                auc = cv_auc(df, fam_cols, metadata)

                pool = [c for c in base_features if c not in set(fam_cols)]
                rand_aucs = []
                for _ in range(N_RANDOM):
                    subset = list(rng.choice(pool, size=min(len(fam_cols), len(pool)), replace=False))
                    r_auc = cv_auc(df, subset, metadata)
                    if not np.isnan(r_auc):
                        rand_aucs.append(r_auc)
                rand = np.asarray(rand_aucs)
                r_mean = float(rand.mean()) if rand.size else float("nan")
                r_sd = float(rand.std(ddof=1)) if rand.size > 1 else float("nan")
                z = (auc - r_mean) / r_sd if r_sd and r_sd > 0 else float("nan")

                print(f"    only {fam_name:18s} ({len(fam_cols):4d} feats) "
                      f"AUC={auc:.4f}  vs full={base:.4f}  "
                      f"random-subset AUC={r_mean:.4f}±{r_sd:.4f}  z={z:+.1f}")
                rows.append(
                    {"mode": mode, "task": task_name, "family_only": fam_name,
                     "n_features": len(fam_cols), "auc": round(auc, 4),
                     "auc_full_model": round(base, 4),
                     "random_subset_auc_mean": round(r_mean, 4),
                     "random_subset_auc_sd": round(r_sd, 4), "z_vs_random": round(z, 1)}
                )

    out = pd.DataFrame(rows)
    out_dir = VARIANTS / variant / "route_family_dissociation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "summary.tsv", sep="\t", index=False)
    print(f"\nwrote {out_dir / 'summary.tsv'}")

    print("\n=== dissociation read-out ===")
    for mode in modes:
        sub = out[(out["mode"] == mode) & (out["family_only"] != "(full model)")]
        for value, label in (
            ("auc", "AUC using that family alone"),
            ("z_vs_random", "z vs size-matched random subsets (higher = region carries more)"),
        ):
            piv = sub.pivot(index="task", columns="family_only", values=value)
            print(f"\n[{mode}] {label}")
            print(piv.to_string())
    print(
        "\nThe claim predicts kg3_vs_wild and kg3_vs_kg46rec to favour irv1_noncoding\n"
        "and kg46rec_vs_wild to favour c4_coding. Anything else weakens the region wording."
    )


if __name__ == "__main__":
    main()
