"""Stage 2 validated on a forward time split instead of a random one.

Stage 2 asks whether an escape-associated isolate belongs to the KG3 route or the
KG4/5/REC route. Under cluster-aware 5-fold CV it sits at ROC AUC 1.000, which is
not persuasive on its own: with ~1,580 features over ~150 escape isolates a random
split leaves little room for the metric to fail.

A forward split is a harder and more honest question - train on isolates collected
up to and including 2022, then predict the route of isolates collected in 2023 and
2025, which the model has never seen. Both sides of the split carry KG3 and non-KG3
isolates, so the task stays well posed.

This comparison only makes sense inside the escape arm. Wild-like KG1/KG2 were all
collected in 2010-2016 and every escape group in 2021-2025, so a forward split
across that boundary would put one class entirely on each side. Stage 1 and Stage 3
are therefore left out of this analysis by design.

Usage:
    python scripts/run_stage2_temporal_holdout.py 201_unique
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import train_escape_subtype_models as mech  # noqa: E402

MECH_DIR = PROJECT_ROOT / "results" / "kg_mechanism_model_v2"
VARIANTS = MECH_DIR / "panel_variants"
UPDATE_DIR = PROJECT_ROOT / "results" / "kg_211_update_2026-06-02"
MANIFEST = UPDATE_DIR / "kg_211_update_publication_harmonized_manifest.tsv"

TRAIN_MAX_YEAR = 2022
MODELS = ["logreg", "xgboost", "mlp"]
N_PERM = 200
SEED = 42


def load_years() -> dict[str, int]:
    """record_id -> earliest collection year, for both panel records and accessions."""
    man = pd.read_csv(MANIFEST, sep="\t", dtype=str)
    man.columns = pd.io.common.dedup_names(man.columns, is_potential_multiindex=False)
    man["_y"] = pd.to_numeric(man["Year"], errors="coerce")

    years: dict[str, int] = {}
    # new rows keep their accession as record_id
    for acc, y in zip(man["accession"], man["_y"]):
        if pd.notna(y):
            years[str(acc).strip()] = int(y)
    # panel records inherit the earliest year among the accessions matching them
    exact = man[man["match_state"] == "exact_sequence_match_current_panel"]
    for rec, grp in exact.groupby("matched_current_record_id")["_y"]:
        if grp.notna().any():
            years[str(rec).strip()] = int(grp.min())
    return years


LABEL = "label_subtype_kg3"


def prepare(train: pd.DataFrame, test: pd.DataFrame, features: list[str], metadata: dict):
    cols = mech.select_train_only_dynamic_features(train, features, metadata)
    cols = [c for c in cols if c in train.columns and c in test.columns]
    return (
        cols,
        train[cols].to_numpy(float),
        train[LABEL].astype(int).to_numpy(),
        test[cols].to_numpy(float),
        test[LABEL].astype(int).to_numpy(),
    )


def fit_score(name: str, X_tr, y_tr, X_te, y_te) -> dict:
    model = mech.build_model(name, y_tr)
    model.fit(X_tr, y_tr)
    return mech.compute_metrics(y_te, model.predict_proba(X_te)[:, 1])


def permutation_null(name: str, X_tr, y_tr, X_te, y_te, n_perm: int) -> np.ndarray:
    """Refit on shuffled training labels; score against the untouched test labels.

    Only the winning configuration is permuted. Running the null for every
    model x feature-set combination would mean thousands of extra fits for numbers
    that are never reported.
    """
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_perm):
        shuffled = rng.permutation(y_tr)
        if len(np.unique(shuffled)) < 2:
            continue
        m = mech.build_model(name, shuffled)
        m.fit(X_tr, shuffled)
        auc = mech.safe_roc_auc(y_te, m.predict_proba(X_te)[:, 1])
        if not np.isnan(auc):
            vals.append(auc)
    return np.asarray(vals)


def main() -> None:
    variant = sys.argv[1] if len(sys.argv) > 1 else "201_unique"
    ds = pd.read_csv(VARIANTS / f"mechanism_dataset_{variant}.tsv", sep="\t")
    metadata = json.loads((VARIANTS / f"feature_metadata_{variant}.json").read_text(encoding="utf-8"))

    years = load_years()
    ds["collection_year"] = ds["record_id"].astype(str).str.strip().map(years)
    missing = ds["collection_year"].isna().sum()

    escape = ds[ds["label_escape"] == 1].copy()
    escape = escape[escape["collection_year"].notna()]
    escape["collection_year"] = escape["collection_year"].astype(int)

    train = escape[escape["collection_year"] <= TRAIN_MAX_YEAR]
    test = escape[escape["collection_year"] > TRAIN_MAX_YEAR]

    print(f"panel variant        : {variant}")
    print(f"rows without a year  : {missing}")
    print(f"escape isolates      : {len(escape)}")
    print(f"train (<= {TRAIN_MAX_YEAR})      : {len(train)}")
    print(f"test  (>  {TRAIN_MAX_YEAR})      : {len(test)}")
    print("\ntrain composition:")
    print(train.groupby("group").size().to_string())
    print("\ntest composition:")
    print(test.groupby("group").size().to_string())
    print(f"\nKG3 in train: {int(train['label_subtype_kg3'].sum())}"
          f" / KG3 in test: {int(test['label_subtype_kg3'].sum())}")

    if test["label_subtype_kg3"].nunique() < 2 or train["label_subtype_kg3"].nunique() < 2:
        raise SystemExit("split leaves one side single-class; cannot evaluate")

    _, stage2_sets, _ = mech.build_feature_sets(metadata)

    print("\n--- forward-split scores ---")
    prepared = {}
    out_rows = []
    for set_name, features in stage2_sets.items():
        cols, X_tr, y_tr, X_te, y_te = prepare(train, test, features, metadata)
        prepared[set_name] = (cols, X_tr, y_tr, X_te, y_te)
        for name in MODELS:
            m = fit_score(name, X_tr, y_tr, X_te, y_te)
            out_rows.append(
                {
                    "feature_set": set_name,
                    "model": name,
                    "n_features": len(cols),
                    "roc_auc": round(m["roc_auc"], 4),
                    "balanced_accuracy": round(m["balanced_accuracy"], 4),
                    "f1": round(m["f1"], 4),
                }
            )
            print(f"  {set_name:28s} {name:8s} AUC={m['roc_auc']:.3f} "
                  f"bal={m['balanced_accuracy']:.3f}")

    out = pd.DataFrame(out_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)

    best = out.iloc[0]
    print(f"\n--- permutation null for the winner: {best.feature_set} / {best.model} "
          f"({N_PERM} permutations) ---")
    cols, X_tr, y_tr, X_te, y_te = prepared[best.feature_set]
    null = permutation_null(best.model, X_tr, y_tr, X_te, y_te, N_PERM)
    null_mean = float(null.mean()) if null.size else float("nan")
    null_sd = float(null.std(ddof=1)) if null.size > 1 else float("nan")
    z = (best.roc_auc - null_mean) / null_sd if null_sd and null_sd > 0 else float("nan")
    print(f"  observed AUC {best.roc_auc:.3f} | null {null_mean:.3f} ± {null_sd:.3f} "
          f"| z = {z:.1f} | n = {null.size}")

    out["null_auc_mean"] = np.nan
    out["null_auc_sd"] = np.nan
    out["z"] = np.nan
    out.loc[0, ["null_auc_mean", "null_auc_sd", "z"]] = [
        round(null_mean, 4), round(null_sd, 4), round(z, 1)
    ]

    out_dir = VARIANTS / variant / "stage2_temporal_holdout"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "summary.tsv", sep="\t", index=False)
    pd.DataFrame({"permuted_test_auc": null}).to_csv(
        out_dir / "permutation_null_samples.tsv", sep="\t", index=False
    )

    split = pd.DataFrame(
        [
            {"split": "train", "year_range": f"<= {TRAIN_MAX_YEAR}", "n": len(train),
             "n_kg3": int(train["label_subtype_kg3"].sum())},
            {"split": "test", "year_range": f"> {TRAIN_MAX_YEAR}", "n": len(test),
             "n_kg3": int(test["label_subtype_kg3"].sum())},
        ]
    )
    split.to_csv(out_dir / "split_summary.tsv", sep="\t", index=False)
    print(f"\nwrote {out_dir}")
    print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
