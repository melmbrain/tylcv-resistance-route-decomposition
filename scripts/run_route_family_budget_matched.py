"""Size-matched comparison of the two candidate route regions.

The first sufficiency pass gave IR/V1 542 features and C4 only 79, and IR/V1 scored
high on every task. That is not yet evidence of a KG3-specific noncoding route,
because seven times more features is an advantage on its own.

Here both regions are sampled down to the same budget and scored the same way, so
the question becomes: given an equal number of columns, does each region separate
the contrast the paper assigns to it?

Three references are scored at the same budget:
  irv1_noncoding   drawn from the IR/V1 window features
  c4_coding        drawn from the C4 features (taken whole when the budget equals it)
  random_other     drawn from everything outside both regions - the floor

If the route wording holds, C4 should beat the floor on kg46rec_vs_wild and fall to
it on kg3_vs_wild, while IR/V1 should beat the floor on the two KG3 contrasts and
not on kg46rec_vs_wild. IR/V1 winning everywhere means it marks escape in general
rather than the KG3 route specifically.

Usage:
    python scripts/run_route_family_budget_matched.py 201_unique [budget]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_route_family_dissociation as dis  # noqa: E402

VARIANTS = dis.VARIANTS
N_DRAWS = 25
SEED = 7


def main() -> None:
    variant = sys.argv[1] if len(sys.argv) > 1 else "201_unique"
    ds = pd.read_csv(VARIANTS / f"mechanism_dataset_{variant}.tsv", sep="\t")
    metadata = json.loads((VARIANTS / f"feature_metadata_{variant}.json").read_text(encoding="utf-8"))
    base_features = [c for c in metadata["feature_blocks"]["all_features"] if c in ds.columns]

    fam = dis.build_families(metadata, "blocks")
    irv1 = [f for f in fam["irv1_noncoding"] if f in ds.columns]
    c4 = [f for f in fam["c4_coding"] if f in ds.columns]
    other = [f for f in base_features if f not in set(irv1) | set(c4)]

    budget = int(sys.argv[2]) if len(sys.argv) > 2 else len(c4)
    tasks = dis.make_tasks(ds)

    print(f"panel variant : {variant}")
    print(f"budget        : {budget} features per pool")
    print(f"pools         : irv1={len(irv1)}  c4={len(c4)}  other={len(other)}")
    for name, df in tasks.items():
        print(f"  {name:18s} n={len(df):4d} positives={int(df['_y'].sum()):4d}")

    pools = {"irv1_noncoding": irv1, "c4_coding": c4, "random_other": other}
    rng = np.random.default_rng(SEED)
    rows = []

    for task_name, df in tasks.items():
        print(f"\n[{task_name}]")
        for pool_name, pool in pools.items():
            if len(pool) < budget:
                print(f"  {pool_name:16s} pool smaller than budget; skipped")
                continue
            aucs = []
            # a pool exactly at budget has only one possible draw
            draws = 1 if len(pool) == budget else N_DRAWS
            for _ in range(draws):
                cols = pool if draws == 1 else list(rng.choice(pool, size=budget, replace=False))
                auc = dis.cv_auc(df, cols, metadata)
                if not np.isnan(auc):
                    aucs.append(auc)
            a = np.asarray(aucs)
            mean = float(a.mean()) if a.size else float("nan")
            sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
            rows.append(
                {"task": task_name, "pool": pool_name, "budget": budget, "n_draws": int(a.size),
                 "auc_mean": round(mean, 4), "auc_sd": round(sd, 4),
                 "auc_min": round(float(a.min()), 4) if a.size else np.nan,
                 "auc_max": round(float(a.max()), 4) if a.size else np.nan}
            )
            print(f"  {pool_name:16s} AUC {mean:.4f} ± {sd:.4f}   "
                  f"(min {a.min():.4f} / max {a.max():.4f}, {a.size} draws)")

    out = pd.DataFrame(rows)
    out_dir = VARIANTS / variant / "route_family_dissociation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"budget_matched_{budget}.tsv", sep="\t", index=False)

    print("\n=== budget-matched read-out ===")
    piv = out.pivot(index="task", columns="pool", values="auc_mean")
    print(piv.to_string())

    print("\nmargin over the random_other floor:")
    floor = out[out["pool"] == "random_other"].set_index("task")["auc_mean"]
    for pool_name in ("irv1_noncoding", "c4_coding"):
        sub = out[out["pool"] == pool_name].set_index("task")["auc_mean"]
        print(f"  {pool_name:16s} " + "  ".join(
            f"{t}={sub[t] - floor[t]:+.4f}" for t in sub.index if t in floor.index))

    print(f"\nwrote {out_dir / f'budget_matched_{budget}.tsv'}")


if __name__ == "__main__":
    main()
