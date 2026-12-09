"""What is actually holding up the random-feature floor?

The budget-matched comparison put a random 79 features drawn from outside IR/V1 and
C4 at AUC 0.916 on KG3-vs-wild - above both candidate route regions. That floor is
only interpretable once we know what it is made of. If genome-wide k-mer
composition alone reaches it, the "floor" is a global-composition proxy that any
regional signal would be measured against unfairly. If instead the signal sits in
a specific other region, that region belongs in the route discussion.

Every pool is scored at the same budget with the same model and CV as the region
comparison, so the numbers line up directly with `run_route_family_budget_matched`.

Usage:
    python scripts/run_floor_decomposition.py 201_unique [budget]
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
SEED = 11

IRV1_WINDOWS = ("win_ir_full", "win_v1_promoter")
OTHER_WINDOWS = ("win_rep_promoter", "win_v1_c3_junction")
OTHER_PROTEINS = ("V2", "CP", "C2", "C3", "REP")


def build_pools(metadata: dict, cols: set[str]) -> dict[str, list[str]]:
    b = metadata["feature_blocks"]

    def keep(xs):
        return [x for x in xs if x in cols]

    irv1 = []
    for block in ("window_summary_by_window", "window_mutation_by_window", "window_kmer_by_window"):
        for win in IRV1_WINDOWS:
            irv1 += b.get(block, {}).get(win, [])

    other_windows = []
    for block in ("window_summary_by_window", "window_mutation_by_window", "window_kmer_by_window"):
        for win in OTHER_WINDOWS:
            other_windows += b.get(block, {}).get(win, [])

    pools = {
        "irv1_noncoding": keep(set(irv1)),
        "c4_coding": keep(
            b["mutation_by_protein"].get("C4", [])
            + b["protein_summary_by_protein"].get("C4", [])
            + b["ppi_by_protein"].get("C4", [])
        ),
        "genome_kmer": keep(b.get("genome_kmer", [])),
        "other_windows": keep(set(other_windows)),
        "other_protein_mut": keep(
            [c for p in OTHER_PROTEINS for c in b["mutation_by_protein"].get(p, [])]
        ),
        "other_protein_ppi": keep(
            [c for p in OTHER_PROTEINS for c in b["ppi_by_protein"].get(p, [])]
        ),
    }
    return {k: sorted(set(v)) for k, v in pools.items() if v}


def main() -> None:
    variant = sys.argv[1] if len(sys.argv) > 1 else "201_unique"
    ds = pd.read_csv(VARIANTS / f"mechanism_dataset_{variant}.tsv", sep="\t")
    metadata = json.loads((VARIANTS / f"feature_metadata_{variant}.json").read_text(encoding="utf-8"))
    cols = set(ds.columns)

    pools = build_pools(metadata, cols)
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 79
    tasks = dis.make_tasks(ds)

    print(f"panel variant : {variant}")
    print(f"budget        : {budget} features per pool\n")
    for name, pool in pools.items():
        flag = "" if len(pool) >= budget else "   (smaller than budget - used whole)"
        print(f"  {name:20s} {len(pool):5d}{flag}")

    rng = np.random.default_rng(SEED)
    rows = []
    for task_name, df in tasks.items():
        print(f"\n[{task_name}]  n={len(df)}  positives={int(df['_y'].sum())}")
        for pool_name, pool in pools.items():
            draws = 1 if len(pool) <= budget else N_DRAWS
            aucs = []
            for _ in range(draws):
                sel = pool if draws == 1 else list(rng.choice(pool, size=budget, replace=False))
                auc = dis.cv_auc(df, sel, metadata)
                if not np.isnan(auc):
                    aucs.append(auc)
            a = np.asarray(aucs)
            if not a.size:
                continue
            mean, sd = float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else 0.0)
            rows.append(
                {"task": task_name, "pool": pool_name, "pool_size": len(pool),
                 "budget_used": min(budget, len(pool)), "n_draws": int(a.size),
                 "auc_mean": round(mean, 4), "auc_sd": round(sd, 4)}
            )
            print(f"  {pool_name:20s} AUC {mean:.4f} ± {sd:.4f}  ({a.size} draws)")

    out = pd.DataFrame(rows)
    out_dir = VARIANTS / variant / "route_family_dissociation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"floor_decomposition_{budget}.tsv", sep="\t", index=False)

    print("\n=== AUC by pool, matched budget ===")
    print(out.pivot(index="pool", columns="task", values="auc_mean").to_string())
    print(f"\nwrote {out_dir / f'floor_decomposition_{budget}.tsv'}")


if __name__ == "__main__":
    main()
