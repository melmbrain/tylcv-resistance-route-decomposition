"""Identity-centred report on the HYVV / TbLCV clade.

run_hyvv_tblcv_delimitation.py established that the five names in this clade
form one species.  This goes back over the same matrix and asks the question
from the identity side, in both directions:

  * name against name, as mean and range
  * pairs that carry DIFFERENT names but sit at or above the 94 % strain line
    - called different, are the same
  * pairs that carry the SAME name but sit below the 91 % species line
    - called the same, are different

and finally where the KG4 and REC donors land once names are set aside.

Reads results/hyvv_tblcv_delimitation_2026-10/.  No network access.

Usage:
    python run_donor_identity_report.py
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "hyvv_tblcv_delimitation_2026-10"
OUT = ROOT / "results" / "donor_identity_report_2026-10"
OUT.mkdir(parents=True, exist_ok=True)

SPECIES, STRAIN = 91.0, 94.0
KG4_DONOR, REC_DONOR = "AB178945.1", "NC_029994.1"


def main():
    meta = json.loads((SRC / "names.json").read_text(encoding="utf8"))
    D = np.load(SRC / "identity_matrix.npy")
    acc = [m["acc"] for m in meta]
    tag = {m["acc"]: m["tag"] for m in meta}
    desc = {m["acc"]: m["desc"] for m in meta}
    idx = {a: i for i, a in enumerate(acc)}
    names = sorted({t for t in tag.values()})

    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"{len(acc)} genomes, gap-deleted pairwise identity, "
        f"origin-rotated")
    counts = {n: sum(1 for a in acc if tag[a] == n) for n in names}
    say("  " + "   ".join(f"{n} {counts[n]}" for n in names))
    say()

    # ---- name against name -----------------------------------------
    say("=== identity by name pair (%) ===")
    say(f"{'':10s}" + "".join(f"{n:>22s}" for n in names))
    for a in names:
        row = f"{a:10s}"
        for b in names:
            ia = [idx[x] for x in acc if tag[x] == a]
            ib = [idx[x] for x in acc if tag[x] == b]
            if a == b:
                if len(ia) < 2:
                    row += f"{'single':>22s}"
                    continue
                v = D[np.ix_(ia, ia)][np.triu_indices(len(ia), 1)]
            else:
                v = D[np.ix_(ia, ib)].ravel()
            row += f"{v.mean():>9.2f} ({v.min():.1f}-{v.max():.1f})".rjust(22)
        say(row)
    say()
    say("  Read the diagonal against the off-diagonal.  Where a name's own")
    say("  spread is wider than its distance to another name, the name is")
    say("  not tracking sequence.")
    say()

    # ---- called different, are the same ------------------------------
    say(f"=== different names, >= {STRAIN} % (same strain) ===")
    rows = []
    for x, y in itertools.combinations(acc, 2):
        if tag[x] != tag[y] and D[idx[x], idx[y]] >= STRAIN:
            rows.append((D[idx[x], idx[y]], x, y))
    rows.sort(reverse=True)
    say(f"  {len(rows)} pairs")
    for v, x, y in rows[:14]:
        say(f"  {v:7.2f}  {x:13s} {tag[x]:8s} x  {y:13s} {tag[y]}")
    if len(rows) > 14:
        say(f"  ... {len(rows) - 14} more")
    say()

    # ---- called the same, are different ------------------------------
    say(f"=== same name, < {SPECIES} % (different species) ===")
    rows2 = []
    for x, y in itertools.combinations(acc, 2):
        if tag[x] == tag[y] and D[idx[x], idx[y]] < SPECIES:
            rows2.append((D[idx[x], idx[y]], x, y))
    rows2.sort()
    say(f"  {len(rows2)} pairs")
    for v, x, y in rows2[:14]:
        say(f"  {v:7.2f}  {x:13s} x  {y:13s} [{tag[x]}]")
    if len(rows2) > 14:
        say(f"  ... {len(rows2) - 14} more")
    say()

    # ---- the two donors ----------------------------------------------
    say("=== the two donors, by identity ===")
    for d, who in ((KG4_DONOR, "KG4 donor"), (REC_DONOR, "REC donor")):
        near = sorted(((D[idx[d], idx[o]], o) for o in acc if o != d),
                      reverse=True)[:6]
        say(f"  {who}  {d}  [{tag[d]}]  {desc[d][:58]}")
        for v, o in near:
            say(f"      {v:6.2f}  {o:13s} {tag[o]}")
    say(f"  between the two donors: "
        f"{D[idx[KG4_DONOR], idx[REC_DONOR]]:.2f} %")
    say()
    say("  Both donors carry a name that the other donor's group also")
    say("  carries, so the names cannot be what separates them.")

    (OUT / "identity_report.txt").write_text("\n".join(lines),
                                             encoding="utf8")

    with open(OUT / "pairwise_identity.tsv", "w", encoding="utf8") as fh:
        fh.write("acc_a\tname_a\tacc_b\tname_b\tidentity\n")
        for x, y in itertools.combinations(acc, 2):
            fh.write(f"{x}\t{tag[x]}\t{y}\t{tag[y]}\t"
                     f"{D[idx[x], idx[y]]:.3f}\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
