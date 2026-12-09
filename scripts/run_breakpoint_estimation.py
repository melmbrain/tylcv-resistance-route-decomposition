"""Locate the recombination breakpoints of KG4 and REC to single-site
resolution.

Section 3.10 places the boundaries from a 200 nt sliding window, which can only
localise them to about plus or minus 100 nt. That is too coarse to support the
claim that KG4 and REC differ in breakpoint structure. RDP4 and GARD are not
available here, so the core of what those tools do is implemented directly.

Method, which is the maximum-agreement (MaxChi-family) estimator:

  1. the query is aligned to a major parent and a minor parent separately and
     both are projected onto query coordinates, giving a 3-row matrix
  2. informative sites are those where the two parents differ and the query
     matches one of them; every other site carries no information about which
     parent contributed it
  3. for a two-breakpoint model the genome is major / minor / major, and the
     score of a breakpoint pair is the number of informative sites assigned to
     the parent they actually match. The pair maximising that score is the
     estimate
  4. the support interval is every breakpoint position whose best score is
     within two sites of the maximum, which is the discrete analogue of a
     two-unit likelihood support interval
  5. significance comes from a permutation test: the informative sites are
     shuffled 1,000 times, destroying positional structure while keeping the
     number of matches to each parent, and the maximum score is recomputed

Parents are chosen by the data: the major parent is the TYLCV reference with
the highest identity outside the candidate region, the minor parent the donor
with the highest identity inside it.

Usage:
    python scripts/run_breakpoint_estimation.py
"""
from __future__ import annotations

import collections
import csv
import glob
import json
from pathlib import Path

import numpy as np
from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
EXT = ROOT / "results" / "strain_demarcation_2026-10" / "external_refs.fasta"
OUT_DIR = ROOT / "results" / "breakpoint_estimation_2026-10"

NONA = "TAATATTAC"
CAND = (1950, 2650)          # candidate region from the window scan
N_PERM = 1000
SEED = 42
MAJOR = {"MH680950.1": "TYLCV-IL", "AF105975.1": "TYLCV-Mild",
         "LC202091.1": "TYLCV-Mld[JR:Mie]"}
MINOR = {"AB178945.1": "HYVV AB178945", "HQ189431.1": "HYVV-DJ",
         "HM164541.1": "TbLCV IS4", "NC_029994.1": "TbLCV KH6"}

_COMP = str.maketrans("ACGTN", "TGCAN")


def rc(s):
    return s.translate(_COMP)[::-1]


def rotate(seq):
    s = seq.upper().replace("U", "T")
    for cand in (s, rc(s)):
        dbl = cand + cand
        i = dbl.find(NONA)
        if 0 <= i < len(cand):
            return dbl[i:i + len(cand)]
    return None


def consensus(seqs):
    L = collections.Counter(len(s) for s in seqs).most_common(1)[0][0]
    seqs = [s for s in seqs if len(s) == L]
    return "".join(collections.Counter(s[i] for s in seqs).most_common(1)[0][0]
                   for i in range(L))


def project(query, other, aligner):
    """Return `other` as a string on query coordinates, '-' where it is absent."""
    row = ["-"] * len(query)
    aln = aligner.align(query, other)[0]
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        row[s1:e1] = list(other[s2:e2])
    return "".join(row)


def identity(a, b, lo=None, hi=None):
    if lo is not None:
        a, b = a[lo:hi], b[lo:hi]
    m = n = 0
    for x, y in zip(a, b):
        if x == "-" or y == "-":
            continue
        n += 1
        m += x == y
    return m / n if n else 0.0


def best_two_breakpoints(pos, state):
    """state: +1 matches minor parent, -1 matches major parent.

    Model is major / minor / major. Score is matches minus mismatches under
    that assignment, maximised over the breakpoint pair. Prefix sums make the
    scan quadratic in the number of informative sites rather than in length.
    """
    n = len(state)
    pre = np.concatenate([[0], np.cumsum(state)])
    total = pre[-1]
    best, arg = None, (0, 0)
    # segment [i, j) is assigned to the minor parent
    for i in range(n + 1):
        # score = -(sum outside) + (sum inside) = 2*inside - total
        inside = pre[i:] - pre[i]
        sc = 2 * inside - total
        j = int(np.argmax(sc))
        if best is None or sc[j] > best:
            best, arg = float(sc[j]), (i, i + j)
    return best, arg, pre


def support_interval(pos, state, best, arg, tol=2.0):
    """Positions for which some breakpoint pair scores within tol of best."""
    n = len(state)
    pre = np.concatenate([[0], np.cumsum(state)])
    total = pre[-1]
    lo_ok, hi_ok = [], []
    for i in range(n + 1):
        inside = pre[i:] - pre[i]
        sc = 2 * inside - total
        ok = np.where(sc >= best - tol)[0]
        if ok.size:
            lo_ok.append(i)
            hi_ok.extend((i + ok).tolist())
    if not lo_ok:
        return None
    def coord(k):
        if k <= 0:
            return int(pos[0])
        if k >= len(pos):
            return int(pos[-1])
        return int(pos[k])
    return ((coord(min(lo_ok)), coord(max(lo_ok))),
            (coord(min(hi_ok)), coord(max(hi_ok))))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    aligner = Align.PairwiseAligner(mode="global", match_score=1,
                                    mismatch_score=-1, open_gap_score=-5,
                                    extend_gap_score=-0.5)

    groups = collections.defaultdict(list)
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        g = f.stem.split("__")[0]
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if rot:
            groups["KG5" if g == "KG6" else g].append(rot)
    cons = {g: consensus(v) for g, v in groups.items()}

    refs = {}
    for r in SeqIO.parse(str(EXT), "fasta"):
        rot = rotate(str(r.seq))
        if rot:
            refs[r.id.split()[0]] = rot

    rows, detail = [], {}
    for q in ("KG4", "REC"):
        query = cons[q]
        proj = {a: project(query, refs[a], aligner) for a in list(MAJOR) + list(MINOR)}

        maj = max(MAJOR, key=lambda a: identity(query, proj[a], 0, CAND[0]))
        mino = max(MINOR, key=lambda a: identity(query, proj[a], *CAND))
        print(f"\n=== {q} ===")
        print(f"  major parent {MAJOR[maj]:22s} "
              f"outside-region identity {identity(query, proj[maj], 0, CAND[0])*100:.2f}%")
        print(f"  minor parent {MINOR[mino]:22s} "
              f"inside-region identity  {identity(query, proj[mino], *CAND)*100:.2f}%",
              flush=True)

        P, M = proj[maj], proj[mino]
        pos, state = [], []
        for i, (qq, pp, mm) in enumerate(zip(query, P, M)):
            if "-" in (qq, pp, mm) or pp == mm:
                continue
            if qq == pp:
                pos.append(i); state.append(-1)
            elif qq == mm:
                pos.append(i); state.append(+1)
        pos, state = np.array(pos), np.array(state, dtype=float)
        print(f"  informative sites: {len(pos)}  "
              f"(matching minor: {int((state > 0).sum())})", flush=True)

        best, arg, _ = best_two_breakpoints(pos, state)
        i, j = arg
        bp1 = int(pos[i]) if i < len(pos) else int(pos[-1])
        bp2 = int(pos[j - 1]) if 0 < j <= len(pos) else int(pos[-1])
        si = support_interval(pos, state, best, arg)

        perm = []
        for _ in range(N_PERM):
            s = rng.permutation(state)
            b, _a, _p = best_two_breakpoints(pos, s)
            perm.append(b)
        perm = np.array(perm)
        p = float((perm >= best).sum() + 1) / (N_PERM + 1)

        print(f"  breakpoints: {bp1} and {bp2}   (score {best:.0f}, "
              f"permutation p = {p:.4f})")
        if si:
            print(f"  support interval: {si[0][0]}-{si[0][1]} and "
                  f"{si[1][0]}-{si[1][1]}")
        rows.append({
            "query": q, "major_parent": MAJOR[maj], "minor_parent": MINOR[mino],
            "n_informative": len(pos),
            "breakpoint_1": bp1, "breakpoint_2": bp2,
            "support_1_lo": si[0][0] if si else "", "support_1_hi": si[0][1] if si else "",
            "support_2_lo": si[1][0] if si else "", "support_2_hi": si[1][1] if si else "",
            "score": best, "perm_p": round(p, 5),
            "perm_max": round(float(perm.max()), 1),
        })
        detail[q] = {"positions": pos.tolist(), "state": state.tolist()}

    with open(OUT_DIR / "breakpoints.tsv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "informative_sites.json").write_text(
        json.dumps(detail), encoding="utf8")
    (OUT_DIR / "summary.json").write_text(json.dumps(
        {"method": "maximum-agreement two-breakpoint scan over informative "
                    "sites; support interval within 2 sites of the maximum; "
                    f"{N_PERM}-permutation test",
         "candidate_region": CAND, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf8")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
