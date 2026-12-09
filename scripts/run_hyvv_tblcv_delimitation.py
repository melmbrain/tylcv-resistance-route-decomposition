"""Does the HYVV / TbLCV naming correspond to anything?

The thesis says KG4's exchanged core is closest to honeysuckle yellow vein
virus and REC's to tobacco leaf curl virus, and concludes from the difference
that the two groups acquired the region separately.  That conclusion only
holds if the two names denote separable groups.  They may not: the East Asian
clade also contains honeysuckle yellow vein *mosaic* virus, tobacco leaf curl
Japan virus and tobacco leaf curl Kochi virus, and the RefSeq screen already
ranks a *mosaic* virus top for KG4.

So: pull every full genome carrying one of those names, cluster them on
genome-wide pairwise identity under the begomovirus rules (91 % species,
94 % strain, gaps deleted), and ask whether the labels track the clusters.
Then re-score the KG4 and REC exchanged cores against the clusters rather
than against the names.

Usage:
    python run_hyvv_tblcv_delimitation.py
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from Bio import Align

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "hyvv_tblcv_delimitation_2026-10"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "genomes.json"

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NONA = "TAATATTAC"

# the East Asian tobacco leaf curl Japan virus complex, by every name it goes
# under, plus TYLCV references for scale
QUERIES = {
    "HYVV": '"honeysuckle yellow vein virus"[Organism]',
    "HYVMV": '"honeysuckle yellow vein mosaic virus"[Organism]',
    "TbLCV": '"tobacco leaf curl virus"[Organism]',
    "TbLCJV": '"tobacco leaf curl Japan virus"[Organism]',
    "TbLCKoV": '"tobacco leaf curl Kochi virus"[Organism]',
}
LEN_LO, LEN_HI = 2600, 2900


def eutils(path: str, **params) -> str:
    params.setdefault("tool", "tylcv-thesis")
    url = f"{EUTILS}/{path}?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read().decode("utf8", "replace")
        except Exception as e:
            if attempt == 3:
                raise
            print(f"    retry {attempt + 1}: {type(e).__name__}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError


def fetch() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf8"))
    out = {}
    for tag, term in QUERIES.items():
        q = f"{term} AND {LEN_LO}:{LEN_HI}[Sequence Length]"
        ids = re.findall(r"<Id>(\d+)</Id>",
                         eutils("esearch.fcgi", db="nuccore", term=q,
                                retmax=400))
        print(f"  {tag:8s} {len(ids)} accessions")
        if not ids:
            continue
        time.sleep(0.4)
        fa = eutils("efetch.fcgi", db="nuccore", id=",".join(ids),
                    rettype="fasta", retmode="text")
        for block in fa.split("\n>"):
            block = block.lstrip(">").strip()
            if not block:
                continue
            head, *rest = block.split("\n")
            acc = head.split()[0]
            seq = "".join(rest).upper().replace("U", "T")
            if LEN_LO <= len(seq) <= LEN_HI:
                out[acc] = {"tag": tag, "desc": head, "seq": seq}
        time.sleep(0.4)
    CACHE.write_text(json.dumps(out), encoding="utf8")
    return out


def rc(s: str) -> str:
    return s.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def rotate(seq: str):
    for cand in (seq, rc(seq)):
        dbl = cand + cand
        i = dbl.find(NONA)
        if 0 <= i < len(cand):
            return dbl[i:i + len(cand)]
    return None


def make_aligner():
    a = Align.PairwiseAligner()
    a.mode = "global"
    a.match_score = 1
    a.mismatch_score = -1
    a.open_gap_score = -5
    a.extend_gap_score = -0.5
    return a


def identity(a: str, b: str, aligner) -> float:
    """Gap-deleted pairwise identity, the begomovirus convention."""
    aln = aligner.align(a, b)[0]
    m = n = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        n += e1 - s1
        m += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return 100.0 * m / n if n else 0.0


def single_link(names, D, cut):
    """Cluster by the begomovirus rule: joined if identity >= cut."""
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            if D[i, j] >= cut:
                ra, rb = find(a), find(names[j])
                if ra != rb:
                    parent[ra] = rb
    groups = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    return list(groups.values())


def main():
    print("fetching")
    data = fetch()
    rot = {}
    for acc, rec in data.items():
        r = rotate(rec["seq"])
        if r:
            rot[acc] = r
    print(f"{len(rot)} of {len(data)} genomes rotated to the nonanucleotide")

    names = sorted(rot)
    aligner = make_aligner()
    n = len(names)
    D = np.zeros((n, n))
    print(f"computing {n * (n - 1) // 2} pairwise identities")
    for i in range(n):
        for j in range(i + 1, n):
            v = identity(rot[names[i]], rot[names[j]], aligner)
            D[i, j] = D[j, i] = v
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{n}")
    np.fill_diagonal(D, 100.0)
    np.save(OUT / "identity_matrix.npy", D)
    (OUT / "names.json").write_text(
        json.dumps([{"acc": a, "tag": data[a]["tag"],
                     "desc": data[a]["desc"]} for a in names]),
        encoding="utf8")

    for cut, label in ((91.0, "species"), (94.0, "strain")):
        groups = single_link(names, D, cut)
        groups.sort(key=len, reverse=True)
        print(f"\n=== {label} level, {cut} % : {len(groups)} groups")
        for gi, g in enumerate(groups, 1):
            tags = {}
            for a in g:
                tags[data[a]["tag"]] = tags.get(data[a]["tag"], 0) + 1
            idx = [names.index(a) for a in g]
            sub = D[np.ix_(idx, idx)]
            off = sub[np.triu_indices(len(g), 1)]
            rng = f"{off.min():.2f}-{off.max():.2f}" if len(off) else "-"
            comp = " ".join(f"{k}:{v}" for k, v in
                            sorted(tags.items(), key=lambda x: -x[1]))
            print(f"  G{gi:<2d} n={len(g):<3d} [{rng:>13s}]  {comp}")
            if len(g) <= 12:
                for a in g:
                    print(f"        {a:14s} {data[a]['tag']:8s} "
                          f"{data[a]['desc'][:62]}")

    # how well do the two focal names separate?
    print("\n=== HYVV vs TbLCV, name against sequence ===")
    for A, B in (("HYVV", "TbLCV"), ("HYVV", "HYVMV"), ("TbLCV", "TbLCJV")):
        ia = [k for k, a in enumerate(names) if data[a]["tag"] == A]
        ib = [k for k, a in enumerate(names) if data[a]["tag"] == B]
        if not ia or not ib:
            print(f"  {A} vs {B}: one side empty")
            continue
        within_a = D[np.ix_(ia, ia)][np.triu_indices(len(ia), 1)]
        within_b = D[np.ix_(ib, ib)][np.triu_indices(len(ib), 1)]
        between = D[np.ix_(ia, ib)].ravel()
        def rep(x):
            return f"{x.mean():.2f} ({x.min():.2f}-{x.max():.2f})" if len(x) \
                else "n/a"
        print(f"  {A}(n={len(ia)}) vs {B}(n={len(ib)})")
        print(f"     within {A}: {rep(within_a)}")
        print(f"     within {B}: {rep(within_b)}")
        print(f"     between  : {rep(between)}")
        if len(between):
            print(f"     between pairs at or above 91 %: "
                  f"{(between >= 91).sum()}/{between.size}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
