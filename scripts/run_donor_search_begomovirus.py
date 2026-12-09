"""Which begomovirus is the actual donor of the KG4 and REC recombinant region?

The donors used so far -- honeysuckle yellow vein virus and tobacco leaf curl
virus -- were picked because they are the species reported to recombine with
TYLCV in East Asia. That is a prior, not a search. This screens the exchanged
region against every Begomovirus RefSeq genome so the assignment rests on the
data, and in particular so that TYLCV-Sardinia, the partner in the well known
IS76 recombinants, is given a fair chance.

The query is positions 2,180 to 2,751 of the rotated genome, which is C4 start
to iteron end. That interval sits well inside the exchanged segment of both
groups, so it is not contaminated by the breakpoint region.

Usage:
    python scripts/run_donor_search_begomovirus.py
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
OUT_DIR = ROOT / "results" / "donor_search_2026-10"
CACHE = OUT_DIR / "begomovirus_refseq.fasta"

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
QUERY = "Begomovirus[Organism] AND srcdb_refseq[PROP] AND 2400:3000[SLEN]"
REGION = (2180, 2751)
NONA = "TAATATTAC"
MERGE = {"KG6": "KG5"}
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


def identity(a, b, aligner):
    aln = aligner.align(a, b)[0]
    m = n = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        n += e1 - s1
        m += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return m / n if n else 0.0


def fetch_refseqs():
    if CACHE.exists():
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    url = (EUTILS + "esearch.fcgi?db=nuccore&retmode=json&retmax=1000&term="
           + urllib.parse.quote(QUERY))
    ids = json.loads(urllib.request.urlopen(url, timeout=120).read())
    ids = ids["esearchresult"]["idlist"]
    print(f"RefSeq hits: {len(ids)}", flush=True)
    with open(CACHE, "wb") as fh:
        for i in range(0, len(ids), 150):
            chunk = ids[i:i + 150]
            u = (EUTILS + "efetch.fcgi?db=nuccore&rettype=fasta&retmode=text"
                 "&id=" + ",".join(chunk))
            fh.write(urllib.request.urlopen(u, timeout=240).read())
            print(f"  fetched {min(i + 150, len(ids))}/{len(ids)}", flush=True)
            time.sleep(0.4)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fetch_refseqs()
    aligner = Align.PairwiseAligner(mode="global", match_score=1,
                                    mismatch_score=-1, open_gap_score=-5,
                                    extend_gap_score=-0.5)

    groups = collections.defaultdict(list)
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        g = MERGE.get(f.stem.split("__")[0], f.stem.split("__")[0])
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if rot and len(rot) > REGION[1]:
            groups[g].append(rot)
    q = {g: consensus(v)[REGION[0]:REGION[1]] for g, v in groups.items()}
    print(f"queries: {sorted(q)}  region {REGION[0]}-{REGION[1]}", flush=True)

    refs, desc, skipped = {}, {}, 0
    for r in SeqIO.parse(str(CACHE), "fasta"):
        rot = rotate(str(r.seq))
        if rot is None or len(rot) <= REGION[1]:
            skipped += 1
            continue
        acc = r.id.split()[0]
        refs[acc] = rot[REGION[0]:REGION[1]]
        desc[acc] = r.description
    print(f"usable references: {len(refs)}  (skipped {skipped})", flush=True)

    rows = []
    for g in ("KG4", "REC", "KG1", "KG5"):
        if g not in q:
            continue
        scored = []
        for acc, seg in refs.items():
            scored.append((identity(q[g], seg, aligner), acc))
        scored.sort(reverse=True)
        print(f"\n=== {g}: top donors over {REGION[0]}-{REGION[1]} ===")
        for v, acc in scored[:10]:
            sp = desc[acc].split(",")[0]
            sp = sp.split(" ", 1)[1] if " " in sp else sp
            print(f"   {v * 100:6.2f}%  {acc:12s} {sp[:62]}")
        for v, acc in scored:
            rows.append({"query": g, "reference": acc,
                         "identity": round(v * 100, 3),
                         "description": desc[acc][:110]})

    with open(OUT_DIR / "donor_search.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows([r for r in rows if r["identity"] >= 70])
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
