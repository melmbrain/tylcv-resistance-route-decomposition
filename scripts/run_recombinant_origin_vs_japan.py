"""Why KG4 + REC are a recombinant lineage and not a new strain.

Three questions are answered in one pass, all on the same alignment scale:

  1. Where in the genome does KG4 stop looking like TYLCV and start looking
     like honeysuckle yellow vein virus?  A windowed identity profile on KG4
     coordinates, against the putative major parent (TYLCV-Mild), the other
     reference strain (TYLCV-IL) and the putative minor parent (HYVV).

  2. Do the Japanese TYLCV-Mld x HYVV recombinants reported by Nakajima et al.
     (Phytopathology 2026;116:1508-1518) share this module, and are they the
     same strain as KG4 + REC at the 94 % begomovirus threshold?

  3. Which donor is closest to the module of each Korean group?

Rec71 (LC917502.1) and Rec103 (LC917503.1) were deposited after the local
1,691-genome library snapshot (2026-03-09), so they are fetched from NCBI.

Usage:
    python scripts/run_recombinant_origin_vs_japan.py
"""
from __future__ import annotations

import collections
import csv
import json
import urllib.request
from pathlib import Path

from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
OUT_DIR = ROOT / "results" / "strain_demarcation_2026-10"
CACHE = OUT_DIR / "external_refs.fasta"

NONA = "TAATATTAC"
BLOCK = (1950, 2650)
ITERON = (2632, 2751)
STRAIN_CUT = 0.94
WIN, STEP = 200, 25

# accession -> short label
EXT = {
    "LC917502.1": "Rec71 (JP, Aichi)",
    "LC917503.1": "Rec103 (JP, Aichi)",
    "LC202091.1": "TYLCV-Mld[JR:Mie] (JP, 2011)",
    "AF105975.1": "TYLCV-Mild",
    "MH680950.1": "TYLCV-IL",
    "AB178945.1": "HYVV (AB178945)",
    "HM164541.1": "TbLCV Korea IS4",
    "NC_029994.1": "TbLCV KH6",
    "HQ189431.1": "HYVV-DJ",
}
GROUPS = ["KG1", "KG2", "KG3", "KG4", "KG5", "KG6", "REC"]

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


def identity(a, b, aligner):
    """ICTV identity: matches over aligned positions, pairwise gap deletion."""
    aln = aligner.align(a, b)[0]
    m = n = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        n += e1 - s1
        m += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return m / n if n else 0.0


def profile_on_query(q, r, aligner, win=WIN, step=STEP):
    """Windowed identity reported on QUERY coordinates, so that profiles against
    different references share one x-axis."""
    aln = aligner.align(q, r)[0]
    ga, gb = str(aln[0]), str(aln[1])
    per = [None] * len(q)
    i = 0
    for p, c in zip(ga, gb):
        if p == "-":
            continue
        per[i] = None if c == "-" else int(p == c)
        i += 1
    out = []
    for s in range(0, len(q) - win + 1, step):
        v = [x for x in per[s:s + win] if x is not None]
        if len(v) >= win * 0.5:
            out.append((s + win // 2, sum(v) / len(v)))
    return out


def consensus(seqs):
    L = collections.Counter(len(s) for s in seqs).most_common(1)[0][0]
    seqs = [s for s in seqs if len(s) == L]
    return "".join(collections.Counter(s[i] for s in seqs).most_common(1)[0][0]
                   for i in range(L))


def fetch(accs):
    if not CACHE.exists():
        url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
               "?db=nuccore&id=" + ",".join(accs) + "&rettype=fasta&retmode=text")
        CACHE.write_bytes(urllib.request.urlopen(url, timeout=120).read())
    out = {}
    for r in SeqIO.parse(str(CACHE), "fasta"):
        rot = rotate(str(r.seq))
        if rot:
            out[r.id.split()[0]] = rot
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aligner = Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=-1,
                                    open_gap_score=-5, extend_gap_score=-0.5)

    panel = collections.defaultdict(list)
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if rot:
            panel[f.stem.split("__")[0]].append(rot)
    cons = {g: consensus(v) for g, v in panel.items() if g in GROUPS}
    print("group consensus:", {g: len(panel[g]) for g in cons}, flush=True)

    ext = fetch(list(EXT))
    missing = [a for a in EXT if a not in ext]
    if missing:
        raise SystemExit(f"could not rotate/fetch: {missing}")
    print(f"external references: {len(ext)}", flush=True)

    # ---- 1. whole-genome and module identity tables ------------------------
    rows = []
    for g in GROUPS:
        if g not in cons:
            continue
        q, qb = cons[g], cons[g][BLOCK[0]:BLOCK[1]]
        for acc, lab in EXT.items():
            r = ext[acc]
            rows.append({
                "group": g, "accession": acc, "reference": lab,
                "genome_identity": round(identity(q, r, aligner), 5),
                "module_identity": round(identity(qb, r[BLOCK[0]:BLOCK[1]], aligner), 5),
            })
        print(f"  {g} done", flush=True)
    for r in rows:
        r["same_strain_94"] = int(r["genome_identity"] >= STRAIN_CUT)

    with open(OUT_DIR / "kg_vs_japanese_recombinants.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    # ---- 2. windowed profile of KG4 and REC --------------------------------
    prof = {}
    for g in ("KG4", "REC"):
        for acc in ("AF105975.1", "MH680950.1", "AB178945.1"):
            prof[f"{g}|{acc}"] = profile_on_query(cons[g], ext[acc], aligner)
        print(f"  profile {g} done", flush=True)
    with open(OUT_DIR / "window_profile_vs_donors.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["group", "reference", "position", "identity"])
        for k, v in prof.items():
            g, acc = k.split("|")
            for pos, val in v:
                w.writerow([g, EXT[acc], pos, round(val, 5)])

    summary = {
        "block": BLOCK, "iteron": ITERON, "strain_cut": STRAIN_CUT,
        "window": WIN, "step": STEP,
        "prior_art": {
            "citation": ("Nakajima M, Shimoide M, Pohan NS, Yamasaki R, Niwa R, "
                         "Tsunoda S, Kwak M, Kil EJ, Koeda S. Phytopathology "
                         "2026;116(9):1508-1518"),
            "doi": "10.1094/PHYTO-03-26-0062-R", "pmid": "42208597",
            "note": ("Rec71/Rec103 reported as TYLCV-Mld x HYVV recombinants with "
                     "breakpoints in the intergenic region and replication-"
                     "associated genes; not present in the 2026-03-09 library "
                     "snapshot, fetched directly from NCBI here."),
        },
        "same_strain_as_japanese_recombinants": sorted(
            {r["group"] for r in rows
             if r["accession"] in ("LC917502.1", "LC917503.1") and r["same_strain_94"]}),
        "rows": rows,
    }
    (OUT_DIR / "recombinant_origin_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")

    print("\n=== whole-genome identity vs Japanese recombinants (94% = strain) ===")
    for g in GROUPS:
        sel = {r["accession"]: r for r in rows if r["group"] == g}
        if not sel:
            continue
        a = sel["LC917502.1"]["genome_identity"] * 100
        b = sel["LC917503.1"]["genome_identity"] * 100
        mark = "  <-- same strain" if max(a, b) >= 94 else ""
        print(f"  {g:4s} Rec71 {a:6.2f}%   Rec103 {b:6.2f}%{mark}")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
