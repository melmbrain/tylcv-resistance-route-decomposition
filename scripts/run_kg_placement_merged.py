"""Recompute every KG-level placement number with KG6 merged into KG5.

KG6 was an exploratory subdivision of KG5 made during this project. The two are
98.93 % identical over the whole genome and both sit inside TYLCV-Mild, and the
laboratory has since merged them, so KG5 is restored as one group of n = 61.

This script is the single source of the placement numbers used in the thesis, so
that Table 4, Figure 3, Section 3.7 and the new Section 3.10 cannot drift apart:

    * mean identity of each KG consensus to the TYLCV-IL and TYLCV-Mild
      reference classes, and the nearest single reference  -> Table 4, Figure 3A
    * internal cohesion of each class and the between-class distance -> baselines
    * identity to the Japanese recombinants and to candidate donors,
      whole genome and replication module                  -> Tables 6 and 7
    * how many IL-labelled and Mild-labelled library isolates each group
      reaches 94 % with                                     -> Section 3.10

Usage:
    python scripts/run_kg_placement_merged.py
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import re
from pathlib import Path

from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
GLOBAL_FASTA = (ROOT.parent / "02_RdRp_TYLCV_Project_Global" / "data"
                / "raw_global_1691" / "TYLCV_sequence_1691.fasta")
PLACEMENT = ROOT / "results" / "global_strain_placement_2026-08" / "summary.json"
EXT_CACHE = ROOT / "results" / "strain_demarcation_2026-10" / "external_refs.fasta"
OUT_DIR = ROOT / "results" / "kg_placement_merged_2026-10"

NONA = "TAATATTAC"
BLOCK = (1950, 2650)
CUT = 0.94
GROUPS = ["KG1", "KG2", "KG3", "KG4", "KG5", "REC"]

# KG6 was an internal subdivision of KG5 and is merged back.
MERGE = {"KG6": "KG5"}

DONORS = {
    "MH680950.1": "TYLCV-IL",
    "AF105975.1": "TYLCV-Mild",
    "AB178945.1": "HYVV AB178945",
    "HQ189431.1": "HYVV-DJ",
    "HM164541.1": "TbLCV IS4",
    "NC_029994.1": "TbLCV KH6",
}
JAPAN = {
    "LC917502.1": "Rec71",
    "LC917503.1": "Rec103",
    "LC202091.1": "TYLCV-Mld[JR:Mie]",
}

RE_IL = re.compile(r"(Israel|-\s*IL\b|\bIL\[)", re.I)
RE_MD = re.compile(r"(Mild|Mld)", re.I)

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
    aln = aligner.align(a, b)[0]
    m = n = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        n += e1 - s1
        m += sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return m / n if n else 0.0


def consensus(seqs):
    L = collections.Counter(len(s) for s in seqs).most_common(1)[0][0]
    seqs = [s for s in seqs if len(s) == L]
    return "".join(collections.Counter(s[i] for s in seqs).most_common(1)[0][0]
                   for i in range(L))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aligner = Align.PairwiseAligner(mode="global", match_score=1,
                                    mismatch_score=-1, open_gap_score=-5,
                                    extend_gap_score=-0.5)

    # ---- panel, with KG6 folded into KG5 ----------------------------------
    panel = collections.defaultdict(list)
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        g = f.stem.split("__")[0]
        g = MERGE.get(g, g)
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if rot:
            panel[g].append(rot)
    n_iso = {g: len(v) for g, v in panel.items()}
    cons = {g: consensus(v) for g, v in panel.items() if g in GROUPS}
    print("panel after merge:", n_iso, flush=True)

    # ---- reference classes from the 95-reference placement ----------------
    classes = json.loads(PLACEMENT.read_text(encoding="utf8"))["reference_classes"]
    want = {a for accs in classes.values() for a in accs}
    refs, desc = {}, {}
    il_lab, md_lab = {}, {}
    for r in SeqIO.parse(str(GLOBAL_FASTA), "fasta"):
        acc = r.id.split()[0]
        d = r.description
        need_cls = acc in want
        is_il, is_md = bool(RE_IL.search(d)), bool(RE_MD.search(d))
        need_lab = is_il != is_md
        if not (need_cls or need_lab):
            continue
        rot = rotate(str(r.seq))
        if not rot:
            continue
        if need_cls:
            refs[acc] = rot
            desc[acc] = d
        if need_lab:
            (il_lab if is_il else md_lab)[acc] = rot
    print(f"class refs {len(refs)}, IL-labelled {len(il_lab)}, "
          f"Mild-labelled {len(md_lab)}", flush=True)

    ext = {}
    for r in SeqIO.parse(str(EXT_CACHE), "fasta"):
        rot = rotate(str(r.seq))
        if rot:
            ext[r.id.split()[0]] = rot

    IL = [a for a in classes["TYLCV-IL"] if a in refs]
    MD = [a for a in classes["TYLCV-Mild"] if a in refs]

    # ---- baselines ---------------------------------------------------------
    def mean_within(accs):
        v = [identity(refs[accs[i]], refs[accs[j]], aligner)
             for i in range(len(accs)) for j in range(i + 1, len(accs))]
        return sum(v) / len(v)

    def mean_between(a1, a2):
        v = [identity(refs[x], refs[y], aligner) for x in a1 for y in a2]
        return sum(v) / len(v)

    base = {
        "IL_internal_cohesion": round(mean_within(IL), 4),
        "Mild_internal_cohesion": round(mean_within(MD), 4),
        "IL_to_Mild_distance": round(mean_between(IL, MD), 4),
    }
    print("baselines:", base, flush=True)

    # ---- Table 4 / Figure 3A ----------------------------------------------
    t4 = []
    for g in GROUPS:
        q = cons[g]
        v_il = [identity(q, refs[a], aligner) for a in IL]
        v_md = [identity(q, refs[a], aligner) for a in MD]
        allref = {a: identity(q, refs[a], aligner) for a in refs}
        near = max(allref, key=allref.get)
        mean_il, mean_md = sum(v_il) / len(v_il), sum(v_md) / len(v_md)
        placement = ("inside TYLCV-IL" if mean_il >= base["IL_internal_cohesion"] - 0.01
                     else "inside TYLCV-Mild"
                     if mean_md >= base["Mild_internal_cohesion"] - 0.01
                     else "neither reference class")
        t4.append({
            "group": g, "n": n_iso[g],
            "nearest_reference": near, "nearest_desc": desc[near][:70],
            "nearest_identity": round(allref[near], 4),
            "mean_vs_IL": round(mean_il, 4), "mean_vs_Mild": round(mean_md, 4),
            "placement": placement,
        })
        print(f"  {g:4s} n={n_iso[g]:3d}  IL {mean_il:.4f}  Mild {mean_md:.4f}  "
              f"near {near} {allref[near]:.4f}  -> {placement}", flush=True)

    # ---- label-level reachability (Section 3.10) ---------------------------
    reach = {}
    for g in GROUPS:
        q = cons[g]
        hi = sum(1 for a in il_lab if identity(q, il_lab[a], aligner) >= CUT)
        hm = sum(1 for a in md_lab if identity(q, md_lab[a], aligner) >= CUT)
        reach[g] = {"IL_hits": hi, "IL_total": len(il_lab),
                    "Mild_hits": hm, "Mild_total": len(md_lab)}
        print(f"  {g:4s} reaches IL {hi}/{len(il_lab)}, Mild {hm}/{len(md_lab)}",
              flush=True)

    # ---- Tables 6 and 7 ----------------------------------------------------
    t6, t7 = [], []
    for g in GROUPS:
        q, qb = cons[g], cons[g][BLOCK[0]:BLOCK[1]]
        row6 = {"group": g}
        for acc, lab in DONORS.items():
            row6[lab] = round(identity(qb, ext[acc][BLOCK[0]:BLOCK[1]], aligner) * 100, 2)
        t6.append(row6)
        row7 = {"group": g}
        for acc, lab in JAPAN.items():
            row7[lab] = round(identity(q, ext[acc], aligner) * 100, 2)
        row7["reading"] = ("same strain"
                           if max(row7[v] for v in JAPAN.values()) >= CUT * 100
                           else "below threshold")
        t7.append(row7)
        print(f"  {g} tables done", flush=True)

    for name, rows in (("table4_placement.tsv", t4),
                       ("table6_module_donors.tsv", t6),
                       ("table7_vs_japanese.tsv", t7)):
        with open(OUT_DIR / name, "w", newline="", encoding="utf8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    (OUT_DIR / "summary.json").write_text(json.dumps({
        "merge": MERGE, "n_isolates": n_iso, "strain_cut": CUT,
        "block": BLOCK, "baselines": base,
        "table4": t4, "label_reachability": reach,
        "table6_module_vs_donors": t6, "table7_vs_japanese": t7,
    }, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
