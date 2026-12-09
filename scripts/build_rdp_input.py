"""Build aligned FASTA files for RDP4 / RDP5.

RDP needs an alignment, and no aligner is installed here, so one is built
reference-guided: every sequence is aligned pairwise to a reference, then the
columns are assembled so that insertions relative to the reference get their
own columns rather than being discarded. For a collinear 2.7 kb begomovirus
genome that is a faithful alignment; the few indels are short.

Two files are produced because RDP is used differently in each case:

    rdp_input_consensus.fas   group consensus sequences plus every candidate
                              parent. Small and fast, good for a first pass
                              and for reading the event table.

    rdp_input_isolates.fas    all 194 panel genomes plus the same references.
                              This is the run to report: RDP's methods gain
                              power from many sequences, and per-isolate
                              breakpoints show whether the event is shared.

Sequence names are kept short and alphanumeric because RDP truncates long
names and dislikes punctuation.

Usage:
    python scripts/build_rdp_input.py
"""
from __future__ import annotations

import collections
import re
from pathlib import Path

from Bio import Align, SeqIO

ROOT = Path(__file__).resolve().parent.parent
PANEL_DIR = ROOT / "results" / "kg_strain_analysis" / "genomes"
EXT = ROOT / "results" / "strain_demarcation_2026-10" / "external_refs.fasta"
OUT_DIR = ROOT / "results" / "rdp_input_2026-10"

NONA = "TAATATTAC"
REF_FOR_ALIGNMENT = "MH680950.1"

REFS = {
    # TYLCV side
    "MH680950.1": "TYLCV_IL_MH680950",
    "AF105975.1": "TYLCV_Mild_AF105975",
    "LC202091.1": "TYLCV_Mld_Mie_LC202091",
    "LC917502.1": "JP_Rec71_LC917502",
    "LC917503.1": "JP_Rec103_LC917503",
    # donor candidates, ranked by the 724-genome RefSeq screen over 2180-2751
    "AB178945.1": "HYVV_FK1_AB178945",
    "HM164541.1": "TbLCV_IS4_HM164541",
    "NC_029994.1": "TbLCV_KH6_NC029994",
    "HQ189431.1": "HYVV_DJ_HQ189431",
    "NC_008793.1": "HYVMV_Kagoshima_NC008793",
    "NC_003609.1": "HYVMV_NC003609",
    "NC_004641.1": "TbLCV_Kochi_NC004641",
    "NC_043120.1": "EpYVV_Suya_NC043120",
    # negative control: the IS76 partner, which the screen did not rank
    "NC_003828.1": "TYLCSV_NC003828",
    # outgroup, as used by Bupi et al. 2023: a begomovirus not infecting tomato
    "NC_004650.1": "OUTGROUP_SPLCV_NC004650",
}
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


def _aln_identity(a, b):
    """Identity over positions where neither sequence is a gap."""
    m = n = 0
    for x, y in zip(a, b):
        if x == "-" or y == "-":
            continue
        n += 1
        m += x == y
    return m / n if n else 0.0


def pair_to_ref(ref, seq, aligner):
    """Return (per_ref_base, insertions) for seq against ref.

    per_ref_base[i] is the base aligned to ref position i, or '-'.
    insertions[i] is the string inserted immediately after ref position i.
    """
    per = ["-"] * len(ref)
    ins = collections.defaultdict(str)
    aln = aligner.align(ref, seq)[0]
    blocks = list(zip(*aln.aligned))
    for (s1, e1), (s2, e2) in blocks:
        per[s1:e1] = list(seq[s2:e2])
    for (a, b) in zip(blocks, blocks[1:]):
        (_, e1), (_, e2) = a
        (s1n, _), (s2n, _) = b
        if s2n > e2:                      # bases in seq with no ref partner
            ins[e1 - 1] += seq[e2:s2n]
    return per, ins


def build_msa(named, aligner, ref_name):
    ref = named[ref_name]
    rows, inserts = {}, {}
    for name, seq in named.items():
        per, ins = pair_to_ref(ref, seq, aligner)
        rows[name] = per
        inserts[name] = ins
    widths = collections.defaultdict(int)
    for ins in inserts.values():
        for i, s in ins.items():
            widths[i] = max(widths[i], len(s))
    out = {}
    for name in named:
        buf = []
        per, ins = rows[name], inserts[name]
        for i in range(len(ref)):
            buf.append(per[i])
            if widths.get(i):
                s = ins.get(i, "")
                buf.append(s + "-" * (widths[i] - len(s)))
        out[name] = "".join(buf)
    L = {len(v) for v in out.values()}
    assert len(L) == 1, f"ragged alignment: {L}"
    return out, L.pop()


def write_fasta(path, aln):
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        for name, seq in aln.items():
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i:i + 60] + "\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aligner = Align.PairwiseAligner(mode="global", match_score=1,
                                    mismatch_score=-1, open_gap_score=-5,
                                    extend_gap_score=-0.5)

    refs = {}
    for r in SeqIO.parse(str(EXT), "fasta"):
        acc = r.id.split()[0]
        if acc in REFS:
            rot = rotate(str(r.seq))
            if rot:
                refs[REFS[acc]] = rot
    missing = [v for v in REFS.values() if v not in refs]
    if missing:
        raise SystemExit(f"missing references: {missing}")

    panel, groups = {}, collections.defaultdict(list)
    for f in sorted(PANEL_DIR.glob("*.fasta")):
        g = MERGE.get(f.stem.split("__")[0], f.stem.split("__")[0])
        rot = rotate("".join(l.strip() for l in open(f) if not l.startswith(">")))
        if not rot:
            continue
        iso = re.sub(r"[^A-Za-z0-9]", "", f.stem.split("__", 1)[1])[:14]
        panel[f"{g}_{iso}"] = rot
        groups[g].append(rot)
    cons = {f"{g}_consensus": consensus(v) for g, v in sorted(groups.items())}
    print(f"panel {len(panel)}, groups {len(cons)}, references {len(refs)}",
          flush=True)

    ref_name = REFS[REF_FOR_ALIGNMENT]

    # A dereplicated panel is the file to actually run. RDP scans sequence
    # triplets, so 194 genomes many of which are above 99.5 % identical cost
    # hours and return the same event dozens of times. Collapsing them at
    # 99.5 % leaves every group with several representatives.
    def derep(seqs, cut=0.995):
        keep = {}
        for name, s in seqs.items():
            if not any(_aln_identity(s, k) >= cut for k in keep.values()):
                keep[name] = s
        return keep

    reps = derep(panel)
    by_group = collections.Counter(k.split("_")[0] for k in reps)
    print(f"representatives at 99.5 %: {len(reps)}  {dict(sorted(by_group.items()))}",
          flush=True)

    sets = {
        "rdp_input_representatives.fas": {**reps, **refs},
        "rdp_input_consensus.fas": {**cons, **refs},
        "rdp_input_isolates.fas": {**panel, **refs},
    }
    for fn, named in sets.items():
        if ref_name not in named:
            named = {**named, ref_name: refs[ref_name]}
        aln, L = build_msa(named, aligner, ref_name)
        write_fasta(OUT_DIR / fn, aln)
        gaps = sum(s.count("-") for s in aln.values())
        print(f"  {fn:28s} {len(aln):4d} seqs x {L} cols  "
              f"({100 * gaps / (len(aln) * L):.2f} % gap)", flush=True)

    (OUT_DIR / "README.md").write_text(README, encoding="utf8")
    print(f"\nwrote {OUT_DIR}")


README = """# RDP4 / RDP5 input

Two aligned FASTA files, both rotated so that position 1 is the first base of
the nonanucleotide TAATATTAC, the replication origin.

| file | sequences | use |
|---|---|---|
| **`rdp_input_representatives.fas`** | **89** = 74 panel representatives + 15 references | **run this one** |
| `rdp_input_consensus.fas` | 21 = 6 group consensus + 15 references | one-minute sanity check |
| `rdp_input_isolates.fas` | 209 = all 194 panel genomes + 15 references | only if a reviewer asks for the full panel |

Run the representatives file. RDP scans sequence triplets, so the full 209
costs hours and reports the same event dozens of times over near-identical
Korean genomes. Collapsing the panel at 99.5 % identity leaves 74 sequences
with every group still multiply represented (KG1 6, KG2 4, KG3 18, KG4 24,
KG5 12, REC 10), which is what RDP needs: several independent members per
group, not many copies of one.

Nothing has to be selected inside RDP. It is not a program where you nominate
parents; it scans every triplet and reports which sequence is recombinant and
which two are its major and minor parents. The 15 references are in the file
so that the true donor is available for it to find. Open the file and run a
full exploratory scan.

## Reference set

Chosen by a screen of the exchanged region (positions 2,180 to 2,751) against
all 724 Begomovirus RefSeq genomes, not by prior expectation
(`scripts/run_donor_search_begomovirus.py`).

TYLCV side: TYLCV-IL MH680950, TYLCV-Mild AF105975, TYLCV-Mld[JR:Mie]
LC202091, and the Japanese recombinants Rec71 LC917502 and Rec103 LC917503.

Donor candidates, with identity over 2,180-2,751:

| reference | KG4 | REC |
|---|---|---|
| TbLCV KH6 NC_029994 | 86.9 | **97.5** |
| HYVV DJ HQ189431 | 86.2 | **97.0** |
| HYVV FK1 AB178945 | **96.6** | 85.0 |
| TbLCV IS4 HM164541 | **96.6** | 84.6 |
| HYVMV Kagoshima NC_008793 | 93.0 | 82.5 |
| HYVMV NC_003609 | 87.5 | 92.1 |
| TbLCV Kochi NC_004641 | 90.7 | 79.7 |
| EpYVV Suya NC_043120 | 85.0 | 90.8 |

The species labels in that table do not track relatedness: TbLCV KH6 and
HYVV DJ are 96.7 per cent identical to each other over the whole genome, and
HYVV FK1 and HYVMV are 95.6 per cent, both above the 91 per cent species
threshold. The donor is best described as the East Asian HYVV / HYVMV / TbLCV
complex, with KG4 and REC drawing on different lineages inside it.

`TYLCSV_NC003828` is included as a negative control. It is the partner in the
well known IS76 recombinants, and the screen did not rank it anywhere near the
top for either group, so if RDP assigns it as a minor parent that is a warning
sign about the run rather than a result.

`OUTGROUP_SPLCV_NC004650` is sweet potato leaf curl virus, a begomovirus that
does not infect tomato, used as the outgroup by Bupi et al. 2023 for the same
panel. It sits at 64.6 per cent identity to TYLCV-IL, outside the donors at
72 to 73 per cent, which is where an outgroup should be. If it makes the
alignment awkward it can simply be excluded inside RDP.

## Settings

* **Options > General > Sequences are circular** - this one matters. The
  breakpoint estimate puts one of the two breakpoints at or beyond the origin
  in both groups, and without this setting RDP cannot see it. The earlier
  failure to find a breakpoint for REC may have had this cause.
* **List events detected by at least 3 methods**, Bonferroni on, p < 0.05
* Run RDP, GENECONV, BootScan, MaxChi, Chimaera, SiScan and 3Seq at default
  window settings, then **Disentangle overlapping signals**
* If RDP offers to realign, accept: the alignment here is reference-guided
  against MH680950 because no aligner was installed on the analysis machine

## What to compare against

`scripts/run_breakpoint_estimation.py` gives, by maximum agreement over
informative sites with a 1,000-permutation test:

| query | major parent | minor parent | breakpoint | support | p |
|---|---|---|---|---|---|
| KG4 | TYLCV-IL | HYVV FK1 | 2,127 | 2,108-2,128 | 0.001 |
| REC | TYLCV-Mild | TbLCV KH6 | 2,067 | 2,060-2,083 | 0.001 |

Both place the second breakpoint at or beyond the origin, and the two support
intervals do not overlap, so the two groups did not inherit one event. If RDP
agrees on the interior breakpoint and the parent assignment, Section 3.10 can
cite RDP instead of the in-house estimator.

Note that Section 2.12 reports an earlier four-statistic test that found no
breakpoint for REC. That run built parent consensuses from the Korean groups
themselves; the parents here are external, which is the design fault being
corrected.
"""


if __name__ == "__main__":
    main()
