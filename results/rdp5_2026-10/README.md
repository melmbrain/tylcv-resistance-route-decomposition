# RDP4 / RDP5 input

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
