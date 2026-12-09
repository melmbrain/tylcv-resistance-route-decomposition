# TYLCV resistance route decomposition

Analysis scripts and curated result assets for the master's thesis

> **A Recombinant Replication-Associated Region Delimits a Distinct Tomato Yellow Leaf Curl Virus Strain in Korea and Japan**
> Jaeseong Yoon, Department of Integrative Biotechnology, Graduate School, Sungkyunkwan University
> Supervised by Prof. Sukchan Lee

## Scope

**This study is computational throughout.** Every number in the thesis and in this
repository is derived from published sequence records and from the analyses in
`scripts/`. No wet-lab result is reported here. Where the thesis refers to an assay
as in progress, that assay is outside the scope of the work and no outcome is claimed.

Phenotype values quoted in the thesis (Table 9) are reproduced from the published
literature and are not measurements made in this study.

## Layout

| Path | Contents |
|---|---|
| `scripts/` | Analysis scripts that produce everything under `results/` |
| `scripts/figures/` | Figure generators |
| `results/` | Result folders backing the thesis tables, one folder per analysis |
| `results/table_sources/` | Flat table files used directly by thesis tables |
| `figures/` | The nine thesis figures, named by thesis figure number |
| `supplementary/` | Supplementary Data S1-S4 |
| `model/inputs/` | Model input matrices and feature metadata |
| `model/support/` | Model selection, cross-validation design and attribution summaries |

`PROVENANCE.md` maps every thesis table and figure to the file it came from. Read it
before quoting any number from this repository.

## Reproducing

Scripts are plain Python and expect to be run from the repository root. Each writes
into its own dated folder under `results/`. The dated folder names are part of the
provenance record: a rerun that writes a new date does not replace the folder the
thesis cites.

## Panel sizes

Two panel definitions appear in this work and they are not interchangeable.

- **211 isolates** — the supervised Korean panel. Thesis Table 1 and the route-calling
  framework use this panel.
- **194 complete genomes** — the subset carrying full-length genomes. The model layer
  (thesis Figure 2, Table 2) is built on this subset.

Mixing the two silently changes per-group counts. `PROVENANCE.md` records which panel
each artifact belongs to.

## Superseded analyses

Earlier runs of the same analyses exist in the working project and are **not** included
here, because their values differ from the thesis. In particular, any
`global_strain_placement_2026-08` or `strain_demarcation` output predates the group
merge and the rotation correction and disagrees with thesis Table 3.

## Manuscript

A manuscript based on this work is in preparation. This repository is the
accompanying code and data record and is versioned so that a release can be
cited directly. A DOI can be minted for any release through Zenodo if a
DOI-backed archival record is required.

Nothing in this repository should be read as a published finding until the
corresponding manuscript appears.

## Citing

Please cite the repository release you used. `CITATION.cff` carries the
metadata, and GitHub renders it under **Cite this repository**.

## Licence

Two licences apply, which is the usual arrangement for a code-and-data record.

| Part | Licence |
|---|---|
| Software in `scripts/` | MIT - see `LICENSE` |
| Everything else: `results/`, `figures/`, `supplementary/`, `model/`, documentation | CC BY 4.0 - see `LICENSE-DATA.md` |

Both permit reuse with attribution, which satisfies the data and code
availability policies of the open-access journals this work is aimed at.

Sequence records retrieved from GenBank remain subject to the terms of their
original submitters and of the NCBI; accession numbers are listed in
`results/table_sources/submission_isolate_accession_manifest.tsv`.

## Paths

Scripts refer to inputs by repository-relative paths. A few scripts read
material that lives outside this repository in the original working tree;
those appear as `EXTERNAL_WORKSPACE/...` and are not required to reproduce the
tables and figures listed in `PROVENANCE.md`.
