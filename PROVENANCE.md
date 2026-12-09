# Provenance

Every thesis table and figure, and the file it came from. Paths are relative to this
repository root.

## Tables

| Thesis table | Source |
|---|---|
| Table 1. Panel composition (211 isolates) | `results/table_sources/table1_korean_panel_summary_211panel.tsv`, derived from `results/kg_211_update_2026-06-02/kg_211_update_summary.json` |
| Table 2. Selected model metrics | `results/table_sources/table2_selected_model_metrics.tsv` (194-genome model layer; see `model/support/`) |
| Table 3. Lineage placement against 95 references | `results/kg_placement_merged_2026-10/table4_placement.tsv` with `summary.json` |
| Table 4. C4 dN/dS on the three-way split | `results/dnds_decomposition_2026-10/dnds_decomposition.tsv` |
| Table 5. Identity of the exchanged core | `results/donor_rescore_2026-10/donor_rescore.tsv` (clade rescore) and `results/donor_search_2026-10/donor_search.tsv` (RefSeq screen) |
| Table 6. Recombination events from RDP5 | `results/rdp5_2026-10/rdp_input_representativesRecIDTests.csv`; input built by `results/rdp_input_2026-10/`; independent estimate in `results/breakpoint_estimation_2026-10/` |
| Table 7. Identity to Japanese recombinants | `results/kg_placement_merged_2026-10/table7_vs_japanese.tsv` |
| Table 8. C4 dN/dS inside the KG4 + REC arm | `results/dnds_decomposition_2026-10/` (KG4 400 pairs, REC 105, cross 400) |
| Table 9. Resistance phenotypes | **Published literature, not computed here.** Severity and Ty readings are reproduced from the cited reports. |
| Table 10. Groups at the 94 % threshold | Upper block (330 genomes): `results/unsupervised_strain_clusters_2026-10/clusters.json`. Lower block (1,199): `results/global_strain_clusters_2026-10/global_group_summary.tsv` and `global_group_members.tsv` |
| Table 11. Route-calling policy comparison | `results/table_sources/table11_route_policy_comparison.tsv` |

## Figures

**The asset filenames do not follow the thesis figure numbers.** Files in `figures/`
have been renamed to the thesis numbering; the original asset name is given so the
generator can be traced.

| Thesis figure | File in `figures/` | Original asset name | Generator |
|---|---|---|---|
| Figure 1. Route map | `Figure1_route_map.*` | figure1_route_map_submission | `scripts/figures/make_figure1_route_map.py` |
| Figure 2. Model family comparison | `Figure2_model_comparison.*` | figure2_model_comparison_submission | submission asset pack |
| Figure 3. Lineage placement and C4 selection | `Figure3_lineage_selection.*` | figure7_lineage_selection_submission | `scripts/figures/make_figure3_lineage_selection.py` |
| Figure 4. Recombinant origin | `Figure4_recombinant_origin.png` | figure4_recombinant_origin | `scripts/figures/make_figure4_recombinant_origin.py` |
| Figure 5. Unsupervised strain groups | `Figure5_unsupervised_clusters.png` | figure5_unsupervised_clusters | `scripts/figures/make_figure5_unsupervised_clusters.py` |
| Figure 6. KG3 IR/V1 block | `Figure6_kg3_irv1_block.*` | figure3_kg3_irv1_block_submission | submission asset pack |
| Figure 7. REC late region | `Figure7_rec_late_region.*` | figure4_rec_late_region_submission | submission asset pack |
| Figure 8. AlphaFold 3 support layer | `Figure8_af3_firstpass.*` | figure5_af3_firstpass_submission | `scripts/build_submission_asset_pack_2026_06_05.py`, `make_figure5` |
| Figure 9. Route-space visualization | `Figure9_route_space.*` | figure6_route_space_submission | `scripts/figures/make_figure9_route_space.py` |


## Figure 9 inputs and the 2026-12-09 redraw

`scripts/figures/make_figure9_route_space.py` rebuilds Figure 9 from two stored
coordinate tables, so no model or PCA has to be re-run:

| File | Rows | Panel |
|---|---|---|
| `results/route_space_2026-06-02/route_space_pca_coordinates.tsv` | 194 | A |
| `results/route_space_2026-06-02/route_probability_map_points.tsv` | 212 | B |

Panel B's 212 rows are the 194-genome out-of-fold panel plus the 18 accessions from
the 211-isolate update that are not exact matches to it; the two are drawn as circles
and crosses. Panel B was relabelled on 2026-12-09. Its axes are
`P(escape) x P(subtype is KG3)` and `P(escape) x P(subtype is not KG3)`, which sum to
`1 - P(wild-like)`; an earlier render labelled the second axis "escape-side
probability", which reads as though KG3 were not an escape route. The thesis caption
always described the axes correctly, and the figure now matches it.

`scripts/figures/make_figure6_global_clusters.py` produces a global-cluster figure that
is not used in the thesis; it is kept because the global analysis cites it.

## Sections without a table

| Thesis section | Source |
|---|---|
| 3.8 Nucleotide diversity, Tajima's D, C4 length | `results/three_way_split_2026-08/population_genetics_three_way.tsv` |
| 3.9 ORF-level three-way separation | `results/IN_SILICO_EVIDENCE_2026-08-12.md` |
| HYVV / TbLCV naming analysis | `results/hyvv_tblcv_delimitation_2026-10/` (38 x 38 identity matrix, recomputable) |

## Scripts that write each result folder

| Result folder | Script |
|---|---|
| `kg_placement_merged_2026-10` | `scripts/run_kg_placement_merged.py` |
| `dnds_decomposition_2026-10` | `scripts/run_dnds_recombination_decomposition.py` |
| `donor_rescore_2026-10` | `scripts/run_donor_rescore_by_group.py` |
| `donor_search_2026-10` | `scripts/run_donor_search_begomovirus.py` |
| `rdp_input_2026-10` | `scripts/build_rdp_input.py` |
| `breakpoint_estimation_2026-10` | `scripts/run_breakpoint_estimation.py` |
| `unsupervised_strain_clusters_2026-10` | `scripts/run_unsupervised_strain_clustering.py` |
| `global_strain_clusters_2026-10` | `scripts/run_global_strain_clustering.py`, summarised by `scripts/summarise_global_clusters.py` |
| `hyvv_tblcv_delimitation_2026-10` | `scripts/run_hyvv_tblcv_delimitation.py` |
| `kg_211_update_2026-06-02` | `scripts/analyze_211_spatiotemporal_evolution.py` and related `analyze_18_*` scripts |

## Group numbering

Two group-numbering conventions exist in the global clustering outputs, one before and
one after deduplication. The thesis uses the post-deduplication numbering. Check
`global_group_members.tsv` before quoting a group number.
