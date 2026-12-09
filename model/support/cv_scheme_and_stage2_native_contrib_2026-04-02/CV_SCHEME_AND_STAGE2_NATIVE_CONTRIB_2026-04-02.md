# CV Scheme And Stage-2 Native Contribution Summary (2026-04-02)

## What Was Added
- an explicit cross-validation scheme summary for the main tasks
- a reviewer-facing summary of the existing KG3 nested compact-panel validation
- native XGBoost contribution summaries for the selected stage-2 subtype model

## Cross-Validation Design
- stage1 used `group_pair_holdout` across `10` folds
- stage2 used `escape_cluster_5fold` across `5` grouped folds
- stage3 used `kg3_escape_cluster_5fold` across `5` grouped folds
- the direct 3-class comparator used `korean_route3_cluster_5fold` across `5` grouped folds
- the exploratory KG3 compact-panel check used a stricter nested grouped design with `5` outer folds and exhaustive inner `4`-feature subset search (`495` subsets per outer fold)

## KG3 Nested Compact-Panel Readout
- nested_selected_4: roc_auc_mean=0.983, balanced_accuracy_mean=0.918
- posthoc_fixed_4: roc_auc_mean=0.990, balanced_accuracy_mean=0.973
- base_panel_12: roc_auc_mean=0.972, balanced_accuracy_mean=0.953
- unique nested 4-feature subsets selected across outer folds: 5
- previous post-hoc 4-feature subset re-selected in outer folds: 0
- interpretation: the compact KG3 4-feature story remains useful for exploration but is not stable enough to present as a single claim-ready determinant set

## Stage-2 Native XGBoost Contribution Readout
- label: `label_subtype_kg3`
- feature count: `244`
- top family layer: IR window, IR k-mer
- top feature layer: win_ir_full_ref_identity, win_ir_full_mutation_count, win_ir_full_identity_minus_genome, win_ir_full_kmer_3_AGA, win_ir_full_kmer_3_AAT, win_ir_full_kmer_3_ATT, win_ir_full_kmer_3_GAG
- interpretation: even though stage 2 is near ceiling, the native XGBoost contribution pattern is concentrated most strongly around IR window and IR k-mer structure rather than around a diffuse black-box signal

## Reviewer-Safe Interpretation
- the current project can now state the exact grouped CV schemes used for the main tasks
- the current project can also state that a stricter nested check was already applied to the exploratory compact KG3 panel and that the compact 4-feature story did not remain uniquely stable across outer folds
- the stage-2 subtype layer can now be discussed as interpretable rather than purely black-box because native XGBoost contribution summaries were added

## Files In This Folder
- `CV_SCHEME_AND_STAGE2_NATIVE_CONTRIB_2026-04-02.docx`
- `CV_SCHEME_AND_STAGE2_NATIVE_CONTRIB_2026-04-02.md`
- `cv_scheme_summary.tsv`
- `kg3_nested_panel_summary.tsv`
- `kg3_nested_selected_feature_frequency.tsv`
- `kg3_nested_selected_subset_frequency.tsv`
- `kg3_nested_summary.json`
- `stage2_xgboost_native_contrib_family_summary.tsv`
- `stage2_xgboost_native_contrib_summary.tsv`
- `stage2_xgboost_native_family_summary.png`
- `stage2_xgboost_native_family_summary.svg`
- `stage2_xgboost_native_group_family_summary.tsv`
- `stage2_xgboost_native_top_features.png`
- `stage2_xgboost_native_top_features.svg`
