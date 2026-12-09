# Model Selection And Linear Attribution Summary (2026-04-02)

## What Was Added
- broad-screen comparison tables were consolidated for stage 1, stage 2, and stage 3
- exact linear contribution summaries were computed for the selected logistic models in stage 1 and stage 3
- feature-family aggregation plots were added to make the selected route logic easier to read

## Model Comparison
- Stage 1 broad screen compared 21 model variants on the same compact reference feature set.
- Stage 1 broad-screen top model by mean rank: `extra_trees_shallow` (mean rank 1.33).
- Stage 1 final choice: `logreg_l2_c1` remained the main interpretable claim model, with `extra_trees_shallow` retained as the main non-linear support model.
- `mlp_small` was not adopted because seed stability was poor (`roc_auc_mean=0.737`, `roc_auc_std=0.336`) despite some thresholded balanced-accuracy gains.
- Stage 2 broad screen: many model families reached ceiling-level performance, so this task was not the main discriminator for framework choice.
- A stage-2 stored feature-importance export and a family-level aggregation view were also added so that the escape-only subtype task is not left as a black box even though it was near ceiling across many model families.
- Stage 3 broad screen: the top model family tier was effectively tied; `logreg_l2_c1` was retained because it gave a cleaner interpretable route signal while `extra_trees_shallow` remained available as non-linear support.

## Linear SHAP-Style Attribution
- Because the selected interpretable models are standardized logistic-regression pipelines, per-isolate additive logit contributions can be computed exactly as scaled-feature times coefficient. This yields a SHAP-style global ranking without adding a separate dependency.
- Stage 1 selected model uses `103` features across the full 194-isolate panel.
- Stage 3 selected model uses `214` features across the KG1/KG2/KG3 subset (`n=75`).
- Stage 1 top families are dominated by C4/REP/V2-side coding signals, matching the coding-side interpretation of KG4-6/REC.
- Stage 2 stored importance is dominated by IR k-mer, REP promoter, and IR window families, indicating that the escape-only subtype task is still reading promoter-bearing noncoding structure rather than a diffuse black-box signal.
- Stage 3 top families are dominated by IR/V1 windows, IR k-mers, and companion C3/C2 signals, matching the KG3 IR/V1-weighted route interpretation.

## Conservative Route Framing Still Holds
- Internal unresolved rate under the locked default route caller remains low (`4/194 = 0.0206`).
- External clean-core unresolved rate remains intentionally higher (`8/24 = 0.3333`), which supports the conservative claim that external genomes are still used as support rather than as clean predictive validation.

## Files In This Folder
- `MODEL_SELECTION_AND_LINEAR_ATTRIBUTION_2026-04-02.docx`
- `MODEL_SELECTION_AND_LINEAR_ATTRIBUTION_2026-04-02.md`
- `REFRESHED_MODEL_COMPARISON_2026-04-02.docx`
- `REFRESHED_MODEL_COMPARISON_2026-04-02.md`
- `REFRESHED_MODEL_EXPLANATION_2026-04-02.docx`
- `REFRESHED_MODEL_EXPLANATION_2026-04-02.md`
- `REFRESHED_MODEL_KEY_METRICS_2026-04-02.tsv`
- `STAGE2_SUBTYPE_FEATURE_INTERPRETATION_2026-04-02.docx`
- `STAGE2_SUBTYPE_FEATURE_INTERPRETATION_2026-04-02.md`
- `model_selection_decision_table.tsv`
- `stage1_linear_shap_style_family_summary.png`
- `stage1_linear_shap_style_family_summary.svg`
- `stage1_linear_shap_style_family_summary.tsv`
- `stage1_linear_shap_style_group_family_summary.tsv`
- `stage1_linear_shap_style_summary.tsv`
- `stage1_preliminary_model_screen.tsv`
- `stage1_seed_stability_summary.tsv`
- `stage1_shortlist_deep_summary.tsv`
- `stage1_stage3_broad_screen_top_models.png`
- `stage1_stage3_broad_screen_top_models.svg`
- `stage1_top_linear_shap_style_features.png`
- `stage1_top_linear_shap_style_features.svg`
- `stage2_exported_feature_importance.png`
- `stage2_exported_feature_importance.svg`
- `stage2_exported_feature_importance_family_summary.png`
- `stage2_exported_feature_importance_family_summary.svg`
- `stage2_exported_feature_importance_family_summary.tsv`
- `stage2_exported_feature_importance_summary.tsv`
- `stage2_preliminary_model_screen.tsv`
- `stage2_shortlist_deep_summary.tsv`
- `stage3_linear_shap_style_family_summary.png`
- `stage3_linear_shap_style_family_summary.svg`
- `stage3_linear_shap_style_family_summary.tsv`
- `stage3_linear_shap_style_group_family_summary.tsv`
- `stage3_linear_shap_style_summary.tsv`
- `stage3_preliminary_model_screen.tsv`
- `stage3_shortlist_deep_summary.tsv`
- `stage3_top_linear_shap_style_features.png`
- `stage3_top_linear_shap_style_features.svg`
