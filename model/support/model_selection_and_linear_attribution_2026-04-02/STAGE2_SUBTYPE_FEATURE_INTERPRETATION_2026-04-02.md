# Stage 2 Subtype Feature Interpretation (2026-04-02)

## Why This Was Added
- stage 2 reached near-ceiling performance across many model families, which made it easy to leave the escape-only subtype task as a black box
- this note records the stored feature-importance pattern so that the subtype layer remains interpretable even though it did not drive framework selection

## Main Readout
- the stored feature-importance export is dominated by IR k-mer, REP promoter window, and IR window families
- the top-ranked individual features repeatedly map to promoter-bearing noncoding windows rather than to a diffuse model-specific artifact
- this supports the interpretation that the escape-only subtype task is still reading recurrent IR/promoter-side sequence structure

## Top Feature Families
- IR k-mer: summed_importance=5.738 across 64 features
- REP promoter window: summed_importance=4.222 across 47 features
- IR window: summed_importance=4.084 across 47 features
- V1 promoter window: summed_importance=0.840 across 40 features
- Other: summed_importance=0.646 across 3 features
- V1-C3 junction: summed_importance=0.456 across 17 features

## Top Stored Features
- win_ir_promoter_asymmetry: importance=0.239
- win_rep_promoter_ref_identity: importance=0.236
- win_ir_full_ref_identity: importance=0.235
- win_rep_promoter_identity_minus_genome: importance=0.230
- win_ir_identity_gap: importance=0.227
- win_ir_full_identity_minus_genome: importance=0.223
- win_v1_promoter_identity_minus_genome: importance=0.222
- mut_win_rep_promoter_T2680C: importance=0.220
- mut_win_ir_full_T2680C: importance=0.220
- mut_win_ir_full_G2623A: importance=0.213
- mut_win_rep_promoter_G2623A: importance=0.213
- win_v1_c3_junction_identity_minus_genome: importance=0.202
