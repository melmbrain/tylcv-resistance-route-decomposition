# ?? ?? ? ?? ??

## 1. ?? ???? ?????

?? broad screen??? ? 21? ??? ??????.

??? ?? ??:
- Logistic regression (`logreg_l2_c1`, `logreg_l1_c1`, elastic net ??)
- SVM (`svm_linear`, `svm_poly2_c1`, `svm_rbf`)
- Tree ensemble (`extra_trees`, `extra_trees_shallow`, `random_forest`, `random_forest_shallow`)
- Boosting (`gradient_boosting`, `hist_gb`, `adaboost`, `xgboost`, `xgboost_shallow`)
- Naive Bayes (`gaussian_nb`)
- MLP (`mlp_small`, `mlp_medium`)

?, DL/??? ??? classical ML? ?? ??? ??????.

## 2. ?? task?? ?????

1. `stage1_group_pair_compact`
- ?? escape-like ??? ?? global task

2. `stage2_escape_subtype_kg3_route`
- escape ???? KG3 route subtype? ?? task

3. `stage3_kg3_vs_wild_route`
- KG3 route? wild baseline? ?? ??? task

## 3. stage1?? ?? ??? ????

broad screen ?? 5?? ??? ????.

                task_name             scheme               model  n_folds  roc_auc_mean  roc_auc_std  average_precision_mean  average_precision_std  balanced_accuracy_05_mean  balanced_accuracy_05_std  f1_05_mean  n_features  rank_roc_auc  rank_ap  rank_bal_acc_05  mean_rank
stage1_group_pair_compact group_pair_holdout extra_trees_shallow       10      0.929299     0.149577                0.953954               0.099058                   0.650000                  0.217660    0.618994       103.0           1.0      1.0              2.0   1.333333
stage1_group_pair_compact group_pair_holdout        svm_poly2_c1       10      0.891473     0.239610                0.938196               0.131903                   0.513942                  0.014875    0.565206       103.0           4.0      2.0              7.0   4.333333
stage1_group_pair_compact group_pair_holdout        logreg_l2_c1       10      0.867403     0.161911                0.924785               0.094015                   0.632383                  0.193577    0.585599       103.0           7.0      4.0              3.0   4.666667
stage1_group_pair_compact group_pair_holdout           mlp_small       10      0.895503     0.137785                0.880045               0.140655                   0.686213                  0.221437    0.679059       103.0           3.0     11.0              1.0   5.000000
stage1_group_pair_compact group_pair_holdout          svm_rbf_c3       10      0.878722     0.237000                0.912498               0.141742                   0.523438                  0.049418    0.612518       103.0           5.0      7.0              5.0   5.666667

?? ??:
- `extra_trees_shallow`? broad screen top rank????.
- ??? ?? ??? `logreg_l2_c1`? main claim model?, `extra_trees_shallow`? non-linear support? ?? ??????.
- ??? ?? ???? stability ?????.

seed stability ??:
- `extra_trees_shallow`: roc_auc_std=0.150, balanced_accuracy_std=0.054
- `logreg_l2_c1`: roc_auc_std=0.155, balanced_accuracy_std=0.095
- `mlp_small`: roc_auc_std=0.336, balanced_accuracy_std=0.254

? `mlp_small`? ?? ??? ?? ??? ?? ???? ?? ?? ???? ???? ?????.

## 4. stage2??? ?? ??? ????

?? deep summary ??? ??? ????.

                      task_name               scheme               model  n_folds  roc_auc_mean  roc_auc_std  average_precision_mean  balanced_accuracy_mean  accuracy_mean  f1_mean  threshold_mean  n_features
stage2_escape_subtype_kg3_route escape_cluster_5fold            adaboost        5           1.0          0.0                     1.0                   1.000       1.000000 1.000000            0.15       253.0
stage2_escape_subtype_kg3_route escape_cluster_5fold   gradient_boosting        5           1.0          0.0                     1.0                   1.000       1.000000 1.000000            0.05       253.0
stage2_escape_subtype_kg3_route escape_cluster_5fold             hist_gb        5           1.0          0.0                     1.0                   1.000       1.000000 1.000000            0.05       253.0
stage2_escape_subtype_kg3_route escape_cluster_5fold         extra_trees        5           1.0          0.0                     1.0                   0.995       0.992308 0.984615            0.27       253.0
stage2_escape_subtype_kg3_route escape_cluster_5fold extra_trees_shallow        5           1.0          0.0                     1.0                   0.995       0.992308 0.984615            0.32       253.0

??:
- stage2? ?? ??? ?? ceiling-level?????.
- ??? stage2? "?? family? ????? ????"??, escape ?? subtype ??? ?? ?????? ?? ?? ???? ?? ?????.
- ???? stored feature-importance export? ?? ????, stage2? black box?? ?? ??? ????.

## 5. stage3??? ?? ??? ????

?? deep summary ??? ??? ????.

               task_name                   scheme               model  n_folds  roc_auc_mean  roc_auc_std  average_precision_mean  balanced_accuracy_mean  accuracy_mean  f1_mean  threshold_mean  n_features
stage3_kg3_vs_wild_route kg3_escape_cluster_5fold        logreg_l2_c1        5           1.0          0.0                     1.0                0.994737       0.991304 0.977778            0.20       210.0
stage3_kg3_vs_wild_route kg3_escape_cluster_5fold extra_trees_shallow        5           1.0          0.0                     1.0                0.976974       0.968323 0.946667            0.37       210.0
stage3_kg3_vs_wild_route kg3_escape_cluster_5fold         extra_trees        5           1.0          0.0                     1.0                0.962237       0.952019 0.935873            0.27       210.0
stage3_kg3_vs_wild_route kg3_escape_cluster_5fold        svm_poly2_c1        5           1.0          0.0                     1.0                0.962237       0.952019 0.935873            0.43       210.0
stage3_kg3_vs_wild_route kg3_escape_cluster_5fold          svm_rbf_c1        5           1.0          0.0                     1.0                0.956974       0.954037 0.924444            0.40       210.0

??:
- ?? ??? ceiling-level ??? ?????.
- ?? `logreg_l2_c1`? ??? ????? ??? ?? ???? claim-ready model? ??????.

## 6. ????? ??? ????

?? ?? ???? "??? ??? ??"? ??? hierarchical route-calling framework ???.

?? ??:
- stage1 main interpretable reference: `logreg_l2_c1`
- stage1 non-linear support: `extra_trees_shallow`
- stage2 practical subtype model: `xgboost`
- stage3 main claim model: `logreg_l2_c1`
- stage3 robustness support: `extra_trees_shallow`
- direct 3-class benchmark: `xgboost_multiclass`

?, ?? ??? ?? ??? ??? ???,
- ?? ???
- ???
- route claim?? ???
- unresolved state ??
? ?? ?? ??????.

## 7. ? DL ??? ???? ?? ????

?? ??? ? ?????.

1. `mlp_small`? seed sensitivity? ?? ????? ?????.
2. ?? ??? ??(194 isolates)??? ?? ??? classical ML? ? ??????.
3. ? ????? ??? leaderboard ?? ??? ???, ?? KG strain? resistance-breaking route? ??? ???? ??? ????.

## 8. ? ? ??

?? ??? ??? ?, stage1??? `logreg_l2_c1 + extra_trees_shallow`, stage3??? `logreg_l2_c1` ?? ??? ?? ????? ?? ????? ????, ??? ????? DL-first? ??? classical ML ?? hierarchical route-calling framework? ??????.
