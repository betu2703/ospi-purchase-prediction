# Random Forest feature importance - method notes

## Setup
- Data: training and test files of the initial split, concatenated (12330 sessions). Split: **group** split, seeds [42, 1, 2, 3, 4]. The train/test row indices are loaded from `split_group_seed*_train.npy` / `_test.npy`, i.e. the same splits as `results_per_seed_group.csv`.
- Model: Orange `RandomForestLearner` (random_state = 0), fitted on each seed's training set, for Configuration C (17 variables) and Configuration C-No PageValues (16 variables). Hyperparameters: selected separately for each seed by 5-fold cross-validation on that seed's training set (best_params_per_seed_group.csv).
- Reported values are mean +/- SD over 5 seeds (`feature_importance_summary.csv`; per-seed values in `feature_importance_all_seeds.csv`).

## Columns
- `imp_sum`: impurity-based (Gini / mean decrease in impurity) importance from scikit-learn `feature_importances_` of the fitted forest. Orange one-hot encodes categorical variables, so `imp_sum` adds up the importances of all dummy columns that belong to the same original variable. The values of all variables sum to 1 (checked by an assertion in the script).
- `imp_max`: same, but takes the largest dummy column instead of the sum; for continuous and binary variables `imp_sum` = `imp_max`. This reproduces how the Orange Rank widget appears to aggregate categorical variables (our numbers match `rank_scores_train.csv` closely; this was not verified in Orange's source code). It understates variables with many levels (Month, TrafficType, Region, ...).
- `perm_train` / `perm_test`: permutation importance = decrease in **Average Precision** after shuffling one variable, computed on the training set / on the test set of the same seed, with 3 random permutations per variable (averaged).
- Categorical variables are permuted as **original columns** (all dummy columns of a variable are shuffled together, because the permutation is applied before Orange's one-hot encoding), not dummy by dummy.
- `perm_train` is optimistic because the forest was fitted on those rows. `perm_test` uses rows that were not used for fitting or for selecting hyperparameters and is used for explanation only.
- `rank_*`: rank of the mean value within each configuration. Impurity importance is biased towards continuous and many-level variables, so test-set permutation importance is used to check the ranking.

## Correlation check: ProductRelated vs ProductRelated_Duration
- Correlation on the training file of the initial split: Pearson r = 0.860, Spearman rho = 0.882.
- One of the two variables is removed in turn and the forest is refitted with the same hyperparameters (`feature_importance_corr_check.csv`).
- C, without ProductRelated: imp_sum of ProductRelated_Duration 0.067 -> 0.080; test AP of the forest 0.752 -> 0.747 (mean over seeds; change per seed between -0.012 and -0.001).
- C, without ProductRelated_Duration: imp_sum of ProductRelated 0.056 -> 0.068; test AP of the forest 0.752 -> 0.745 (mean over seeds; change per seed between -0.011 and -0.004).
- C-NoPV, without ProductRelated: imp_sum of ProductRelated_Duration 0.134 -> 0.149; test AP of the forest 0.372 -> 0.376 (mean over seeds; change per seed between -0.005 and 0.013).
- C-NoPV, without ProductRelated_Duration: imp_sum of ProductRelated 0.091 -> 0.121; test AP of the forest 0.372 -> 0.364 (mean over seeds; change per seed between -0.028 and 0.008).
- Reading: the two variables carry overlapping information, so when one is removed its importance is partly taken over by the other. Their individual scores should be interpreted jointly (sum of both: see `feature_importance_summary.csv`) rather than separately.
