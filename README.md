# Reproducibility package - Online Shoppers Purchasing Intention

Experiments on the UCI Online Shoppers Purchasing Intention dataset: 5 feature configurations x 3 models x 5 seeds,
with two ways of splitting the data (random and grouped by identical feature vectors).

## 0. Quick start

1. Install the environment: `python -m pip install -r requirements.txt` (Python 3.12; versions recorded in `data/run_info_*.json`).
2. Verify the installation: `python scripts/run_all.py --data-dir data --mode check`.
3. Run the experiments and summaries in the order of section 5. Scripts write into the folder given by `--data-dir`; copy `data/` to a new folder first to keep the shipped results unchanged.
4. Full step-by-step instructions are given in the installation guide delivered with the package.

## 1. Layout

|Folder|Content|
|-|-|
|`scripts/`|all code (see section 5)|
|`data/`|input data and every file the scripts generate (the scripts read and write the folder given by `--data-dir`)|
|`workflow/orange_workflow.ows`|the Orange workflow of the initial experiments (Orange widgets). It stores absolute Windows paths; after unzipping, re-select the data files in the File widgets|

## 2. Software

Orange 3.40.0 (Python 3.12), scikit-learn 1.5.2, numpy 2.1.3, pandas 2.2.3 (as recorded in `data/run_info_*.json`; every run writes such a file).
`run_all.py`, `grid_check.py` and `feature_importance.py` use Orange's learners; `summary.py`, `compare_split.py`,
`compare_fixed_vs_tuned.py` need only pandas and numpy.

## 3. Data

- Source: Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository (id 468, license CC BY 4.0),
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset (file `online_shoppers_intention.csv`, 12,330 sessions, 1,908 with a purchase).
- `data/shoppers_train.tab`, `data/shoppers_test.tab`: the initial 70:30 split made in Orange (8,631 / 3,699 sessions; 1,336 / 572 buyers). Orange rounded the numeric values to 6 significant digits.
- `data/pred_*.csv`: test-set predictions exported from the Orange workflow; `data/rank_scores_train*.csv`: output of Orange's Rank widget on the training file.
- To link the two `.tab` files to the original UCI file (provenance and re-creation), put `online_shoppers_intention.csv` in `data/` and run
`python scripts/prepare_data.py --data-dir data --build-map` (writes `initial_split_rows.csv` and checks that the shipped files hold exactly the UCI rows),
then `python scripts/prepare_data.py --data-dir data --rebuild` (re-creates `*_rebuilt.tab` in the same row order). The row order matters for exact reproduction (seeds and row indices refer to it).

## 4. Running

Command line (from the package folder):

```
python scripts/run_all.py --data-dir data --mode check
python scripts/run_all.py --data-dir data --mode seeds --params per_seed --split random
python scripts/run_all.py --data-dir data --mode seeds --params per_seed --split group --inner-cv group
python scripts/run_all.py --data-dir data --mode seeds --params fixed    --split group --inner-cv group
```

In Orange's Python Script widget there is no command line: paste the script, edit the `OVERRIDES` dictionary near the top
(for example `OVERRIDES = dict(data_dir="C:/path/to/data", mode="seeds", params="per_seed", split="group")`) and press Run.
Use `python scripts/<script>.py --help` to list the options.

## 5. Order of execution, inputs and outputs (all files in `data/`)

|Step|Script|Needs|Produces|
|-|-|-|-|
|1|`run_all.py --mode check`|`shoppers_*.tab`, `pred_*.csv`|`reproducibility_orange_vs_python.csv`, `reproducibility_row_level.csv`, `split_check.csv`|
|2|`run_all.py --mode seeds --params per_seed --split random`|`shoppers_*.tab`|`results_per_seed_random.csv`, `best_params_per_seed_random.csv`, `run_info_per_seed_random.json`, `split_random_seed*_train.npy` / `_test.npy`, `split_summary_random.csv`|
|3|`run_all.py --mode seeds --params per_seed --split group`|`shoppers_*.tab`|same files with suffix `_group`, plus `group_ids.npy`|
|4|`run_all.py --mode seeds --params fixed --split group`|`shoppers_*.tab`|`results_fixed_group.csv`, `best_params_fixed_group.csv`, `run_info_fixed_group.json`|
|5|`summary.py --params P --split S` (for each run above)|`results_P_S.csv`|`summary_P_S.csv`, `paired_diff_P_S.csv`|
|6|`compare_split.py`|`results_per_seed_random.csv`, `results_per_seed_group.csv`|`compare_random_vs_group_per_seed.csv`|
|7|`compare_fixed_vs_tuned.py --split group`|`results_per_seed_group.csv`, `results_fixed_group.csv`|`paired_diff_fixed_vs_per_seed_group.csv`|
|8|`grid_check.py --split group`|step 3 files|`grid_check_group.csv`, `grid_check_summary_group.csv`|
|9|`feature_importance.py --split group`|step 3 files|`feature_importance_all_seeds.csv`, `feature_importance_summary.csv`, `feature_importance_corr_check.csv`, `README_feature_importance.md`|

## 6. Design

- Configurations: A (6 browsing-behavior variables); B-No PageValues (A + BounceRates + ExitRates); B (B-No PageValues + PageValues); C-No PageValues (B-No PageValues + 8 visitor-context variables); C (all 17 variables). Models: Logistic Regression, Decision Tree, Random Forest (Orange learners). Seeds: 42, 1, 2, 3, 4. Within a seed, all configurations and models use the same training and test sets.
- Splits: the training and test files are concatenated (12,330 sessions) and re-split 70:30 for every seed. `random`: stratified. `group`: `GroupShuffleSplit(test_size=0.3, random_state=seed)`; sessions with an identical vector of the 17 input features share a group (`group_ids.npy`, row order = training file then test file), so a vector never appears in both training and test. Test size and number of buyers per seed: `split_summary_<split>.csv`.
- Hyperparameters: `per_seed` - chosen for every seed, configuration and model by 5-fold cross-validation (stratified group folds for the group split, see --inner-cv below) on that seed's training set (criterion: mean Average Precision; grids in `run_info`). `fixed` - one reference set, namely the values configured in the initial Orange workflow: Logistic Regression C = 0.09 (L2); Decision Tree maximum depth 3, minimum leaf size 20, minimum split size 40, majority threshold 95%; Random Forest 100 trees, minimum split size 5, no depth limit, random state 0.
- Classification threshold: chosen on out-of-fold predictions of the training set (grid 0.02-0.90, maximizing F1); the test set is never used for selection. Columns with suffix `_cv` use this threshold, `_05` use 0.5. `F1_allpos` is the F1 of predicting every session as a buyer (reference level).
- Precision is NaN (flag `PrecUndef_*` = 1) when a model predicts no buyer; the summaries average over the seeds where it is defined (`Prec_*_n_seeds_defined`).
- Preprocessing: the learners' Orange defaults are used. Logistic Regression and Random Forest apply `Continuize` (one-hot encoding of categorical variables), `RemoveNaNColumns` and `SklImpute` (mean imputation; no missing values occur); the Decision Tree learner applies no preprocessing and handles categorical variables directly. Numeric variables are not rescaled.
- Randomness: the seeds above for the splits and the inner folds; `random_state=0` for Random Forest. Logistic Regression uses `solver="newton-cg"`: the default lbfgs stopped after 100 iterations and did not reproduce the saved Orange predictions (see `reproducibility_orange_vs_python.csv`).
- Inner folds (`--inner-cv`): `stratified` = `StratifiedKFold`; `group` = `StratifiedGroupKFold`, which keeps identical feature vectors in the same inner fold. `auto` (default) uses `group` for the group split. The test sets are not affected by this choice.

## 7. State of the shipped results

- `random` split results use stratified inner folds.
- `group` split results (`results_per_seed_group.csv`, `results_fixed_group.csv` and everything derived from them, including `grid_check_*` and `feature_importance_*`) use group-aware inner folds (`--inner-cv group`, `StratifiedGroupKFold`).

