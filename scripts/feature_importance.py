"""Random Forest feature importance (impurity-based and permutation) for configurations C and C-No PageValues.

Usage:  python feature_importance.py --data-dir data --split group
Needs the split_<split>_seed*_train.npy / _test.npy files and best_params_<params>_<split>.csv from run_all.py.
Outputs: feature_importance_all_seeds.csv, feature_importance_summary.csv, feature_importance_corr_check.csv,
         README_feature_importance.md (method notes with the numbers of this run)
"""
import argparse, ast, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from Orange.data import Table, Domain
from Orange.classification import RandomForestLearner
from sklearn.metrics import average_precision_score

parser = argparse.ArgumentParser(description="Random Forest feature importance")
parser.add_argument("--data-dir", default=".")
parser.add_argument("--train", default="shoppers_train.tab")
parser.add_argument("--test", default="shoppers_test.tab")
parser.add_argument("--split", choices=["random", "group"], default="group")
parser.add_argument("--params", choices=["fixed", "per_seed"], default="per_seed")
parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
parser.add_argument("--n-repeats", type=int, default=3, help="random permutations per variable")
parser.add_argument("--top", type=int, default=8)
args, _ = parser.parse_known_args()
OVERRIDES = {}   # Orange widget example: dict(data_dir="C:/path/to/data", split="group")
for _k, _v in OVERRIDES.items():
    setattr(args, _k, _v)
BASE, SPLIT, PARAMS, SEEDS = os.path.join(args.data_dir, ""), args.split, args.params, tuple(args.seeds)
N_REPEATS, TOP = args.n_repeats, args.top

BEH = ['Administrative','Administrative_Duration','Informational','Informational_Duration','ProductRelated','ProductRelated_Duration']
CTX = ['SpecialDay','Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend']
CONFIGS = {'C': BEH + ['BounceRates','PageValues','ExitRates'] + CTX,
           'C-NoPV': BEH + ['BounceRates','ExitRates'] + CTX}

def subset(t, cols):
    d = t.domain
    return t.transform(Domain([d[c] for c in cols], d.class_var))

tr = Table(BASE + args.train)
te = Table(BASE + args.test).transform(tr.domain)
full = Table.from_numpy(tr.domain, np.vstack([tr.X, te.X]), np.hstack([tr.Y, te.Y]))
bp = pd.read_csv(BASE + f"best_params_{PARAMS}_{SPLIT}.csv")

def make_rf(seed, cfg):
    r = bp[(bp.seed == seed) & (bp.config == cfg) & (bp.algo == 'RF')].iloc[0]
    p = ast.literal_eval(r.params)
    return RandomForestLearner(n_estimators=p['n'], max_depth=p['max_depth'],
                               min_samples_split=p['min_split'], random_state=0), p

def perm_importance(model, d, rng):
    """Permute whole original variables (not single dummy columns); report the drop in Average Precision."""
    y = d.Y.astype(int)
    base = average_precision_score(y, model(d, 1)[:, 1])
    out = {}
    for j, v in enumerate(d.domain.attributes):
        drops = []
        for _ in range(N_REPEATS):
            X = d.X.copy(); X[:, j] = X[rng.permutation(len(X)), j]
            drops.append(base - average_precision_score(y, model(Table.from_numpy(d.domain, X, d.Y), 1)[:, 1]))
        out[v.name] = float(np.mean(drops))
    return out

rows, corr_rows = [], []
for seed in SEEDS:
    a = np.load(BASE + f"split_{SPLIT}_seed{seed}_train.npy"); b = np.load(BASE + f"split_{SPLIT}_seed{seed}_test.npy")
    rng = np.random.default_rng(seed)
    for cfg, cols in CONFIGS.items():
        d = subset(full, cols); da, db = d[a], d[b]
        learner, p = make_rf(seed, cfg)
        model = learner(da)
        ap_full = average_precision_score(db.Y.astype(int), model(db, 1)[:, 1])   # test AP of the model with all variables
        names = [v.name for v in model.domain.attributes]          # column names after Orange's one-hot encoding, e.g. "Month=Aug"
        imp = model.skl_model.feature_importances_
        assert len(names) == len(imp), "number of model columns differs from number of importances"
        s = pd.Series(imp, index=[n.split('=')[0] for n in names])
        g_sum, g_max = s.groupby(level=0).sum(), s.groupby(level=0).max()
        assert set(g_sum.index) == set(cols) and abs(g_sum.sum() - 1) < 1e-6, "aggregation of dummy columns to the original variables is wrong"
        pt, pe = perm_importance(model, da, rng), perm_importance(model, db, rng)
        for c in cols:
            rows.append(dict(seed=seed, config=cfg, variable=c, imp_sum=g_sum[c], imp_max=g_max[c],
                             perm_train=pt[c], perm_test=pe[c], n_dummy_cols=int((s.index == c).sum())))
        # correlation check: drop one of ProductRelated / ProductRelated_Duration and refit
        for tag, drop in (('drop_PRD', 'ProductRelated_Duration'), ('drop_PR', 'ProductRelated')):
            c2 = [c for c in cols if c != drop]; d2 = subset(full, c2)
            m2 = learner(d2[a]); n2 = [v.name.split('=')[0] for v in m2.domain.attributes]
            s2 = pd.Series(m2.skl_model.feature_importances_, index=n2).groupby(level=0).sum()
            keep = 'ProductRelated' if drop == 'ProductRelated_Duration' else 'ProductRelated_Duration'
            corr_rows.append(dict(seed=seed, config=cfg, variant=tag, remaining_var=keep, imp_remaining=s2[keep], AP_test_full=ap_full,
                                  AP_test=average_precision_score(d2[b].Y.astype(int), m2(d2[b], 1)[:, 1])))
    print("done: seed", seed)

df = pd.DataFrame(rows); df.to_csv(BASE + "feature_importance_all_seeds.csv", index=False)
cr = pd.DataFrame(corr_rows); cr.to_csv(BASE + "feature_importance_corr_check.csv", index=False)
sm = df.groupby(['config', 'variable'])[['imp_sum', 'imp_max', 'perm_train', 'perm_test']].agg(['mean', 'std'])
sm.columns = [f"{a}_{b}" for a, b in sm.columns]
sm = sm.reset_index().sort_values(['config', 'imp_sum_mean'], ascending=[True, False])
sm['rank_imp_sum'] = sm.groupby('config')['imp_sum_mean'].rank(ascending=False).astype(int)
sm['rank_perm_train'] = sm.groupby('config')['perm_train_mean'].rank(ascending=False).astype(int)
sm['rank_perm_test'] = sm.groupby('config')['perm_test_mean'].rank(ascending=False).astype(int)
sm.round(4).to_csv(BASE + "feature_importance_summary.csv", index=False)
for cfg in CONFIGS:
    print("\n==", cfg, "- top", TOP, "by imp_sum (sum over dummy columns); imp_max = largest dummy column")
    print(sm[sm.config == cfg].head(TOP).round(4).to_string(index=False))
x1 = tr.X[:, tr.domain.index('ProductRelated')]; x2 = tr.X[:, tr.domain.index('ProductRelated_Duration')]
print("\nCorrelation ProductRelated vs ProductRelated_Duration (training file): Pearson %.3f | Spearman %.3f" % (
      np.corrcoef(x1, x2)[0, 1], pd.Series(x1).corr(pd.Series(x2), method='spearman')))
print(cr.groupby(['config', 'variant'])[['imp_remaining', 'AP_test_full', 'AP_test']].agg(['mean', 'std']).round(4).to_string())

# ---- README generated with the numbers of this run ----
pear, spear = np.corrcoef(x1, x2)[0, 1], pd.Series(x1).corr(pd.Series(x2), method='spearman')
pmode = ("selected separately for each seed by 5-fold cross-validation on that seed's training set (best_params_%s_%s.csv)" % (PARAMS, SPLIT)
         if PARAMS == "per_seed" else "fixed (no per-seed tuning)")
L = ["# Random Forest feature importance - method notes", "",
     "## Setup",
     "- Data: training and test files of the initial split, concatenated (%d sessions). Split: **%s** split, seeds %s. The train/test row indices are loaded from `split_%s_seed*_train.npy` / `_test.npy`, i.e. the same splits as `results_%s_%s.csv`." % (len(full), SPLIT, list(SEEDS), SPLIT, PARAMS, SPLIT),
     "- Model: Orange `RandomForestLearner` (random_state = 0), fitted on each seed's training set, for Configuration C (17 variables) and Configuration C-No PageValues (16 variables). Hyperparameters: %s." % pmode,
     "- Reported values are mean +/- SD over %d seeds (`feature_importance_summary.csv`; per-seed values in `feature_importance_all_seeds.csv`)." % len(SEEDS), "",
     "## Columns",
     "- `imp_sum`: impurity-based (Gini / mean decrease in impurity) importance from scikit-learn `feature_importances_` of the fitted forest. Orange one-hot encodes categorical variables, so `imp_sum` adds up the importances of all dummy columns that belong to the same original variable. The values of all variables sum to 1 (checked by an assertion in the script).",
     "- `imp_max`: same, but takes the largest dummy column instead of the sum; for continuous and binary variables `imp_sum` = `imp_max`. This reproduces how the Orange Rank widget appears to aggregate categorical variables (our numbers match `rank_scores_train.csv` closely; this was not verified in Orange's source code). It understates variables with many levels (Month, TrafficType, Region, ...).",
     "- `perm_train` / `perm_test`: permutation importance = decrease in **Average Precision** after shuffling one variable, computed on the training set / on the test set of the same seed, with %d random permutations per variable (averaged)." % N_REPEATS,
     "- Categorical variables are permuted as **original columns** (all dummy columns of a variable are shuffled together, because the permutation is applied before Orange's one-hot encoding), not dummy by dummy.",
     "- `perm_train` is optimistic because the forest was fitted on those rows. `perm_test` uses rows that were not used for fitting or for selecting hyperparameters and is used for explanation only.",
     "- `rank_*`: rank of the mean value within each configuration. Impurity importance is biased towards continuous and many-level variables, so test-set permutation importance is used to check the ranking.", "",
     "## Correlation check: ProductRelated vs ProductRelated_Duration",
     "- Correlation on the training file of the initial split: Pearson r = %.3f, Spearman rho = %.3f." % (pear, spear),
     "- One of the two variables is removed in turn and the forest is refitted with the same hyperparameters (`feature_importance_corr_check.csv`)."]
for cfg in CONFIGS:
    for tag, drop in (('drop_PR', 'ProductRelated'), ('drop_PRD', 'ProductRelated_Duration')):
        keep = 'ProductRelated_Duration' if drop == 'ProductRelated' else 'ProductRelated'
        base_imp = df[(df.config == cfg) & (df.variable == keep)]['imp_sum'].mean()
        c = cr[(cr.config == cfg) & (cr.variant == tag)]
        L.append("- %s, without %s: imp_sum of %s %.3f -> %.3f; test AP of the forest %.3f -> %.3f (mean over seeds; change per seed between %.3f and %.3f)." % (
                 cfg, drop, keep, base_imp, c.imp_remaining.mean(), c.AP_test_full.mean(), c.AP_test.mean(),
                 (c.AP_test - c.AP_test_full).min(), (c.AP_test - c.AP_test_full).max()))
L += ["- Reading: the two variables carry overlapping information, so when one is removed its importance is partly taken over by the other. Their individual scores should be interpreted jointly (sum of both: see `feature_importance_summary.csv`) rather than separately.", ""]
open(BASE + "README_feature_importance.md", "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L[-8:]))
out_data = out_learner = out_classifier = out_object = None   # required by the Orange Python Script widget
