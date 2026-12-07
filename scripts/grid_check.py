"""Do hyperparameters that sit on the edge of the search grid matter?  Re-run per-seed tuning with an extended grid.

For every seed, the extended grid is searched with the same inner folds as run_all.py. We report the chosen
hyperparameters and the test-set AP/ROC obtained with the original grid and with the extended grid.

Usage:  python grid_check.py --data-dir data --split group
        python grid_check.py --data-dir data --split group --checks rf_n300      (slow)
Needs the split_<split>_seed*_train.npy / _test.npy files (and group_ids.npy for the group split) from run_all.py.
Outputs: grid_check_<split>.csv, grid_check_summary_<split>.csv
"""
import argparse, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from Orange.data import Table, Domain
from Orange.classification import LogisticRegressionLearner, RandomForestLearner, TreeLearner
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score

parser = argparse.ArgumentParser(description="Extended-grid check")
parser.add_argument("--data-dir", default=".")
parser.add_argument("--train", default="shoppers_train.tab")
parser.add_argument("--test", default="shoppers_test.tab")
parser.add_argument("--split", choices=["random", "group"], default="group")
parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
parser.add_argument("--inner-cv", choices=["auto", "stratified", "group"], default="auto",
                    help="must match the run_all.py run that produced the results being checked")
parser.add_argument("--checks", nargs="+", default=["lr_c1000", "lr_c0001", "dt_wide", "rf_depth3"],
                    choices=["lr_c1000", "lr_c0001", "dt_wide", "rf_depth3", "rf_n300"])
args, _ = parser.parse_known_args()
OVERRIDES = {}   # Orange widget example: dict(data_dir="C:/path/to/data", split="group", checks=["rf_n300"])
for _k, _v in OVERRIDES.items():
    setattr(args, _k, _v)
BASE, SPLIT, SEEDS = os.path.join(args.data_dir, ""), args.split, tuple(args.seeds)
INNER_CV = ("group" if SPLIT == "group" else "stratified") if args.inner_cv == "auto" else args.inner_cv

BEH = ['Administrative', 'Administrative_Duration', 'Informational', 'Informational_Duration',
       'ProductRelated', 'ProductRelated_Duration']
ANA = ['BounceRates', 'ExitRates']
CTX = ['SpecialDay', 'Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
CONFIGS = {'A': BEH, 'B-NoPV': BEH + ANA, 'B': BEH + ANA + ['PageValues'],
           'C-NoPV': BEH + ANA + CTX, 'C': BEH + ['BounceRates', 'PageValues', 'ExitRates'] + CTX}


def subset(t, cols):
    d = t.domain
    return t.transform(Domain([d[c] for c in cols], d.class_var))


def make(algo, p):
    if algo == 'LR': return LogisticRegressionLearner(penalty='l2', C=p['C'], solver='newton-cg', max_iter=1000)
    if algo == 'DT': return TreeLearner(max_depth=p['max_depth'], min_samples_leaf=p['min_leaf'],
                                        min_samples_split=p['min_split'], sufficient_majority=0.95)
    return RandomForestLearner(n_estimators=p['n'], max_depth=p['max_depth'],
                               min_samples_split=p['min_split'], random_state=0)


def inner_folds(y, groups, seed):
    """Same inner folds as run_all.py."""
    if INNER_CV == "group":
        return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def cv_scores(da, ya, algo, folds, grid):
    """Mean inner-fold Average Precision of every hyperparameter set in `grid`."""
    out = []
    for p in grid:
        ap = []
        for i_tr, i_va in folds:
            m = make(algo, p)(da[i_tr])
            ap.append(average_precision_score(ya[i_va], m(da[i_va], 1)[:, 1]))
        out.append((float(np.mean(ap)), p))
    return out


def pick(scored, allowed):
    """Best set among `allowed`; the first one wins ties (as in run_all.py)."""
    best = (-1.0, None)
    for s, p in scored:
        if p in allowed and s > best[0]: best = (s, p)
    return best[1], best[0]


# original grids of run_all.py
GRID_LR = [dict(C=c) for c in (0.01, 0.1, 1, 10, 100)]
GRID_DT = [dict(max_depth=d, min_leaf=l, min_split=s) for d in (3, 5, 8) for l in (5, 20, 50) for s in (10, 40)]
GRID_RF = [dict(n=100, max_depth=d, min_split=s) for d in (None, 5, 10) for s in (2, 5, 10)]
ALL = tuple(CONFIGS)
CHECK_DEF = {
    'lr_c1000': ('LR_add_C1000', 'LR', ('B-NoPV', 'C-NoPV'), GRID_LR, GRID_LR + [dict(C=1000)]),
    'lr_c0001': ('LR_add_C0.001', 'LR', ('A', 'B', 'C'), GRID_LR, GRID_LR + [dict(C=0.001)]),
    'dt_wide': ('DT_add_depth12_leaf100', 'DT', ALL, GRID_DT,
                [dict(max_depth=d, min_leaf=l, min_split=s) for d in (3, 5, 8, 12) for l in (5, 20, 50, 100) for s in (10, 40)]),
    'rf_depth3': ('RF_add_depth3', 'RF', ('A',), GRID_RF,
                  GRID_RF + [dict(n=100, max_depth=3, min_split=s) for s in (2, 5, 10)]),
    'rf_n300': ('RF_add_n300', 'RF', ('C-NoPV', 'C'), GRID_RF,
                GRID_RF + [dict(n=300, max_depth=d, min_split=s) for d in (None, 5, 10) for s in (2, 5, 10)]),
}
CHECKS = [CHECK_DEF[c] for c in args.checks]

tr = Table(BASE + args.train)
te = Table(BASE + args.test).transform(tr.domain)
full = Table.from_numpy(tr.domain, np.vstack([tr.X, te.X]), np.hstack([tr.Y, te.Y]))
groups = np.load(BASE + "group_ids.npy") if SPLIT == "group" else None
rows = []
for seed in SEEDS:
    a = np.load(BASE + f"split_{SPLIT}_seed{seed}_train.npy"); b = np.load(BASE + f"split_{SPLIT}_seed{seed}_test.npy")
    ya, yb = full.Y[a].astype(int), full.Y[b].astype(int)
    folds = inner_folds(ya, groups[a] if groups is not None else None, seed)
    for name, algo, cfgs, orig, ext in CHECKS:
        for cfg in cfgs:
            d = subset(full, CONFIGS[cfg]); da, db = d[a], d[b]
            scored = cv_scores(da, ya, algo, folds, ext)       # the extended grid contains the original one
            p0, cv0 = pick(scored, orig); p1, cv1 = pick(scored, ext)
            r = dict(check=name, seed=seed, config=cfg, algo=algo, params_original=str(p0), cv_AP_original=cv0,
                     params_extended=str(p1), cv_AP_extended=cv1, extended_changed=int(p0 != p1))
            pb0 = make(algo, p0)(da)(db, 1)[:, 1]
            pb1 = pb0 if p1 == p0 else make(algo, p1)(da)(db, 1)[:, 1]
            for tag, pb in (('original', pb0), ('extended', pb1)):
                r[f"test_AP_{tag}"] = average_precision_score(yb, pb); r[f"test_ROC_{tag}"] = roc_auc_score(yb, pb)
            rows.append(r)
        print("done:", name, "seed", seed)
df = pd.DataFrame(rows); df.to_csv(BASE + f"grid_check_{SPLIT}.csv", index=False)
s = df.groupby(['check', 'config', 'algo']).agg(
    cv_AP_original=('cv_AP_original', 'mean'), cv_AP_extended=('cv_AP_extended', 'mean'),
    test_AP_original=('test_AP_original', 'mean'), test_AP_extended=('test_AP_extended', 'mean'),
    test_ROC_original=('test_ROC_original', 'mean'), test_ROC_extended=('test_ROC_extended', 'mean'),
    seeds_extended_changed=('extended_changed', 'sum'), n_seeds=('seed', 'nunique'))
s['test_AP_diff'] = s['test_AP_extended'] - s['test_AP_original']
s['test_ROC_diff'] = s['test_ROC_extended'] - s['test_ROC_original']
s = s.round(4); s.to_csv(BASE + f"grid_check_summary_{SPLIT}.csv")
print(s.to_string())
print("\nHyperparameters chosen with the extended grid (number of seeds):")
print(df.groupby(['check', 'config', 'params_extended']).size().to_string())
out_data = out_learner = out_classifier = out_object = None   # required by the Orange Python Script widget
