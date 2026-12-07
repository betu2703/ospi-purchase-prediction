"""Main experiment script: 5 feature configurations x 3 models x several seeds.

Configurations: A (browsing behaviour), B-NoPV (+BounceRates, ExitRates), B (+PageValues),
C-NoPV (+visitor context), C (all features).  Models: Logistic Regression, Decision Tree,
Random Forest (Orange learners).

Usage (command line):
    python run_all.py --data-dir data --mode check
    python run_all.py --data-dir data --mode seeds --params per_seed --split group

In Orange's Python Script widget there is no command line: edit the OVERRIDES dictionary below.
All outputs are written to the data directory.
"""
import argparse, ast, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import Orange, sklearn
from Orange.data import Table, Domain
from Orange.classification import LogisticRegressionLearner, RandomForestLearner, TreeLearner
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GroupShuffleSplit, train_test_split
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, confusion_matrix,
                             precision_score, recall_score, accuracy_score)

# ------------------------------------------------------------------ settings
parser = argparse.ArgumentParser(description="Online Shoppers experiments")
parser.add_argument("--data-dir", default=".", help="folder with the data files (outputs are written here too)")
parser.add_argument("--train", default="shoppers_train.tab", help="training file of the initial Orange split")
parser.add_argument("--test", default="shoppers_test.tab", help="test file of the initial Orange split")
parser.add_argument("--mode", choices=["check", "seeds"], default="check",
                    help="check: compare with the saved Orange predictions; seeds: run all seeds")
parser.add_argument("--params", choices=["fixed", "per_seed"], default="per_seed",
                    help="fixed: one reference hyperparameter set; per_seed: tuned by CV on each training set")
parser.add_argument("--split", choices=["random", "group"], default="random",
                    help="random: stratified 70:30; group: identical feature vectors never straddle train/test")
parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
parser.add_argument("--lr-c", type=float, default=0.09, help="C of the reference Logistic Regression")
parser.add_argument("--inner-cv", choices=["auto", "stratified", "group"], default="auto",
                    help="inner CV for tuning/thresholds: auto = group folds for the group split, stratified folds otherwise")
args, _ = parser.parse_known_args()
OVERRIDES = {}   # Orange widget example: dict(data_dir="C:/path/to/data", mode="seeds", params="per_seed", split="group")
for _k, _v in OVERRIDES.items():
    setattr(args, _k, _v)
BASE = os.path.join(args.data_dir, "")
MODE, PARAMS, SPLIT, SEEDS = args.mode, args.params, args.split, tuple(args.seeds)
INNER_CV = ("group" if SPLIT == "group" else "stratified") if args.inner_cv == "auto" else args.inner_cv

# ------------------------------------------------------------------ design
BEH = ['Administrative', 'Administrative_Duration', 'Informational', 'Informational_Duration',
       'ProductRelated', 'ProductRelated_Duration']
ANA = ['BounceRates', 'ExitRates']
CTX = ['SpecialDay', 'Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
# column order of C follows the Orange workflow (PageValues between BounceRates and ExitRates);
# the order matters for Random Forest because of its fixed random state
CONFIGS = {'A': BEH, 'B-NoPV': BEH + ANA, 'B': BEH + ANA + ['PageValues'],
           'C-NoPV': BEH + ANA + CTX, 'C': BEH + ['BounceRates', 'PageValues', 'ExitRates'] + CTX}

# Reference hyperparameters = values configured in the initial Orange workflow (not re-tuned per seed)
FIXED = {'LR': dict(C=args.lr_c),
         'DT': dict(max_depth=3, min_leaf=20, min_split=40),
         'RF': dict(n=100, max_depth=None, min_split=5)}
# search grids used for per-seed tuning (criterion: mean Average Precision over 5 inner folds)
GRID = {'LR': [dict(C=c) for c in (0.01, 0.1, 1, 10, 100)],
        'DT': [dict(max_depth=d, min_leaf=l, min_split=s) for d in (3, 5, 8) for l in (5, 20, 50) for s in (10, 40)],
        'RF': [dict(n=100, max_depth=d, min_split=s) for d in (None, 5, 10) for s in (2, 5, 10)]}
THR = np.round(np.arange(0.02, 0.91, 0.02), 2)               # grid of thresholds chosen on out-of-fold predictions
THR_SENS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)     # fixed thresholds for the sensitivity columns


def subset(t, cols):
    d = t.domain
    return t.transform(Domain([d[c] for c in cols], d.class_var))


def make(algo, p):
    # newton-cg converges for Logistic Regression; the default lbfgs stopped after 100 iterations
    if algo == 'LR': return LogisticRegressionLearner(penalty='l2', C=p['C'], solver='newton-cg', max_iter=1000)
    if algo == 'DT': return TreeLearner(max_depth=p['max_depth'], min_samples_leaf=p['min_leaf'],
                                        min_samples_split=p['min_split'], sufficient_majority=0.95)
    return RandomForestLearner(n_estimators=p['n'], max_depth=p['max_depth'],
                               min_samples_split=p['min_split'], random_state=0)


def inner_folds(y, groups, seed):
    """Inner 5-fold CV on a training set (tuning and out-of-fold thresholds).
    INNER_CV = "group": StratifiedGroupKFold, so identical feature vectors never straddle two inner folds."""
    if INNER_CV == "group":
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        return list(cv.split(np.zeros(len(y)), y, groups))
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def tune(da, ya, algo, folds):
    best = (-1, None)
    for p in GRID[algo]:
        ap = []
        for i_tr, i_va in folds:
            m = make(algo, p)(da[i_tr])
            ap.append(average_precision_score(ya[i_va], m(da[i_va], 1)[:, 1]))
        if np.mean(ap) > best[0]: best = (np.mean(ap), p)
    return best[1], best[0]


def metrics(y, p, t, suffix):
    """Confusion matrix, precision, recall, F1 and accuracy at threshold t. Precision is NaN when nothing is predicted positive."""
    yh = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {f"TP_{suffix}": int(tp), f"FP_{suffix}": int(fp), f"FN_{suffix}": int(fn), f"TN_{suffix}": int(tn),
            f"Prec_{suffix}": (precision_score(y, yh) if tp + fp > 0 else np.nan),
            f"PrecUndef_{suffix}": int(tp + fp == 0),          # 1 = no positive prediction, precision undefined
            f"Rec_{suffix}": recall_score(y, yh, zero_division=0),
            f"F1_{suffix}": f1_score(y, yh, zero_division=0),
            f"Acc_{suffix}": accuracy_score(y, yh)}


tr = Table(BASE + args.train)
te = Table(BASE + args.test).transform(tr.domain)

if MODE == "check":
    # ---- sizes of the initial split ----
    ytr, yte = tr.Y.astype(int), te.Y.astype(int)
    split = pd.DataFrame([dict(set='Training', sessions_expected=8631, buyers_expected=1336, sessions_files=len(tr), buyers_files=int(ytr.sum())),
                          dict(set='Testing', sessions_expected=3699, buyers_expected=572, sessions_files=len(te), buyers_files=int(yte.sum()))])
    split.to_csv(BASE + "split_check.csv", index=False); print(split.to_string(index=False)); print()
    # ---- saved Orange predictions vs Python, reference hyperparameters, threshold 0.5 ----
    OR_FILE = {'A': 'pred_A.csv', 'B': 'pred_B.csv', 'C': 'pred_C.csv', 'C-NoPV': 'pred_C-NO.csv'}
    OR_COL = {'LR': 'Logistic Regression (True)', 'DT': 'Tree (True)', 'RF': 'Random Forest (True)'}
    cmp, notes = [], []
    for cfg, cols in CONFIGS.items():
        a, b = subset(tr, cols), subset(te, cols)
        po = pd.read_csv(BASE + OR_FILE[cfg]) if cfg in OR_FILE else None
        if po is not None:
            assert (po['Revenue'].astype(str).eq('True').astype(int).values == yte).all(), "prediction file is not in test-set order"
        for algo in ('LR', 'DT', 'RF'):
            pb = make(algo, FIXED[algo])(a)(b, 1)[:, 1]
            mp = metrics(yte, pb, .5, "05"); mp.update(AP=average_precision_score(yte, pb), ROC=roc_auc_score(yte, pb))
            if po is None: continue
            p_or = po[OR_COL[algo]].values
            mo = metrics(yte, p_or, .5, "05"); mo.update(AP=average_precision_score(yte, p_or), ROC=roc_auc_score(yte, p_or))
            for name, key in (('Precision', 'Prec_05'), ('Recall', 'Rec_05'), ('F1', 'F1_05'), ('AP', 'AP'), ('ROC-AUC', 'ROC')):
                cmp.append(dict(config=cfg, algo=algo, metric=name, orange=round(mo[key], 3), python=round(mp[key], 3),
                                diff=round(mp[key] - mo[key], 3)))
            notes.append(dict(config=cfg, algo=algo, n_label_diff=int(((p_or >= .5) != (pb >= .5)).sum()),
                              max_abs_prob_diff=round(float(np.abs(p_or - pb).max()), 4)))
    cmp = pd.DataFrame(cmp); cmp.to_csv(BASE + "reproducibility_orange_vs_python.csv", index=False)
    pd.DataFrame(notes).to_csv(BASE + "reproducibility_row_level.csv", index=False)
    print(cmp.pivot_table(index=['config', 'algo'], columns='metric', values='diff', sort=False).to_string())
    print(); print(pd.DataFrame(notes).to_string(index=False))
else:
    full = Table.from_numpy(tr.domain, np.vstack([tr.X, te.X]), np.hstack([tr.Y, te.Y]))
    # sessions with an identical vector of input features share a group id (rows = [train file; test file])
    groups = pd.DataFrame(full.X).groupby(list(range(full.X.shape[1])), sort=False).ngroup().values
    np.save(BASE + "group_ids.npy", groups)
    idx = np.arange(len(full))
    rows, bp_rows, split_rows = [], [], []
    for seed in SEEDS:
        if SPLIT == "random":
            a, b = train_test_split(idx, test_size=0.3, stratify=full.Y, random_state=seed)
        else:
            a, b = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(idx, full.Y, groups))
        np.save(BASE + f"split_{SPLIT}_seed{seed}_train.npy", a)
        np.save(BASE + f"split_{SPLIT}_seed{seed}_test.npy", b)
        ya, yb = full.Y[a].astype(int), full.Y[b].astype(int)
        F1_allpos = f1_score(yb, np.ones_like(yb), zero_division=0)   # F1 of predicting every session as a buyer
        split_rows.append(dict(seed=seed, split=SPLIT, n_train=len(a), n_test=len(b), buyers_train=int(ya.sum()),
                               buyers_test=int(yb.sum()), buyer_rate_test=round(float(yb.mean()), 4),
                               F1_allpos=round(float(F1_allpos), 4)))
        folds = inner_folds(ya, groups[a], seed)           # same inner folds for every configuration and model
        for cfg, cols in CONFIGS.items():
            d = subset(full, cols); da, db = d[a], d[b]
            for algo in ('LR', 'DT', 'RF'):
                if PARAMS == "per_seed": p, cv_ap = tune(da, ya, algo, folds)
                else: p, cv_ap = FIXED[algo], np.nan
                lr = make(algo, p)
                oof = np.zeros(len(a))
                for i_tr, i_va in folds:
                    oof[i_va] = lr(da[i_tr])(da[i_va], 1)[:, 1]
                thr = THR[np.argmax([f1_score(ya, oof >= t, zero_division=0) for t in THR])]   # threshold from training data only
                pb = lr(da)(db, 1)[:, 1]
                r = dict(params=PARAMS, best_params=str(p), split=SPLIT, seed=seed, config=cfg, algo=algo,
                         thr_cv=thr, F1_allpos=F1_allpos,
                         AP=average_precision_score(yb, pb), ROC=roc_auc_score(yb, pb))
                r.update(metrics(yb, pb, .5, "05")); r.update(metrics(yb, pb, thr, "cv"))
                r.update({f"F1@{t}": f1_score(yb, pb >= t, zero_division=0) for t in THR_SENS})
                rows.append(r)
                bp_rows.append(dict(seed=seed, config=cfg, algo=algo, params=str(p), cv_AP=cv_ap))
            print("done: seed", seed, "configuration", cfg)
    df = pd.DataFrame(rows)
    df.to_csv(BASE + f"results_{PARAMS}_{SPLIT}.csv", index=False)
    pd.DataFrame(bp_rows).to_csv(BASE + f"best_params_{PARAMS}_{SPLIT}.csv", index=False)
    pd.DataFrame(split_rows).to_csv(BASE + f"split_summary_{SPLIT}.csv", index=False)
    json.dump(dict(run_time=time.strftime("%Y-%m-%d %H:%M"), python=sys.version, orange=Orange.__version__,
                   sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                   seeds=list(SEEDS), split=SPLIT, params_mode=PARAMS,
                   inner_cv=("StratifiedGroupKFold(5, shuffle=True, random_state=seed)" if INNER_CV == "group"
                             else "StratifiedKFold(5, shuffle=True, random_state=seed)"),
                   fixed_params_source="hyperparameter values configured in the initial Orange workflow",
                   fixed=FIXED, grid=GRID, thr=[float(t) for t in THR], configs=CONFIGS,
                   train_file=args.train, test_file=args.test),
              open(BASE + f"run_info_{PARAMS}_{SPLIT}.json", "w"), indent=2, default=str)
    print(pd.DataFrame(split_rows).to_string(index=False)); print()
    print(df.groupby(['config', 'algo'])[['F1_cv', 'F1_allpos', 'Prec_cv', 'Rec_cv', 'AP', 'ROC']].agg(['mean', 'std']).round(3).to_string())

out_data = out_learner = out_classifier = out_object = None   # required by the Orange Python Script widget
