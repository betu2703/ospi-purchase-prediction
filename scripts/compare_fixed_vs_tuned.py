"""Reference (fixed) hyperparameters vs per-seed tuned hyperparameters, paired by seed.

Usage:  python compare_fixed_vs_tuned.py --data-dir data --split group
Inputs: results_per_seed_<split>.csv and results_fixed_<split>.csv.  Output: paired_diff_fixed_vs_per_seed_<split>.csv
A positive difference means that per-seed tuning is better.
"""
import argparse, os
import pandas as pd, numpy as np

parser = argparse.ArgumentParser(description="Fixed vs per-seed hyperparameters")
parser.add_argument("--data-dir", default=".")
parser.add_argument("--split", choices=["random", "group"], default="group")
args, _ = parser.parse_known_args()
OVERRIDES = {}   # Orange widget example: dict(data_dir="C:/path/to/data", split="group")
for _k, _v in OVERRIDES.items():
    setattr(args, _k, _v)
BASE, SPLIT = os.path.join(args.data_dir, ""), args.split

a = pd.read_csv(BASE + f"results_per_seed_{SPLIT}.csv")     # tuned on each training set
b = pd.read_csv(BASE + f"results_fixed_{SPLIT}.csv")        # reference hyperparameters
for d in (a, b):
    for suf in ('05', 'cv'):
        d.loc[d[f'PrecUndef_{suf}'] == 1, f'Prec_{suf}'] = np.nan
keys = ['seed', 'config', 'algo']
M = ['AP', 'ROC', 'F1_cv', 'Prec_cv', 'Rec_cv']
m = a[keys + M].merge(b[keys + M], on=keys, suffixes=('_tuned', '_fixed'))
assert len(m) == len(a) == len(b), "the two result files do not cover the same seeds, configurations and models"
rows = []
for met in M:
    m['d'] = m[f'{met}_tuned'] - m[f'{met}_fixed']
    for (cfg, algo), g in m.groupby(['config', 'algo']):
        rows.append(dict(metric=met, config=cfg, algo=algo, mean_tuned=g[f'{met}_tuned'].mean(),
                         mean_fixed=g[f'{met}_fixed'].mean(), mean_diff_tuned_minus_fixed=g['d'].mean(),
                         sd_diff=g['d'].std(), seeds_tuned_better=int((g['d'] > 0).sum()), n=len(g)))
res = pd.DataFrame(rows).round(3)
res.to_csv(BASE + f"paired_diff_fixed_vs_per_seed_{SPLIT}.csv", index=False)
print(res[res.metric.isin(['AP', 'ROC', 'F1_cv'])].to_string(index=False))
out_data = out_learner = out_classifier = out_object = None   # required by the Orange Python Script widget
