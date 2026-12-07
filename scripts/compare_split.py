"""Random split vs group split (same per-seed tuning): side-by-side means.

Usage:  python compare_split.py --data-dir data --params per_seed
Inputs: results_<params>_random.csv and results_<params>_group.csv.  Output: compare_random_vs_group_<params>.csv
"""
import argparse, os
import pandas as pd, numpy as np

parser = argparse.ArgumentParser(description="Compare random and group splits")
parser.add_argument("--data-dir", default=".")
parser.add_argument("--params", choices=["fixed", "per_seed"], default="per_seed")
args, _ = parser.parse_known_args()
OVERRIDES = {}   # Orange widget example: dict(data_dir="C:/path/to/data")
for _k, _v in OVERRIDES.items():
    setattr(args, _k, _v)
BASE, PARAMS = os.path.join(args.data_dir, ""), args.params

a = pd.read_csv(BASE + f"results_{PARAMS}_random.csv")
b = pd.read_csv(BASE + f"results_{PARAMS}_group.csv")
rows = []
for m in ('AP', 'ROC', 'F1_cv', 'Prec_cv', 'Rec_cv'):
    ga = a.groupby(['config', 'algo'])[m].agg(['mean', 'std'])
    gb = b.groupby(['config', 'algo'])[m].agg(['mean', 'std'])
    d = ga.join(gb, lsuffix='_random', rsuffix='_group')
    d['diff_group_minus_random'] = d['mean_group'] - d['mean_random']
    d['diff_in_SDs'] = d['diff_group_minus_random'] / d[['std_random', 'std_group']].max(axis=1)
    d.insert(0, 'metric', m)
    rows.append(d.reset_index())
res = pd.concat(rows).round(3)
res.to_csv(BASE + f"compare_random_vs_group_{PARAMS}.csv", index=False)
print(res[res.metric.isin(['AP', 'ROC', 'F1_cv'])].to_string(index=False))
print("\nMean F1_allpos (reflects the buyer rate of the test sets):")
print("random:", round(a.drop_duplicates('seed')['F1_allpos'].mean(), 3), "| group:", round(b.drop_duplicates('seed')['F1_allpos'].mean(), 3))
out_data = out_learner = out_classifier = out_object = None   # required by the Orange Python Script widget
