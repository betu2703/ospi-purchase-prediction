"""Summaries of a results file: mean/SD per configuration and model, and paired effect tables.

Usage:  python summary.py --data-dir data --params per_seed --split group
Orange widget: edit OVERRIDES.  Input: results_<params>_<split>.csv (from run_all.py).
Outputs: summary_<params>_<split>.csv, paired_diff_<params>_<split>.csv
"""
import argparse, os
import pandas as pd, numpy as np

parser = argparse.ArgumentParser(description="Summaries and paired differences")
parser.add_argument("--data-dir", default=".")
parser.add_argument("--params", choices=["fixed", "per_seed"], default="per_seed")
parser.add_argument("--split", choices=["random", "group"], default="random")
args, _ = parser.parse_known_args()
OVERRIDES = {}   # Orange widget example: dict(data_dir="C:/path/to/data", params="fixed", split="group")
for _k, _v in OVERRIDES.items():
    setattr(args, _k, _v)
BASE, PARAMS, SPLIT = os.path.join(args.data_dir, ""), args.params, args.split

df = pd.read_csv(BASE + f"results_{PARAMS}_{SPLIT}.csv")
# precision is undefined (NaN) when a model predicts no buyer
for suf in ('05', 'cv'):
    df.loc[df[f'PrecUndef_{suf}'] == 1, f'Prec_{suf}'] = np.nan
# does the F1 at the CV threshold exceed the F1 of predicting every session as a buyer?
df['above_allpos'] = (df['F1_cv'] > df['F1_allpos']).astype(int)

METRICS = ['AP', 'ROC', 'F1_cv', 'Prec_cv', 'Rec_cv', 'F1_05', 'Prec_05', 'Rec_05', 'F1_allpos']
gb = df.groupby(['config', 'algo'])
s = gb[METRICS].agg(['mean', 'std']).round(3)          # mean and SD ignore NaN
s.columns = [f"{a}_{b}" for a, b in s.columns]
s['Prec_05_n_seeds_defined'] = gb['Prec_05'].count()   # number of seeds with a defined precision
s['Prec_cv_n_seeds_defined'] = gb['Prec_cv'].count()
s['seeds_F1cv_above_allpos'] = gb['above_allpos'].sum()
s['n_seeds'] = gb['seed'].nunique()
s.to_csv(BASE + f"summary_{PARAMS}_{SPLIT}.csv")

PAIRS = [('B', 'B-NoPV', 'PageValues added to B-No PageValues'),
         ('C', 'C-NoPV', 'PageValues added to C-No PageValues'),
         ('B-NoPV', 'A', 'BounceRates + ExitRates (B-No PageValues vs A)'),
         ('C-NoPV', 'B-NoPV', 'Visitor Context without PageValues (C-No PageValues vs B-No PageValues)'),
         ('C', 'B', 'Visitor Context with PageValues (C vs B)')]
out = []
for hi, lo, name in PAIRS:
    ab = df.pivot_table(index=['algo', 'seed'], columns='config', values='above_allpos')
    both = ((ab[hi] + ab[lo]) == 2).groupby('algo').sum()
    for m in ('AP', 'ROC', 'F1_cv'):
        p = df.pivot_table(index=['algo', 'seed'], columns='config', values=m)
        for algo, g in (p[hi] - p[lo]).groupby('algo'):
            out.append(dict(effect=name, metric=m, algo=algo, mean_diff=g.mean(), sd_diff=g.std(),
                            seeds_better=int((g > 0).sum()), n=len(g),
                            seeds_both_above_allpos=int(both[algo]) if m == 'F1_cv' else None))
res = pd.DataFrame(out).round(3)
res.to_csv(BASE + f"paired_diff_{PARAMS}_{SPLIT}.csv", index=False)
print(s.to_string()); print(); print(res.to_string(index=False))
out_data = out_learner = out_classifier = out_object = None   # required by the Orange Python Script widget
