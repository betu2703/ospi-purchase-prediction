"""Link the shipped train/test files to the original UCI data.

Source data: Online Shoppers Purchasing Intention Dataset (UCI repository, id 468; CC BY 4.0).
Download online_shoppers_intention.csv from https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

The initial 70:30 split was made in Orange (Data Sampler), which also rounded the numeric values to 6 significant digits.
To make this reproducible without Orange, this script works in two steps:

  1) python prepare_data.py --data-dir data --uci online_shoppers_intention.csv --build-map
       Matches every row of shoppers_train.tab / shoppers_test.tab to a row of the UCI file and writes
       initial_split_rows.csv (set, position, uci_row).  Run once; keep the csv with the package.
  2) python prepare_data.py --data-dir data --uci online_shoppers_intention.csv --rebuild
       Re-creates shoppers_train_rebuilt.tab / shoppers_test_rebuilt.tab from the UCI file and the map, in the
       same row order, and checks them against the shipped files when these are present.

Orange widget: edit OVERRIDES.  Rows that are identical in the UCI file (125 duplicates) are interchangeable.
"""
import argparse, os, sys
import numpy as np, pandas as pd

parser = argparse.ArgumentParser(description="Link shipped .tab files to the UCI csv")
parser.add_argument("--data-dir", default=".")
parser.add_argument("--uci", default="online_shoppers_intention.csv")
parser.add_argument("--train", default="shoppers_train.tab")
parser.add_argument("--test", default="shoppers_test.tab")
parser.add_argument("--map", default="initial_split_rows.csv")
parser.add_argument("--build-map", action="store_true")
parser.add_argument("--rebuild", action="store_true")
args, _ = parser.parse_known_args()
OVERRIDES = {}   # Orange widget example: dict(data_dir="C:/path/to/data", build_map=True)
for _k, _v in OVERRIDES.items():
    setattr(args, _k, _v)
BASE = os.path.join(args.data_dir, "")

# column order of the Orange files (class column first) and the value lists of the discrete variables
COLS = ['Revenue', 'Administrative', 'Administrative_Duration', 'Informational', 'Informational_Duration',
        'ProductRelated', 'ProductRelated_Duration', 'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay',
        'Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
CONT = COLS[1:11]
DISC = {'Revenue': ['False', 'True'], 'Month': 'Aug Dec Feb Jul Jun Mar May Nov Oct Sep'.split(),
        'OperatingSystems': [str(i) for i in range(1, 9)], 'Browser': [str(i) for i in range(1, 14)],
        'Region': [str(i) for i in range(1, 10)], 'TrafficType': [str(i) for i in range(1, 21)],
        'VisitorType': ['New_Visitor', 'Other', 'Returning_Visitor'], 'Weekend': ['False', 'True']}


def key_frame(df):
    """Canonical text key of every row: numeric columns rounded to 6 significant digits, discrete columns as text."""
    out = pd.DataFrame(index=df.index)
    for c in COLS:
        if c in CONT:
            out[c] = pd.to_numeric(df[c]).map(lambda v: format(float(format(float(v), '.6g')), '.6g'))
        elif c == 'Month':
            out[c] = df[c].astype(str).str.replace('June', 'Jun')      # the UCI file writes "June"
        elif c in ('Revenue', 'Weekend'):
            out[c] = df[c].astype(str).str.capitalize()
        else:
            out[c] = pd.to_numeric(df[c]).astype(int).astype(str) if c not in ('VisitorType',) else df[c].astype(str)
    return out[COLS].agg('|'.join, axis=1)


def read_tab(path):
    return pd.read_csv(path, sep='\t', skiprows=[1, 2], dtype=str)


def write_tab(df, path):
    types = ['\t'.join(['continuous' if c in CONT else ' '.join(DISC[c]) for c in COLS]),
             '\t'.join(['class' if c == 'Revenue' else '' for c in COLS])]
    lines = ['\t'.join(COLS)] + types
    for _, r in df.iterrows():
        lines.append('\t'.join(str(r[c]) for c in COLS))
    open(path, 'w', newline='').write('\r\n'.join(lines) + '\r\n')


uci = pd.read_csv(BASE + args.uci)
assert len(uci) == 12330, "unexpected number of rows in the UCI file"
uci_key = key_frame(uci)

if args.build_map:
    rows, problems = [], 0
    pool = {}
    for i, k in uci_key.items():
        pool.setdefault(k, []).append(i)
    for name, f in (('train', args.train), ('test', args.test)):
        d = read_tab(BASE + f)
        for pos, k in enumerate(key_frame(d)):
            if not pool.get(k):
                problems += 1
                continue
            rows.append(dict(set=name, position=pos, uci_row=pool[k].pop(0)))
    left = sum(len(v) for v in pool.values())
    print("rows matched:", len(rows), "| shipped rows without a UCI match:", problems, "| UCI rows not used:", left)
    if problems == 0 and left == 0:
        pd.DataFrame(rows).to_csv(BASE + args.map, index=False)
        print("OK: the shipped train and test files contain exactly the rows of the UCI file. Map written to", args.map)
    else:
        print("MISMATCH: the shipped files are not an exact copy of the UCI rows (after rounding to 6 significant digits).")
        sys.exit(1)

if args.rebuild:
    m = pd.read_csv(BASE + args.map)
    for name, f in (('train', args.train), ('test', args.test)):
        mm = m[m.set == name].sort_values('position')
        d = uci.loc[mm.uci_row.values].copy().reset_index(drop=True)
        d['Month'] = d['Month'].astype(str).str.replace('June', 'Jun')
        for c in CONT:
            d[c] = pd.to_numeric(d[c]).map(lambda v: format(float(v), '.6g'))
        for c in ('Revenue', 'Weekend'):
            d[c] = d[c].astype(str).str.capitalize()
        out = f.replace('.tab', '_rebuilt.tab')
        write_tab(d, BASE + out)
        print("written", out, len(d), "rows")
        if os.path.exists(BASE + f):
            same = (key_frame(read_tab(BASE + f)).values == key_frame(read_tab(BASE + out)).values).all()
            print("   identical to", f, "(row by row, 6 significant digits):", bool(same))
out_data = out_learner = out_classifier = out_object = None   # required by the Orange Python Script widget
