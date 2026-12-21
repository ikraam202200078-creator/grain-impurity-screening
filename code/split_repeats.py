"""B11/B15: two further capture-day splits of the complete subsets (same rule as csplit, other shuffling seeds),
to measure how much the results vary with the split. Adds columns csplit_r1, csplit_r2."""
import numpy as np
from c2 import read_manifest, write_manifest
from capture_split_fn import day_split_seed

for sp in ('rice', 'maize'):
    rows = read_manifest(f'{sp}_full')
    y = np.array([int(r['label']) for r in rows]); day = np.array([r['cday'] for r in rows])
    for k in (1, 2):
        s = day_split_seed(y, day, k)
        for r, v in zip(rows, s):
            r[f'csplit_r{k}'] = v
        print(sp, k, {p: int((s == p).sum()) for p in ('train', 'val', 'test')}, 'test IM', int(((s == 'test') & (y == 7)).sum()))
    write_manifest(f'{sp}_full', rows)
