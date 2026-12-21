"""Two further capture-day splits of GrainSet-tiny for each of the four cereals (same rule as csplit, other shuffling
seeds 1 and 2), to measure how the four-cereal results vary with the split. Adds columns csplit_r1, csplit_r2 to the
tiny manifest and prints the class counts of each test set."""
import numpy as np
from c2 import read_manifest, write_manifest
from capture_split_fn import day_split_seed

rows = read_manifest('tiny')
sp = np.array([r['species'] for r in rows]); y = np.array([int(r['label']) for r in rows]); day = np.array([r['cday'] for r in rows])
for k in (1, 2):
    col = np.empty(len(rows), dtype=object)
    for s in ('wheat', 'maize', 'sorghum', 'rice'):
        ix = np.where(sp == s)[0]
        col[ix] = day_split_seed(y[ix], day[ix], k)
        te = ix[col[ix] == 'test']
        print(s, f'r{k}', {p: int((col[ix] == p).sum()) for p in ('train', 'val', 'test')}, 'test classes', np.bincount(y[te], minlength=8).tolist())
    for r, v in zip(rows, col):
        r[f'csplit_r{k}'] = v
write_manifest('tiny', rows)
