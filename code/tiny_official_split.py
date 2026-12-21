"""Official GrainSet-tiny split for all four cereals, column 'tsplit' of the tiny manifest.
Test = the images the dataset authors placed in the 'test' folder. Validation = about 15% of the authors' 'train'
folder, chosen by capture day (StratifiedGroupKFold, 6 folds, random_state 0) so that model selection does not
see training photographs. Also counts, for the official and the capture-day split, the test kernels that share a
photograph or a capture day with a training kernel. Writes data/manifest_tiny.csv and results/tiny_split_audit.json."""
import os, json, collections
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from c2 import read_manifest, write_manifest, RES

rows = read_manifest('tiny')
sp = np.array([r['species'] for r in rows]); y = np.array([int(r['label']) for r in rows])
folder = np.array([r['path'].split('/')[2] for r in rows])          # tiny_data/<species>/<train|test>/...
day = np.array([r['cday'] for r in rows]); photo = np.array([r['photo'] for r in rows])
ts = np.where(folder == 'test', 'test', 'train').astype(object)
for s in ('wheat', 'maize', 'sorghum', 'rice'):
    ix = np.where((sp == s) & (folder == 'train'))[0]
    _, g = np.unique(day[ix], return_inverse=True)
    _, va = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=0).split(ix, y[ix], g))
    ts[ix[va]] = 'val'
for r, v in zip(rows, ts):
    r['tsplit'] = v
write_manifest('tiny', rows)

audit = {}
for s in ('wheat', 'maize', 'sorghum', 'rice'):
    audit[s] = {}
    for col in ('tsplit', 'csplit'):
        sk = np.array([r[col] for r in rows])
        tr, te = (sp == s) & (sk == 'train'), (sp == s) & (sk == 'test')
        audit[s][col] = dict(n_train=int(tr.sum()), n_val=int(((sp == s) & (sk == 'val')).sum()), n_test=int(te.sum()),
                             test_im=int((te & (y == 7)).sum()),
                             pct_photo=100 * float(np.isin(photo[te], photo[tr]).mean()),
                             pct_day=100 * float(np.isin(day[te], day[tr]).mean()),
                             test_counts=np.bincount(y[te], minlength=8).tolist())
        print(s, col, audit[s][col])
json.dump(audit, open(os.path.join(RES, 'tiny_split_audit.json'), 'w'), indent=1)
