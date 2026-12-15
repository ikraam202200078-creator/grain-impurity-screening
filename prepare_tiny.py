"""Manifest for GrainSet-tiny (all four species) with a metadata-grouped 70/15/15 split per species
(group = country x sub-species x sampling date; stratified by class; no group spans two partitions)."""
import os, glob, csv
import numpy as np
from collections import Counter
from sklearn.model_selection import StratifiedGroupKFold
from common import DATA, CLASS_ORDER, parse_xml

rows = []
gid_off = 0
for sp, folder in [('wheat', 'wheat'), ('maize', 'maize'), ('sorghum', 'sorg'), ('rice', 'rice')]:
    root = os.path.join(DATA, 'tiny_data', folder)
    meta = parse_xml(os.path.join(DATA, 'tiny_data', f'{folder}_tiny.xml'))
    rr = []
    for part in ('train', 'test'):
        for cdir in sorted(glob.glob(os.path.join(root, part, '*'))):
            cname = os.path.basename(cdir).split('_', 1)[1]
            lab = CLASS_ORDER[sp].index(cname)
            for p in sorted(glob.glob(os.path.join(cdir, '*.png'))):
                iid = os.path.splitext(os.path.basename(p))[0]
                m = meta.get(iid, {})
                rr.append(dict(path=os.path.relpath(p, DATA).replace(os.sep, '/'),
                               mask=os.path.relpath(os.path.join(root, 'mask', os.path.basename(p)), DATA).replace(os.sep, '/'),
                               species=sp, label=lab, country=m.get('location', 'NA'),
                               subspecies=m.get('sub-species', 'NA'), date=m.get('time', 'NA')))
    y = np.array([r['label'] for r in rr])
    g = np.array(['|'.join((r['country'], r['subspecies'], r['date'])) for r in rr])
    _, gid = np.unique(g, return_inverse=True)
    folds = np.zeros(len(rr), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=0).split(np.zeros(len(y)), y, gid)):
        folds[te] = k
    for i, r in enumerate(rr):
        r['group'] = int(gid[i]) + gid_off
        r['split'] = 'test' if folds[i] == 0 else ('val' if folds[i] == 1 else 'train')
    gid_off += gid.max() + 1
    print(sp, len(rr), 'groups', gid.max() + 1, 'missing meta', sum(r['country'] == 'NA' for r in rr))
    for s in ('train', 'val', 'test'):
        c = Counter(r['label'] for r in rr if r['split'] == s)
        print('  ', s, sum(c.values()), [c[k] for k in range(8)])
    rows += rr
with open(os.path.join(DATA, 'manifest_tiny.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
