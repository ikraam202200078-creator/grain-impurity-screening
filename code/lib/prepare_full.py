"""Build manifests for the complete GrainSet species subsets (rice, maize) with
(i) a metadata-grouped 70/15/15 split (group = country x sub-species x sampling date,
stratified by class, no group spans two partitions) and (ii) a random image-level
70/15/15 split stratified by class.

usage: python prepare_full.py rice
"""
import os, sys, glob, csv
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from common import DATA, CLASS_ORDER, parse_xml

sp = sys.argv[1]
root = os.path.join(DATA, sp)
meta = parse_xml(os.path.join(root, f'{sp}.xml'))
rows = []
for part in ('train', 'test'):
    for cdir in sorted(glob.glob(os.path.join(root, part, '*'))):
        cname = os.path.basename(cdir).split('_', 1)[1]
        lab = CLASS_ORDER[sp].index(cname)
        for p in sorted(glob.glob(os.path.join(cdir, '*.png'))):
            iid = os.path.splitext(os.path.basename(p))[0]
            m = meta.get(iid, {})
            rows.append(dict(path=os.path.relpath(p, DATA).replace('\\', '/'),
                             mask=os.path.relpath(os.path.join(root, 'mask', os.path.basename(p)), DATA).replace('\\', '/'),
                             species=sp, label=lab, country=m.get('location', 'NA'),
                             subspecies=m.get('sub-species', 'NA'), date=m.get('time', 'NA')))
print(sp, len(rows), 'images;', sum(1 for r in rows if r['country'] == 'NA'), 'without metadata')
y = np.array([r['label'] for r in rows])
groups = np.array(['|'.join((r['country'], r['subspecies'], r['date'])) for r in rows])
_, gid = np.unique(groups, return_inverse=True)

# grouped split: 7 stratified group folds (~14.3% each); fold 0 -> test, fold 1 -> val
sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=0)
folds = np.zeros(len(rows), int)
for k, (_, te) in enumerate(sgkf.split(np.zeros(len(y)), y, gid)):
    folds[te] = k
gsplit = np.where(folds == 0, 'test', np.where(folds == 1, 'val', 'train'))

# random image-level split, stratified by class
idx = np.arange(len(rows))
tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=0)
va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=0)
rsplit = np.empty(len(rows), object); rsplit[tr] = 'train'; rsplit[va] = 'val'; rsplit[te] = 'test'

for i, r in enumerate(rows):
    r['group'] = int(gid[i]); r['split'] = gsplit[i]; r['rsplit'] = rsplit[i]
# sanity: no group in two grouped partitions
g2s = {}
for r in rows:
    g2s.setdefault(r['group'], set()).add(r['split'])
assert all(len(s) == 1 for s in g2s.values())

with open(os.path.join(DATA, f'manifest_{sp}_full.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# summary
from collections import Counter
for s in ('train', 'val', 'test'):
    c = Counter(r['label'] for r in rows if r['split'] == s)
    print(s, sum(c.values()), [c[k] for k in range(8)])
gs = np.bincount(gid)
tg = np.bincount(gid[gsplit == 'test'])
tg = tg[tg > 0]
print('groups', len(gs), 'mean imgs/group %.2f' % gs.mean(), 'test groups', len(tg),
      'mean test imgs/group %.2f' % tg.mean(), 'single-image test groups %.1f%%' % (100 * (tg == 1).mean()))
print('countries', Counter(r['country'] for r in rows))
