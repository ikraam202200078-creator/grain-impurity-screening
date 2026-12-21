"""B1 / B5: splits.
GrainSet file names carry the capture time of the photograph (to the second) and the kernel index within it.
(1) counts, for each existing split, the test kernels whose photograph (capture time) or capture day also
    contributes training kernels;
(2) checks whether metadata groups and photographs can be joined (connected components);
(3) builds 'csplit': 70/15/15 split grouped by capture day (all kernels photographed on the same day stay
    in one partition), stratified by class, same StratifiedGroupKFold rule as before (7 folds, seed 0);
(4) adds 'osplit': the official GrainSet train/val/test lists (datalist.zip of the dataset authors).
Writes revision2/data/manifest_{rice,maize}_full.csv, manifest_tiny.csv and results/split_audit.json."""
import os, re, json
import numpy as np
from collections import Counter
from sklearn.model_selection import StratifiedGroupKFold
from c2 import read_manifest, write_manifest, RES, DATA

pat = re.compile(r'_(\d{4}-\d{2}-\d{2})-(\d{2}-\d{2}-\d{2})_(\d+)_')
OFF = os.path.join(DATA, 'official', 'datalist')


def find(par, i):
    while par[i] != i:
        par[i] = par[par[i]]; i = par[i]
    return i


def day_split(y, day):
    _, gid = np.unique(day, return_inverse=True)
    folds = np.zeros(len(y), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=0).split(np.zeros(len(y)), y, gid)):
        folds[te] = k
    return np.where(folds == 0, 'test', np.where(folds == 1, 'val', 'train')), gid


def audit(rows, cols):
    photo = np.array([r['photo'] for r in rows]); day = np.array([r['cday'] for r in rows])
    res = {}
    for col in cols:
        s = np.array([r[col] for r in rows])
        te = s == 'test'
        trp, trd = set(photo[s == 'train']), set(day[s == 'train'])
        res[col] = dict(n_test=int(te.sum()),
                        test_photo_in_train=int(sum(p in trp for p in photo[te])),
                        test_day_in_train=int(sum(d in trd for d in day[te])))
        res[col]['pct_photo'] = 100 * res[col]['test_photo_in_train'] / max(te.sum(), 1)
        res[col]['pct_day'] = 100 * res[col]['test_day_in_train'] / max(te.sum(), 1)
        res[col]['counts'] = {p: [int(Counter(int(r['label']) for r in rows if r[col] == p)[k]) for k in range(8)]
                              for p in ('train', 'val', 'test')}
    return res


out = {}
for sp in ('rice', 'maize'):
    rows = read_manifest(f'{sp}_full')
    for r in rows:
        m = pat.search(os.path.basename(r['path']))
        r['photo'] = m.group(1) + '-' + m.group(2); r['cday'] = m.group(1)
        for k in ('capture', 'cgroup', 'csplit', 'osplit'):
            r.pop(k, None)
    y = np.array([int(r['label']) for r in rows])
    photo = np.array([r['photo'] for r in rows])
    res = dict(n_images=len(rows), n_photos=int(len(set(photo))), n_days=int(len({r['cday'] for r in rows})),
               kernels_per_photo=float(len(rows) / len(set(photo))),
               photos_with_several_metadata_groups=float(np.mean([len({r['group'] for r in rows if r['photo'] == p}) > 1
                                                                  for p in list(set(photo))[:2000]])),
               im_share_photo_with_grain=float(np.mean([p in set(photo[y != 7]) for p in photo[y == 7]])))
    # can metadata groups and photographs be joined?
    g = np.array([int(r['group']) for r in rows]); n = len(rows); par = list(range(n))
    for key in (g, photo):
        first = {}
        for i, k in enumerate(key):
            if k in first:
                a, b = find(par, i), find(par, first[k])
                if a != b:
                    par[a] = b
            else:
                first[k] = i
    comp = np.bincount(np.unique([find(par, i) for i in range(n)], return_inverse=True)[1])
    res['joined_components'] = int(len(comp)); res['joined_largest_pct'] = float(100 * comp.max() / n)
    # capture-day split
    cs, gid = day_split(y, np.array([r['cday'] for r in rows]))
    for i, r in enumerate(rows):
        r['cgroup'] = int(gid[i]); r['csplit'] = cs[i]
    tg = np.bincount(gid[cs == 'test']); tg = tg[tg > 0]
    res['csplit_test_days'] = int(len(tg)); res['csplit_mean_test_group'] = float(tg.mean())
    # official split
    off = {}
    for part in ('train', 'val', 'test'):
        for line in open(os.path.join(OFF, f'{sp}_{part}.txt')):
            if line.strip():
                off[os.path.basename(line.split()[0])] = part
    miss = 0
    for r in rows:
        r['osplit'] = off.get(os.path.basename(r['path']), 'none'); miss += r['osplit'] == 'none'
    res['official_unmatched'] = miss
    res.update(audit(rows, ('split', 'rsplit', 'csplit', 'osplit')))
    write_manifest(f'{sp}_full', rows)
    out[sp] = res
    print(sp, json.dumps({k: v for k, v in res.items()}, indent=0)[:1500])

# GrainSet-tiny: same capture-day grouping, per species
rows = read_manifest('tiny')
for r in rows:
    m = pat.search(os.path.basename(r['path']))
    r['photo'] = m.group(1) + '-' + m.group(2); r['cday'] = m.group(1)
    for k in ('cgroup', 'csplit'):
        r.pop(k, None)
off = 0
for sp in ('wheat', 'maize', 'sorghum', 'rice'):
    ix = [i for i, r in enumerate(rows) if r['species'] == sp]
    y = np.array([int(rows[i]['label']) for i in ix])
    cs, gid = day_split(y, np.array([rows[i]['cday'] for i in ix]))
    for j, i in enumerate(ix):
        rows[i]['csplit'] = cs[j]; rows[i]['cgroup'] = int(gid[j]) + off
    off += gid.max() + 1
    sub = [rows[i] for i in ix]
    out[f'tiny_{sp}'] = audit(sub, ('split', 'csplit'))
    out[f'tiny_{sp}']['n_days'] = int(len({r['cday'] for r in sub}))
    print('tiny', sp, out[f'tiny_{sp}'])
write_manifest('tiny', rows)
json.dump(out, open(os.path.join(RES, 'split_audit.json'), 'w'), indent=1)
