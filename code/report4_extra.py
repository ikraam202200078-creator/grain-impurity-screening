"""Additional four-cereal analyses requested in the pre-submission review (results/R4_extra.json), all computed from the
per-run files results/tiny_*/seed*.npz and results/fa_sweep_tiny.json:
A  joint grading and screening with the Swin-T and DINOv2 embeddings (same head, protocol and runs);
B  leave-one-cereal-out choice of the stage-A detector (choose on three cereals, evaluate on the fourth);
C  detection of each foreign cereal separately (head, gate, Mahalanobis at 2.5% false alarms);
D  impurity recall pooled over the four cereals, per run, with an exact 95% Clopper-Pearson interval."""
import os, json
import numpy as np
from an2 import load_run, SCORERS, at_fa, auroc_foreign, two_stage, mf1_7, agg, cp, fmask, IM
from c2 import RES

TINY = ('wheat', 'maize', 'sorghum', 'rice'); out = {}

# A ---------------------------------------------------------------------------------------------
out['joint'] = {}
for bb in ('swin', 'dinov2'):
    out['joint'][bb] = {}
    for s in TINY:
        ds = load_run(f'tiny_{s}_{bb}_csplit_raw_cb')
        cc = {k: [SCORERS[k](d) for d in ds] for k in ('head', 'gate', 'maha')}
        r = dict(mf1_7=agg([100 * mf1_7(d['y_test'], d['pred']) for d in ds]),
                 recall=agg([100 * two_stage(d, 'default', 'ensemble')['recall'] for d in ds]))
        for k in cc:
            r['det_' + k] = agg([100 * at_fa(d, k, 0.025, scores=c)['foreign_det'] for d, c in zip(ds, cc[k])])
            r['auroc_' + k] = agg([100 * auroc_foreign(d, lambda _d, c=c: c) for d, c in zip(ds, cc[k])])
        out['joint'][bb][s] = r
        print('A', bb, s, round(r['mf1_7']['mean'], 1), round(r['det_head']['mean'], 1), round(r['det_maha']['mean'], 1), flush=True)

# B ---------------------------------------------------------------------------------------------
sw = json.load(open(os.path.join(RES, 'fa_sweep_tiny.json')))
cands = ['head', 'gate', 'maha', 'vim', 'knn']
out['loco'] = {}
for held in TINY:
    rest = [s for s in TINY if s != held]
    score = {k: float(np.mean([sw[s]['0.025'][k]['mean'] for s in rest])) for k in cands}
    pick = max(score, key=score.get)
    best = max(cands, key=lambda k: sw[held]['0.025'][k]['mean'])
    out['loco'][held] = dict(chosen=pick, chosen_det=sw[held]['0.025'][pick]['mean'], best=best,
                             best_det=sw[held]['0.025'][best]['mean'], mean_on_rest=score)
    print('B', held, pick, best, flush=True)

# C ---------------------------------------------------------------------------------------------
out['by_foreign'] = {}
for s in TINY:
    ds = load_run(f'tiny_{s}_swin_csplit_raw_cb'); out['by_foreign'][s] = {}
    for o in [x for x in TINY if x != s]:
        r = {}
        for k in ('head', 'gate', 'maha'):
            v = []
            for d in ds:
                sv, st, sf = SCORERS[k](d)
                m = fmask(d) & (d['foreign_species'] == o)
                v.append(100 * float((sf[m] > np.quantile(sv, 0.975)).mean()))
            r[k] = agg(v)
        r['n'] = int((fmask(ds[0]) & (ds[0]['foreign_species'] == o)).sum())
        out['by_foreign'][s][o] = r
print('C done', flush=True)

# D ---------------------------------------------------------------------------------------------
runs = {s: [two_stage(d, 'default', 'ensemble') for d in load_run(f'tiny_{s}_swin_csplit_raw_cb')] for s in TINY}
pooled = []
for k in range(5):
    rec = sum(runs[s][k]['im_recalled'] for s in TINY); n = sum(runs[s][k]['n_im'] for s in TINY)
    lo, hi = cp(rec, n); pooled.append(dict(recalled=rec, n=n, lower=100 * lo, upper=100 * hi))
out['pooled_recall'] = pooled
print('D', pooled[0], flush=True)

json.dump(out, open(os.path.join(RES, 'R4_extra.json'), 'w'), indent=1, default=float)
print('saved R4_extra.json')
