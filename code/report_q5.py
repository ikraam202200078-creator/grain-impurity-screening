"""Repeated GrainSet-tiny capture-day splits and the 16-epoch check (results/R4_q5.json), computed from the per-run
files written by q5.sh:
- for each cereal and each of the three capture-day splits (csplit, csplit_r1, csplit_r2), Swin-T and DINOv2:
  seven-class Macro-F1, impurity recall of the two-stage rule, and detection of kernels of the other three cereals at
  2.5% false alarms by the impurity classifier, the Deep SVDD gate and the Mahalanobis distance;
- for the complete rice and maize subsets, the 16-epoch Swin-T runs against the published 8-epoch runs (same seeds and
  initialisation): Macro-F1, paired cluster-bootstrap difference, best validation epoch, Mahalanobis detection."""
import os, re, json
import numpy as np
from an2 import load_run, exists, SCORERS, at_fa, two_stage, mf1_7, agg, cluster_boot_diff
from c2 import RES

TINY = ('wheat', 'maize', 'sorghum', 'rice'); SPL = ('csplit', 'csplit_r1', 'csplit_r2')
out = {'repeats': {}, 'e16': {}}
for s in TINY:
    out['repeats'][s] = {}
    for bb in ('swin', 'dinov2'):
        out['repeats'][s][bb] = {}
        for spl in SPL:
            run = f'tiny_{s}_{bb}_{spl}_raw_cb'
            if not exists(run):
                continue
            ds = load_run(run)
            r = dict(mf1_7=agg([100 * mf1_7(d['y_test'], d['pred']) for d in ds]),
                     recall=agg([100 * two_stage(d, 'default', 'ensemble')['recall'] for d in ds]),
                     im_recalled=[two_stage(d, 'default', 'ensemble')['im_recalled'] for d in ds],
                     n_im=two_stage(ds[0], 'default', 'ensemble')['n_im'], n_test=int(len(ds[0]['y_test'])))
            for k in ('head', 'gate', 'maha'):
                r['det_' + k] = agg([100 * at_fa(d, k, 0.025)['foreign_det'] for d in ds])
            out['repeats'][s][bb][spl] = r
            print(s, bb, spl, f'MF1 {r["mf1_7"]["mean"]:.1f}', f'det head/gate/maha {r["det_head"]["mean"]:.1f}/'
                  f'{r["det_gate"]["mean"]:.1f}/{r["det_maha"]["mean"]:.1f}', flush=True)

for sp in ('maize', 'rice'):
    run = f'full_{sp}_swin_csplit_raw_cb_e16'
    if not exists(run):
        continue
    d16, d8 = load_run(run), load_run(f'full_{sp}_swin_csplit_raw_cb')
    dd = cluster_boot_diff(d16, d8)
    be = []
    for blk in re.findall(r'((?:  seed \d+ epoch \d+/\d+ val Macro-F1 [\d.]+\n)+)', open(os.path.join(RES, run, 'log.txt')).read()):
        v = [float(x) for x in re.findall(r'val Macro-F1 ([\d.]+)', blk)]; be.append(v.index(max(v)) + 1)
    out['e16'][sp] = dict(mf1_7_16=agg([100 * mf1_7(d['y_test'], d['pred']) for d in d16]),
                          mf1_7_8=agg([100 * mf1_7(d['y_test'], d['pred']) for d in d8]),
                          diff=list(dd), best_epoch=be,
                          det_maha_16=agg([100 * at_fa(d, 'maha', 0.025)['foreign_det'] for d in d16]),
                          det_maha_8=agg([100 * at_fa(d, 'maha', 0.025)['foreign_det'] for d in d8]),
                          recall_16=agg([100 * two_stage(d, 'default', 'ensemble')['recall'] for d in d16]))
    print(sp, 'e16', out['e16'][sp]['mf1_7_16']['mean'], 'vs', out['e16'][sp]['mf1_7_8']['mean'], 'diff', [round(x, 2) for x in dd], 'best epochs', be, flush=True)

json.dump(out, open(os.path.join(RES, 'R4_q5.json'), 'w'), indent=1, default=float)
print('saved R4_q5.json')
