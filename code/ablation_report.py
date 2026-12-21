"""Head ablation and 16-epoch check (complete subsets, capture-day split, Swin-T, 3 seeds).
Reads results/full_{sp}_swin_csplit_raw_cb[_variant]/seed*.npz and writes results/ablation.json:
seven-class Macro-F1, screening (gate + head, default threshold), foreign-cereal detection at 2.5% false alarms
(head, gate, Mahalanobis) and Mahalanobis AUROC per variant, plus paired cluster-bootstrap differences in
Macro-F1 from the full head (added to the Holm family in R2.json)."""
import os, json
import numpy as np
import an2
from an2 import load_run, exists, mf1_7, two_stage, at_fa, auroc_foreign, SCORERS, agg, cluster_boot_diff
from c2 import RES

VAR = [('linear', 'Linear probe on pooled stage 4'), ('s4', 'Stage 4 only, no CBAM'),
       ('nocbam', 'Stages 2–4, no CBAM or channel attention'), ('full', 'Full head (Section 3.3)'),
       ('lam0', 'Full head without impurity loss (λ_IM = 0)'), ('e16', 'Full head, 16 epochs')]
out = {'variants': VAR}
cmp = []
for sp in ('maize', 'rice'):
    full = load_run(f'full_{sp}_swin_csplit_raw_cb')
    for v, lab in VAR:
        run = f'full_{sp}_swin_csplit_raw_cb' + ('' if v == 'full' else f'_{v}')
        if not exists(run):
            continue
        ds = full if v == 'full' else load_run(run)
        ss = [two_stage(d, 'default', 'ensemble') for d in ds]
        cc = [SCORERS['maha'](d) for d in ds]
        r = dict(mf1_7=agg([100 * mf1_7(d['y_test'], d['pred']) for d in ds]),
                 recall=agg([100 * s['recall'] for s in ss]),
                 referral=agg([100 * s['referral'] for s in ss]),
                 grain_rej=agg([100 * s['grain_rej_rate'] for s in ss]),
                 det_head=agg([100 * at_fa(d, 'head', 0.025)['foreign_det'] for d in ds]),
                 det_gate=agg([100 * at_fa(d, 'gate', 0.025)['foreign_det'] for d in ds]),
                 det_maha=agg([100 * at_fa(d, 'maha', 0.025, scores=c)['foreign_det'] for d, c in zip(ds, cc)]),
                 auroc_maha=agg([100 * auroc_foreign(d, lambda _d, c=c: c) for d, c in zip(ds, cc)]),
                 best_epoch_last=None, n=len(ds))
        if v != 'full':
            d_, lo, hi, p = cluster_boot_diff(ds, full)
            r['diff_vs_full'] = [d_, lo, hi, p]
            cmp.append((f'Complete {sp}: head ablation {v} - full', d_, lo, hi, p))
        out[f'{sp}_{v}'] = r
        print(f'{sp:6s} {v:7s} MF1 {r["mf1_7"]["mean"]:.2f}  recall {r["recall"]["mean"]:.1f}  '
              f'det head/gate/maha {r["det_head"]["mean"]:.1f}/{r["det_gate"]["mean"]:.1f}/{r["det_maha"]["mean"]:.1f}'
              + (f'  diff {r["diff_vs_full"][0]:+.2f} [{r["diff_vs_full"][1]:+.2f},{r["diff_vs_full"][2]:+.2f}]' if 'diff_vs_full' in r else ''),
              flush=True)

# best validation epoch of the 16-epoch runs
import re
for sp in ('maize', 'rice'):
    f = os.path.join(RES, f'full_{sp}_swin_csplit_raw_cb_e16', 'log.txt')
    if os.path.exists(f):
        be = []
        for blk in re.findall(r'((?:  seed \d+ epoch \d+/\d+ val Macro-F1 [\d.]+\n)+)', open(f).read()):
            v = [float(x) for x in re.findall(r'val Macro-F1 ([\d.]+)', blk)]
            be.append(v.index(max(v)) + 1)
        out[f'{sp}_e16']['best_epoch'] = be

json.dump(out, open(os.path.join(RES, 'ablation.json'), 'w'), indent=1, default=float)

# add the ablation comparisons to the Holm family of R2.json (labels replaced if already present)
R = json.load(open(os.path.join(RES, 'R2.json')))
R['holm'] = [h for h in R['holm'] if 'head ablation' not in h['label']]
R['holm'] += [dict(label=c[0], diff=c[1], lo=c[2], hi=c[3], p=c[4], p_holm=1.0) for c in cmp]
for h in R['holm']:
    h.pop('p_perc', None) if 'head ablation' in h['label'] else None
json.dump(R, open(os.path.join(RES, 'R2.json'), 'w'), indent=1, default=float)
print('saved ablation.json;', len(cmp), 'comparisons added to the Holm family (run holm_se.py next)')
