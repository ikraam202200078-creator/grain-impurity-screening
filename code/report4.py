"""Four-cereal analyses (wheat, maize, sorghum, rice; GrainSet-tiny) for the merged paper. Every value is computed
from the per-run files results/tiny_*/seed*.npz (and features/size_tiny.npy); writes results/R4.json.
Also appends the new paired comparisons to the Holm family of R2.json (run holm_se.py afterwards)."""
import os, json, glob
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, roc_auc_score
from sklearn.covariance import LedoitWolf
from an2 import (load_run, exists, mf1_7, two_stage, at_fa, auroc_foreign, SCORERS, agg, cluster_boot_diff, cp, IM,
                 union_at_fa, fmask)
from c2 import RES, FEAT, read_manifest

TINY = ('wheat', 'maize', 'sorghum', 'rice')
BB = ['swin', 'convnext', 'convnext+swin', 'swin_s', 'convnext_s', 'resnet50_a1', 'resnet50_tv', 'dinov2']
CLS = {'wheat': ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', 'BP', 'IM'], 'maize': ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', 'HD', 'IM'],
       'sorghum': ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', 'HD', 'IM'], 'rice': ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', 'UN', 'IM']}
R = {}; cmp = []


def grading(ds):
    out = {}
    for nm, f in (('mf1_7', lambda y, p: mf1_7(y, p)),
                  ('acc_7', lambda y, p: accuracy_score(y[y != IM], p[y != IM])),
                  ('prec_7', lambda y, p: precision_score(y[y != IM], p[y != IM], labels=sorted(set(y[y != IM])), average='macro', zero_division=0)),
                  ('rec_7', lambda y, p: recall_score(y[y != IM], p[y != IM], labels=sorted(set(y[y != IM])), average='macro', zero_division=0)),
                  ('mf1_8', lambda y, p: f1_score(y, p, labels=sorted(set(y)), average='macro', zero_division=0))):
        out[nm] = agg([100 * f(d['y_test'], d['pred']) for d in ds])
    return out


rows = read_manifest('tiny'); SZ = np.load(os.path.join(FEAT, 'size_tiny.npy'))
spc = np.array([r['species'] for r in rows]); yall = np.array([int(r['label']) for r in rows])

for sp in TINY:
    S = R[sp] = {}
    # ---------------- grading, capture-day split, all backbones
    S['grading_csplit'] = {bb: grading(load_run(f'tiny_{sp}_{bb}_csplit_raw_cb')) for bb in BB if exists(f'tiny_{sp}_{bb}_csplit_raw_cb')}
    # ---------------- grading, official split
    S['grading_tsplit'] = {bb: grading(load_run(f'tiny_{sp}_{bb}_tsplit_raw_cb')) for bb in BB if exists(f'tiny_{sp}_{bb}_tsplit_raw_cb')}
    if exists(f'tiny_{sp}_swin_tsplit_raw_cb'):
        A = load_run(f'tiny_{sp}_swin_tsplit_raw_cb')
        for bb in S['grading_tsplit']:
            if bb != 'swin':
                d_, lo, hi, p = cluster_boot_diff(A, load_run(f'tiny_{sp}_{bb}_tsplit_raw_cb'))
                S.setdefault('diff_tsplit', {})[bb] = [d_, lo, hi, p]
                cmp.append((f'Tiny {sp} official split: Swin-T - {bb}', d_, lo, hi, p))
    # ---------------- Swin-T: per-class F1, screening, detection
    ds = load_run(f'tiny_{sp}_swin_csplit_raw_cb')
    labs = sorted(set(ds[0]['y_test'].tolist()))
    pc = np.array([f1_score(d['y_test'], d['pred'], labels=labs, average=None, zero_division=0) for d in ds]) * 100
    S['per_class'] = {CLS[sp][c]: dict(mean=float(pc[:, i].mean()), sd=float(pc[:, i].std(ddof=1)),
                                       n_test=int((ds[0]['y_test'] == c).sum())) for i, c in enumerate(labs)}
    ss = [two_stage(d, 'default', 'ensemble') for d in ds]
    S['screen'] = {k: agg([100 * s[k] for s in ss]) for k in ('recall', 'referral', 'grain_rej_rate', 'precision_rej', 'foreign_det')}
    S['screen_counts'] = [{k: s[k] for k in ('im_recalled', 'n_im', 'grain_rejected', 'n_ref', 'n_test', 'foreign_found', 'n_foreign')} for s in ss]
    S['im_recall_cp_lower'] = min(100 * cp(s['im_recalled'], s['n_im'])[0] for s in ss)
    det, au = {}, {}
    for sc in ('head', 'gate', 'maha', 'vim', 'knn'):
        cc = [SCORERS[sc](d) for d in ds]
        det[sc] = agg([100 * at_fa(d, sc, 0.025, scores=c)['foreign_det'] for d, c in zip(ds, cc)])
        au[sc] = agg([100 * auroc_foreign(d, lambda _d, c=c: c) for d, c in zip(ds, cc)])
    det['union'] = agg([100 * union_at_fa(d, 0.025)['foreign_det'] for d in ds])
    S['detect'] = det; S['auroc'] = au
    # per foreign cereal (Mahalanobis, 2.5%)
    fsp = ds[0]['foreign_species']
    S['maha_by_foreign'] = {}
    for o in sorted(set(fsp.tolist())):
        v = []
        for d in ds:
            sv, st, sf = SCORERS['maha'](d); fm = fmask(d) & (d['foreign_species'] == o)
            v.append(100 * float((sf[fm] > np.quantile(sv, 0.975)).mean()))
        S['maha_by_foreign'][o] = agg(v)
    # ---------------- size and sharpness descriptors (deterministic; same rows as the Swin-T run)
    d0 = ds[0]
    tr = np.array([int(i) for i in d0['train_rows']]); va = np.array([int(i) for i in d0['val_rows']])
    te = np.array([int(i) for i in d0['test_rows']]); fo = np.array([int(i) for i in d0['foreign_rows']])
    tr = tr[yall[tr] != IM]; va = va[yall[va] != IM]; fo = fo[yall[fo] != IM]
    lw = LedoitWolf().fit(SZ[tr]); sv, st, sf = (lw.mahalanobis(SZ[i]) for i in (va, te, fo))
    g = yall[te] != IM
    S['size'] = dict(foreign_det=100 * float((sf > np.quantile(sv, 0.975)).mean()),
                     auroc=100 * float(roc_auc_score(np.r_[np.zeros(g.sum()), np.ones(len(sf))], np.r_[st[g], sf])),
                     im_recall=100 * float((st > np.quantile(sv, 0.975))[~g].mean()))
    # ---------------- head ablation (capture-day split)
    S['ablation'] = {}
    for v in ('linear', 's4', 'nocbam', 'full', 'lam0'):
        run = f'tiny_{sp}_swin_csplit_raw_cb' + ('' if v == 'full' else f'_{v}')
        if not exists(run):
            continue
        dv = ds if v == 'full' else load_run(run)
        cc = [SCORERS['maha'](d) for d in dv]
        r = dict(mf1_7=agg([100 * mf1_7(d['y_test'], d['pred']) for d in dv]),
                 det_maha=agg([100 * at_fa(d, 'maha', 0.025, scores=c)['foreign_det'] for d, c in zip(dv, cc)]),
                 det_head=agg([100 * at_fa(d, 'head', 0.025)['foreign_det'] for d in dv]))
        if v not in ('full', 'lam0'):
            r['recall'] = agg([100 * two_stage(d, 'default', 'ensemble')['recall'] for d in dv])
        if v != 'full':
            d_, lo, hi, p = cluster_boot_diff(dv, ds)
            r['diff_vs_full'] = [d_, lo, hi, p]
            cmp.append((f'Tiny {sp}: head ablation {v} - full', d_, lo, hi, p))
        S['ablation'][v] = r
    print(sp, 'Swin-T csplit MF1 %.1f' % S['grading_csplit']['swin']['mf1_7']['mean'],
          '| official', {k: round(v['mf1_7']['mean'], 1) for k, v in S['grading_tsplit'].items()},
          '| det maha %.1f size %.1f' % (det['maha']['mean'], S['size']['foreign_det']),
          '| ablation', {k: round(v['mf1_7']['mean'], 1) for k, v in S['ablation'].items()}, flush=True)

R['split_audit'] = json.load(open(os.path.join(RES, 'tiny_split_audit.json')))
json.dump(R, open(os.path.join(RES, 'R4.json'), 'w'), indent=1, default=float)
R2 = json.load(open(os.path.join(RES, 'R2.json')))
R2['holm'] = [h for h in R2['holm'] if not (h['label'].startswith('Tiny ') and ('official split' in h['label'] or 'head ablation' in h['label']))]
R2['holm'] += [dict(label=c[0], diff=c[1], lo=c[2], hi=c[3], p=c[4], p_holm=1.0) for c in cmp]
json.dump(R2, open(os.path.join(RES, 'R2.json'), 'w'), indent=1, default=float)
print('saved R4.json;', len(cmp), 'comparisons added to the Holm family')
