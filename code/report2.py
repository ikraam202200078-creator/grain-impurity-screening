"""Compute every number quoted in the revised manuscript and save results/R2.json.
Each block is skipped if its runs are not available yet."""
import os, json, glob, sys
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from c2 import RES, OLD_RES, OLD_FEAT, FEAT, DATA, read_manifest, IM
import an2
from an2 import (load_run, exists, mf1_7, mf1_8, two_stage, at_fa, union_at_fa, auroc_foreign, end_to_end,
                 prevalence_precision, cluster_boot_diff, holm, agg, cp, gate_scores, SCORERS)

R = {}
OTHER = {'rice': 'maize', 'maize': 'rice'}
ALPHAS = [0.005, 0.01, 0.025, 0.05, 0.10]
cmp_family = []  # (label, diff, lo, hi, p)


def per_seed(ds, f):
    return [f(d) for d in ds]


def screen_block(ds, with_dist=True):
    out = {}
    out['n_seeds'] = len(ds)
    out['mf1_8'] = agg(per_seed(ds, lambda d: 100 * mf1_8(d['y_test'], d['pred'])))
    out['mf1_7'] = agg(per_seed(ds, lambda d: 100 * mf1_7(d['y_test'], d['pred'])))
    for ht in ('default', 'cal'):
        for which in ('single', 'ensemble'):
            ss = per_seed(ds, lambda d: two_stage(d, ht, which))
            out[f'screen_{ht}_{which}'] = {k: agg([s[k] for s in ss]) for k in ss[0]}
            out[f'screen_{ht}_{which}']['counts'] = [{k: s[k] for k in ('im_recalled', 'n_im', 'im_rejected', 'n_rej', 'rej_correct',
                                                                         'grain_rejected', 'n_grain', 'n_ref', 'n_test',
                                                                         'foreign_found', 'n_foreign')} for s in ss]
            out[f'screen_{ht}_{which}']['recall_cp_lower'] = [100 * cp(s['im_recalled'], s['n_im'])[0] for s in ss]
            out[f'screen_{ht}_{which}']['foreign_cp'] = [[100 * x for x in cp(s['foreign_found'], s['n_foreign'])] for s in ss]
            # precision at realistic prevalence (pooled over seeds)
            pp = prevalence_precision(sum(s['im_rejected'] for s in ss), sum(s['n_im'] for s in ss),
                                      sum(s['grain_rejected'] for s in ss), sum(s['n_grain'] for s in ss))
            out[f'screen_{ht}_{which}']['prec_prev'] = {str(k): [100 * v[0], 100 * v[1]] for k, v in pp.items()}
            e2e = per_seed(ds, lambda d: end_to_end(d, ht, which))
            out[f'e2e_{ht}_{which}'] = {k: agg([e[k] for e in e2e]) for k in e2e[0]}
    # each individual gate of every seed (run-to-run variation of a single gate)
    sg = [two_stage({**d, 'gate_val': d['gate_val'][k:k + 1], 'gate_test': d['gate_test'][k:k + 1],
                     'gate_foreign': d['gate_foreign'][k:k + 1]}, 'default', 'single')['gate_foreign']
          for d in ds for k in range(d['gate_val'].shape[0])]
    out['single_gates_all'] = agg([100 * x for x in sg])
    scorers = ['head', 'gate_single', 'gate'] + (['knn', 'maha', 'vim'] if with_dist and 'h_train' in ds[0] else [])
    cache = {s: per_seed(ds, SCORERS[s]) for s in scorers}
    out['auroc'] = {s: agg([100 * auroc_foreign(d, lambda _d, sc=sc: sc) for d, sc in zip(ds, cache[s])]) for s in scorers}
    out['auroc_im'] = {}
    for s in scorers:  # impurities against grain test kernels
        vals = []
        for d, (sv, st, sf) in zip(ds, cache[s]):
            im = d['y_test'] == IM
            vals.append(100 * roc_auc_score(im.astype(int), st))
        out['auroc_im'][s] = agg(vals)
    out['fa'] = {}
    for a in ALPHAS:
        row = {}
        for s in scorers:
            rr = [at_fa(d, s, a, scores=sc) for d, sc in zip(ds, cache[s])]
            row[s] = {k: agg([100 * r[k] for r in rr]) for k in rr[0]}
        for s in [x for x in scorers if x not in ('head', 'gate_single')]:
            uu = [union_at_fa(d, a, stageA=sc) for d, sc in zip(ds, cache[s])]
            row['union_' + s] = {k: agg([100 * u[k] if k != 'q' else u[k] for u in uu]) for k in uu[0]}
        row['union'] = row['union_gate']
        out['fa'][str(a)] = row
    # two-stage rule with other stage-A scores (each threshold at the 97.5th percentile of validation grain)
    for s in [x for x in scorers if x in ('knn', 'maha', 'vim')]:
        for ht in ('default', 'cal'):
            ss = [two_stage(d, ht, stageA=sc) for d, sc in zip(ds, cache[s])]
            out[f'screen_{ht}_{s}'] = {k: agg([s_[k] for s_ in ss]) for k in ss[0]}
            out[f'screen_{ht}_{s}']['counts'] = [{k: s_[k] for k in ('im_recalled', 'n_im', 'im_rejected', 'n_rej', 'rej_correct',
                                                                      'grain_rejected', 'n_grain', 'n_ref', 'n_test', 'foreign_found', 'n_foreign')} for s_ in ss]
            pp = prevalence_precision(sum(s_['im_rejected'] for s_ in ss), sum(s_['n_im'] for s_ in ss),
                                      sum(s_['grain_rejected'] for s_ in ss), sum(s_['n_grain'] for s_ in ss))
            out[f'screen_{ht}_{s}']['prec_prev'] = {str(k): [100 * v[0], 100 * v[1]] for k, v in pp.items()}
            e2e = [end_to_end(d, ht, stageA=sc) for d, sc in zip(ds, cache[s])]
            out[f'e2e_{ht}_{s}'] = {k: agg([e[k] for e in e2e]) for k in e2e[0]}
    # ROC curves of seed 0 for the figure
    d = ds[0]; g = d['y_test'] != IM; fm = an2.fmask(d)
    out['roc0'] = {}
    for s in scorers:
        sv, st, sf = cache[s][0]
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(np.r_[np.zeros(g.sum()), np.ones(fm.sum())], np.r_[st[g], sf[fm]])
        k = np.unique(np.linspace(0, len(fpr) - 1, 400).astype(int))
        out['roc0'][s] = [fpr[k].tolist(), tpr[k].tolist()]
    return out


def colour_block(sp, split='csplit', rows_sel=None, mode='raw', feat=None, other_feat=None):
    """Mahalanobis (Ledoit-Wolf) gate on colour/size descriptors, 97.5th percentile of validation grain."""
    rows = read_manifest(f'{sp}_full'); ro = read_manifest(f'{OTHER[sp]}_full')
    def sets(rr, F, sel):
        y = np.array([int(r['label']) for r in rr]); s = np.array([r[split] for r in rr])
        keep = np.ones(len(rr), bool) if sel is None else np.isin(np.arange(len(rr)), sel)
        return y, s, keep
    out = {}
    for nm in (feat or ('rgb', 'hsv', 'mom')):
        X, Xo = nm[1], nm[2]
        y, s, keep = sets(rows, X, rows_sel[0] if rows_sel else None)
        yo, so, keepo = sets(ro, Xo, rows_sel[1] if rows_sel else None)
        tr = keep & (s == 'train') & (y != IM); va = keep & (s == 'val') & (y != IM); te = keep & (s == 'test')
        fo = keepo & (so == 'test') & (yo != IM)
        lw = LedoitWolf().fit(X[tr]); sc = lambda Z: lw.mahalanobis(Z)
        tau = np.percentile(sc(X[va]), 97.5)
        st, sf = sc(X[te]), sc(Xo[fo]); im = y[te] == IM
        fl = st > tau
        out[nm[0]] = dict(recall=100 * float(fl[im].mean()), precision=100 * float((fl & im).sum() / max(fl.sum(), 1)),
                          foreign_det=100 * float((sf > tau).mean()), grain_fa=100 * float(fl[~im].mean()),
                          auroc=100 * float(roc_auc_score(np.r_[np.zeros((~im).sum()), np.ones(len(sf))], np.r_[st[~im], sf])),
                          n_foreign=int(fo.sum()))
    return out


def full_rows_matrix(sp, kind, mode='raw'):
    if kind == 'size':
        return np.load(os.path.join(FEAT, f'size_{sp}_full.npy'))
    return np.load(os.path.join(OLD_FEAT, f'colour_{sp}_full_raw_{kind}.npy'))


# ------------------------------------------------------------------ A: complete subsets, capture-day split
for sp in ('maize', 'rice'):
    for arch in ('swin', 'convnext', 'convnext+swin'):
        run = f'full_{sp}_{arch}_csplit_raw_cb'
        if exists(run):
            print('A', run, flush=True)
            R[run] = screen_block(load_run(run), with_dist=(arch == 'swin'))
    # colour and size descriptors on the capture-day split
    try:
        feats = [(nm, full_rows_matrix(sp, nm), full_rows_matrix(OTHER[sp], nm)) for nm in ('rgb', 'hsv', 'mom')]
        if os.path.exists(os.path.join(FEAT, f'size_{sp}_full.npy')) and os.path.exists(os.path.join(FEAT, f'size_{OTHER[sp]}_full.npy')):
            feats.append(('size', full_rows_matrix(sp, 'size'), full_rows_matrix(OTHER[sp], 'size')))
        R[f'colour_full_{sp}'] = colour_block(sp, feat=feats)
    except Exception as e:
        print('colour', sp, e)

# ------------------------------------------------------------------ A2: paired bootstrap of detection differences at 2.5%
from an2 import det_boot
for sp in ('maize', 'rice'):
    run = f'full_{sp}_swin_csplit_raw_cb'
    if exists(run):
        ds = load_run(run); d0 = ds[0]
        ro = read_manifest(f'{OTHER[sp]}_full')
        days = np.array([ro[i]['cday'] for i in d0['foreign_rows']])[an2.fmask(d0)]
        R[f'detboot_{sp}'] = {}
        for a_, b_ in (('union', 'head'), ('gate', 'head'), ('union', 'gate'), ('maha', 'gate'), ('vim', 'gate'),
                       ('knn', 'gate'), ('union_maha', 'maha'), ('maha', 'head'), ('vim', 'maha')):
            r_ = det_boot(ds, a_, b_, days)
            R[f'detboot_{sp}'][f'{a_}-{b_}'] = r_
            cmp_family.append((f'Detection, {sp} model, 2.5%: {a_} - {b_}', *r_))
            print(sp, a_, b_, [round(x, 3) for x in r_], flush=True)

# ------------------------------------------------------------------ B: official split and earlier splits
for sp in ('maize', 'rice'):
    for spl in ('osplit', 'csplit_r1', 'csplit_r2'):
        run = f'full_{sp}_swin_{spl}_raw_cb'
        if exists(run):
            R[run] = screen_block(load_run(run), with_dist=True)
    for old in (f'full_{sp}_swin_split_raw_cb', f'full_{sp}_swin_rsplit_raw_cb', f'full_{sp}_hybrid_split_raw_cb',
                f'full_{sp}_convnext_split_raw_cb', f'full_{sp}_hybrid_rsplit_raw_cb'):
        fs = sorted(glob.glob(os.path.join(OLD_RES, old, 'seed*.npz')))
        if fs:
            ds = [dict(np.load(f, allow_pickle=True)) for f in fs]
            R['old_' + old] = dict(mf1_7=agg([100 * mf1_7(d['y_test'], d['pred']) for d in ds]),
                                   mf1_8=agg([100 * mf1_8(d['y_test'], d['pred']) for d in ds]),
                                   foreign_ens_noim=agg([100 * two_stage(d, 'default', 'ensemble')['foreign_det'] for d in ds]),
                                   foreign_ens_withim=agg([100 * float(((gate_scores(d)[2] > np.percentile(gate_scores(d)[0], 97.5)) |
                                                                         (d['imp_foreign'] > 0)).mean()) for d in ds]),
                                   head_noim=agg([100 * two_stage(d, 'default', 'ensemble')['head_foreign'] for d in ds]),
                                   head_withim=agg([100 * float((d['imp_foreign'] > 0).mean()) for d in ds]),
                                   cal_noim=agg([100 * two_stage(d, 'cal', 'ensemble')['foreign_det'] for d in ds]),
                                   recall=agg([100 * two_stage(d, 'default', 'ensemble')['recall'] for d in ds]))

# ------------------------------------------------------------------ C: controls (capture-day split, 6,000 training images)
for sp in ('maize', 'rice'):
    for mode in ('raw', 'masked', 'greyworld', 'grey'):
        run = f'full_{sp}_swin_csplit_{mode}_ctrl'
        if exists(run):
            ds = load_run(run)
            R[run] = dict(mf1_7=agg([100 * mf1_7(d['y_test'], d['pred']) for d in ds]),
                          screen={k: agg([100 * two_stage(d, 'default', 'ensemble')[k] for d in ds])
                                                            for k in ('recall', 'referral', 'foreign_det', 'gate_foreign', 'head_foreign')},
                          auroc_gate=agg([100 * auroc_foreign(d, 'gate') for d in ds]),
                          auroc_head=agg([100 * auroc_foreign(d, 'head') for d in ds]),
                          det_gate_ens=agg([100 * at_fa(d, 'gate', 0.025)['foreign_det'] for d in ds]))
            for sc_ in ('maha', 'vim', 'knn', 'head'):
                cc = [SCORERS[sc_](d) for d in ds]
                R[run]['auroc_' + sc_] = agg([100 * auroc_foreign(d, lambda _d, c=c: c) for d, c in zip(ds, cc)])
                R[run]['det_' + sc_] = agg([100 * at_fa(d, sc_, 0.025, scores=c)['foreign_det'] for d, c in zip(ds, cc)])
                R[run]['union_' + sc_] = agg([100 * union_at_fa(d, 0.025, stageA=c)['foreign_det'] for d, c in zip(ds, cc)])
            # colour descriptors on the same modified images and rows
            try:
                ctrl = np.load(os.path.join(DATA, f'ctrl_{sp}.npy')); ctrlo = np.load(os.path.join(DATA, f'ctrl_{OTHER[sp]}.npy'))
                feats = []
                for nm in ('rgb', 'hsv', 'mom'):
                    if mode == 'raw':
                        X, Xo = full_rows_matrix(sp, nm), full_rows_matrix(OTHER[sp], nm)
                    else:
                        def expand(s_, m_):
                            rows_n = len(read_manifest(f'{s_}_full'))
                            Z = np.load(os.path.join(FEAT, f'colour_{s_}_full_{m_}_c_{nm}.npy'))
                            ix = np.load(os.path.join(FEAT, f'colour_{s_}_full_{m_}_c_idx.npy'))
                            full = np.zeros((rows_n, Z.shape[1]), np.float32); full[ix] = Z
                            return full
                        X, Xo = expand(sp, mode), expand(OTHER[sp], mode)
                    feats.append((nm, X, Xo))
                tr_sub = np.load(os.path.join(DATA, f'ctrl_train_{sp}.npy'))
                rows = read_manifest(f'{sp}_full'); s = np.array([r['csplit'] for r in rows])
                sel = np.concatenate([tr_sub, np.where(s != 'train')[0]])
                R[run]['colour'] = colour_block(sp, rows_sel=(sel, ctrlo), feat=feats)
            except Exception as e:
                print('ctrl colour', run, e)

# ------------------------------------------------------------------ D: paired comparisons, complete subsets
for sp in ('maize', 'rice'):
    for a_, b_ in (('swin', 'convnext'), ('convnext+swin', 'swin'), ('convnext+swin', 'convnext')):
        ra, rb = f'full_{sp}_{a_}_csplit_raw_cb', f'full_{sp}_{b_}_csplit_raw_cb'
        if exists(ra) and exists(rb):
            d, lo, hi, p = cluster_boot_diff(load_run(ra), load_run(rb))
            R[f'diff_full_{sp}_{a_}-{b_}'] = [d, lo, hi, p]
            cmp_family.append((f'Complete {sp}: {a_} - {b_}', d, lo, hi, p))
    ra, rb = f'full_{sp}_swin_csplit_raw_ce', f'full_{sp}_swin_csplit_raw_cb'
    if exists(ra) and exists(rb):
        d, lo, hi, p = cluster_boot_diff(load_run(ra), load_run(rb))
        R[f'diff_full_{sp}_ce-cb'] = [d, lo, hi, p]
        R[f'full_{sp}_swin_csplit_raw_ce'] = dict(mf1_7=agg([100 * mf1_7(x['y_test'], x['pred']) for x in load_run(ra)]))
        cmp_family.append((f'Complete {sp}: CE - CB (Swin-T)', d, lo, hi, p))

# ------------------------------------------------------------------ E: GrainSet-tiny
TINY = ('wheat', 'maize', 'sorghum', 'rice')
BBS = ['swin', 'convnext', 'convnext+swin', 'resnet50_a1', 'resnet50_tv', 'dinov2', 'swin_s', 'convnext_s']
for sp in TINY:
    for bb in BBS:
        run = f'tiny_{sp}_{bb}_csplit_raw_cb'
        if exists(run):
            ds = load_run(run)
            R[run] = dict(mf1_7=agg([100 * mf1_7(d['y_test'], d['pred']) for d in ds]),
                          mf1_8=agg([100 * mf1_8(d['y_test'], d['pred']) for d in ds]))
            if bb in ('swin', 'convnext+swin'):
                ss = [two_stage(d, 'default', 'ensemble') for d in ds]
                R[run]['screen'] = {k: agg([100 * s[k] if isinstance(s[k], float) else s[k] for s in ss]) for k in ss[0]}
                R[run]['counts'] = [{k: s[k] for k in ('im_recalled', 'n_im', 'n_rej', 'rej_correct', 'grain_rejected', 'n_ref',
                                                       'n_test', 'foreign_found', 'n_foreign')} for s in ss]
                R[run]['auroc_gate'] = agg([100 * auroc_foreign(d, 'gate') for d in ds])
                R[run]['auroc_head'] = agg([100 * auroc_foreign(d, 'head') for d in ds])
                R[run]['head_alone'] = {k: agg([100 * at for at in v]) for k, v in
                                        dict(recall=[float((d['imp_test'] > 0)[d['y_test'] == IM].mean()) for d in ds],
                                             foreign=[float((d['imp_foreign'] > 0)[an2.fmask(d)].mean()) for d in ds]).items()}
                R[run]['fa'] = {s: agg([100 * at_fa(d, s, 0.025)['foreign_det'] for d in ds]) for s in ('head', 'gate')}
                R[run]['fa']['union'] = agg([100 * union_at_fa(d, 0.025)['foreign_det'] for d in ds])
                for sc_ in ('maha', 'vim', 'knn'):
                    cc = [SCORERS[sc_](d) for d in ds]
                    R[run]['fa'][sc_] = agg([100 * at_fa(d, sc_, 0.025, scores=c)['foreign_det'] for d, c in zip(ds, cc)])
                    R[run]['fa']['union_' + sc_] = agg([100 * union_at_fa(d, 0.025, stageA=c)['foreign_det'] for d, c in zip(ds, cc)])
                    R[run]['auroc_' + sc_] = agg([100 * auroc_foreign(d, lambda _d, c=c: c) for d, c in zip(ds, cc)])
                    ss2 = [two_stage(d, 'default', stageA=c) for d, c in zip(ds, cc)]
                    R[run]['screen_' + sc_] = {k: agg([100 * x[k] if isinstance(x[k], float) else x[k] for x in ss2]) for k in ss2[0]}
    for m in ('masked', 'greyworld', 'lowres'):
        run = f'tiny_{sp}_swin_csplit_{m}_cb'
        if exists(run):
            ds = load_run(run)
            R[run] = dict(mf1_7=agg([100 * mf1_7(d['y_test'], d['pred']) for d in ds]),
                          recall=agg([100 * two_stage(d, 'default', 'ensemble')['recall'] for d in ds]),
                          auroc_gate=agg([100 * auroc_foreign(d, 'gate') for d in ds]),
                          det=agg([100 * two_stage(d, 'default', 'ensemble')['foreign_det'] for d in ds]))
            cc = [SCORERS['maha'](d) for d in ds]
            R[run]['auroc_maha'] = agg([100 * auroc_foreign(d, lambda _d, c=c: c) for d, c in zip(ds, cc)])
            R[run]['det_maha'] = agg([100 * at_fa(d, 'maha', 0.025, scores=c)['foreign_det'] for d, c in zip(ds, cc)])
    for l in ('ce', 'focal', 'ldam', 'la', 'cbcrt'):
        run = f'tiny_{sp}_swin_csplit_raw_{l}'
        if exists(run):
            ds = load_run(run)
            R[run] = dict(mf1_7=agg([100 * mf1_7(d['y_test'], d['pred']) for d in ds]))
            if l == 'ce' and exists(f'tiny_{sp}_swin_csplit_raw_cb'):
                d_, lo, hi, p = cluster_boot_diff(load_run(f'tiny_{sp}_swin_csplit_raw_cb'), ds)
                R[f'diff_tiny_{sp}_cb-ce'] = [d_, lo, hi, p]
    # backbone comparisons against Swin-T
    if exists(f'tiny_{sp}_swin_csplit_raw_cb'):
        A = load_run(f'tiny_{sp}_swin_csplit_raw_cb')
        for bb in BBS[1:]:
            if exists(f'tiny_{sp}_{bb}_csplit_raw_cb'):
                d_, lo, hi, p = cluster_boot_diff(A, load_run(f'tiny_{sp}_{bb}_csplit_raw_cb'))
                R[f'diff_tiny_{sp}_swin-{bb}'] = [d_, lo, hi, p]
                cmp_family.append((f'Tiny {sp}: Swin-T - {bb}', d_, lo, hi, p))
    # tiny colour histograms
    try:
        rows = read_manifest('tiny'); y = np.array([int(r['label']) for r in rows]); s = np.array([r['csplit'] for r in rows])
        spc = np.array([r['species'] for r in rows])
        R[f'tiny_colour_{sp}'] = {}
        for nm in ('rgb', 'hsv'):
            X = np.load(os.path.join(OLD_FEAT, f'colour_tiny_raw_{nm}.npy'))
            tr = (spc == sp) & (s == 'train') & (y != IM); va = (spc == sp) & (s == 'val') & (y != IM)
            te = (spc == sp) & (s == 'test'); fo = (spc != sp) & (s == 'test') & (y != IM)
            lw = LedoitWolf().fit(X[tr]); tau = np.percentile(lw.mahalanobis(X[va]), 97.5)
            st = lw.mahalanobis(X[te]); sf = lw.mahalanobis(X[fo]); im = y[te] == IM
            R[f'tiny_colour_{sp}'][nm] = dict(recall=100 * float((st > tau)[im].mean()), foreign_det=100 * float((sf > tau).mean()),
                                              auroc=100 * float(roc_auc_score(np.r_[np.zeros((~im).sum()), np.ones(len(sf))], np.r_[st[~im], sf])))
    except Exception as e:
        print('tiny colour', e)

# ------------------------------------------------------------------ F: fine-tuning
def ft_runs(bb, arm, sp):
    fs = sorted(glob.glob(os.path.join(RES, f'tiny_finetune_{bb}_{arm}', f'{sp}_seed*.npz')))
    return [dict(np.load(f, allow_pickle=True)) for f in fs]


for sp in TINY:
    for bb in ('swin', 'resnet'):
        for arm in ('ft', 'linconv'):
            ds = ft_runs(bb, arm, sp)
            if ds:
                R[f'ft_{bb}_{arm}_{sp}'] = dict(mf1_7=agg([100 * mf1_7(d['y_test'], d['pred']) for d in ds]),
                                                cfg=[d['cfg'].tolist() for d in ds])
        ft = ft_runs(bb, 'ft', sp)
        refs = {'linconv': ft_runs(bb, 'linconv', sp)}
        head_run = f'tiny_{sp}_{"swin" if bb == "swin" else "resnet50_a1"}_csplit_raw_cb'
        if exists(head_run):
            refs['head'] = load_run(head_run)
        for nm, ref in refs.items():
            if ft and ref:
                d_, lo, hi, p = cluster_boot_diff(ft, ref)
                R[f'diff_ft_{bb}_{sp}_ft-{nm}'] = [d_, lo, hi, p]
                cmp_family.append((f'Tiny {sp}: {bb} last stage fine-tuned - frozen {nm}', d_, lo, hi, p))

# ------------------------------------------------------------------ Holm over every reported paired comparison
if cmp_family:
    adj = holm([c[4] for c in cmp_family])
    R['holm'] = [dict(label=c[0], diff=c[1], lo=c[2], hi=c[3], p=c[4], p_holm=float(a)) for c, a in zip(cmp_family, adj)]
    for h in R['holm']:
        print(f"{h['label']:60s} {h['diff']:+6.2f} [{h['lo']:+.2f},{h['hi']:+.2f}] p={h['p']:.4f} holm={h['p_holm']:.4f}")
for f in ('split_audit.json',):
    R['split_audit'] = json.load(open(os.path.join(RES, f)))
json.dump(R, open(os.path.join(RES, 'R2.json'), 'w'), indent=1, default=float)
print('saved', len(R), 'blocks')
