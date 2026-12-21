"""Metrics, exact intervals and paired cluster bootstrap for the revision experiments."""
import os, glob, json
import numpy as np
from scipy.stats import beta
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.covariance import LedoitWolf
from common import RES, FEAT, read_manifest

IM = 7


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def load_run(run):
    fs = sorted(glob.glob(os.path.join(RES, run, 'seed*.npz')))
    return [dict(np.load(f, allow_pickle=True)) for f in fs]


def macro_f1(y, p):
    return f1_score(y, p, labels=sorted(set(y.tolist())), average='macro')


def gate_scores(d, which='single', k=0):
    """returns (val, test, foreign) scores for gate k or the z-scored mean of all gates."""
    if which == 'single':
        return d['gate_val'][k], d['gate_test'][k], d['gate_foreign'][k]
    mu = d['gate_val'].mean(1, keepdims=True); sd = d['gate_val'].std(1, keepdims=True)
    z = lambda s: ((s - mu) / sd).mean(0)
    return z(d['gate_val']), z(d['gate_test']), z(d['gate_foreign'])


def screen(d, which='single', k=0, q=97.5):
    sv, st, sf = gate_scores(d, which, k)
    tau = np.percentile(sv, q)
    A_t, A_f = st > tau, sf > tau
    B_t, B_f = d['imp_test'] > 0, d['imp_foreign'] > 0
    y = d['y_test']; im = y == IM
    rej = A_t & B_t; ref = A_t ^ B_t
    grain_t = ~im
    out = dict(
        n_im=int(im.sum()), im_recalled=int((A_t | B_t)[im].sum()),
        recall=float((A_t | B_t)[im].mean()),
        n_rej=int(rej.sum()), rej_correct=int((rej & im).sum()),
        precision_rej=float((rej & im).sum() / max(rej.sum(), 1)),
        referral=float(ref.mean()), n_ref=int(ref.sum()), n_test=int(len(y)),
        foreign_det=float((A_f | B_f).mean()), n_foreign=int(len(sf)),
        head_foreign=float(B_f.mean()), head_recall=float(B_t[im].mean()),
        head_precision=float((B_t & im).sum() / max(B_t.sum(), 1)),
        gate_foreign=float(A_f.mean()), gate_flag=float(A_t.mean()), gate_recall=float(A_t[im].mean()),
        gate_precision=float((A_t & im).sum() / max(A_t.sum(), 1)),
        gate_auroc=float(roc_auc_score(np.r_[np.zeros(grain_t.sum()), np.ones(len(sf))], np.r_[st[grain_t], sf])),
        macro_f1=float(macro_f1(y, d['pred'])))
    return out


def summarise(run, which='single'):
    ds = load_run(run)
    per = []
    for d in ds:
        if which == 'single_all':  # every individual gate of every seed
            per += [screen(d, 'single', k) for k in range(d['gate_val'].shape[0])]
        else:
            per.append(screen(d, which))
    keys = per[0].keys()
    return dict(run=run, n=len(per), mean={k: float(np.mean([p[k] for p in per])) for k in keys},
                sd={k: float(np.std([p[k] for p in per], ddof=1)) if len(per) > 1 else 0.0 for k in keys},
                min={k: float(np.min([p[k] for p in per])) for k in keys},
                max={k: float(np.max([p[k] for p in per])) for k in keys}, per=per)


def cluster_boot_diff(runA, runB, B=2000, seed=0, metric='macro_f1'):
    """Paired cluster bootstrap over test groups of the seed-averaged Macro-F1 difference A - B.
    Both runs must share the same test rows. Returns (diff, lo, hi, p_two_sided)."""
    A, Bs = load_run(runA), load_run(runB)
    yA = A[0]['y_test']; g = A[0]['group_test']
    assert all((d['test_rows'] == A[0]['test_rows']).all() for d in A + Bs)
    ug, inv = np.unique(g, return_inverse=True)
    members = [np.where(inv == j)[0] for j in range(len(ug))]
    pa = [d['pred'] for d in A]; pb = [d['pred'] for d in Bs]
    point = np.mean([macro_f1(yA, p) for p in pa]) - np.mean([macro_f1(yA, p) for p in pb])
    rng = np.random.default_rng(seed); diffs = []
    for _ in range(B):
        ix = np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))])
        y = yA[ix]
        diffs.append(np.mean([macro_f1(y, p[ix]) for p in pa]) - np.mean([macro_f1(y, p[ix]) for p in pb]))
    diffs = np.array(diffs)
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return 100 * point, 100 * np.percentile(diffs, 2.5), 100 * np.percentile(diffs, 97.5), p


def colour_gate(manifest, species, other, split='split', mode='raw', feat_manifest_other=None):
    """Mahalanobis (Ledoit-Wolf) gate on colour descriptors; same 97.5th-percentile threshold."""
    rows = read_manifest(manifest)
    out = {}
    def sel(rs, sp, part):
        return np.array([i for i, r in enumerate(rs) if r['species'] == sp and r[split] == part])
    rows_o = read_manifest(feat_manifest_other) if feat_manifest_other else rows
    for nm in ('rgb', 'hsv', 'mom'):
        X = np.load(os.path.join(FEAT, f'colour_{manifest}_{mode}_{nm}.npy'))
        Xo = np.load(os.path.join(FEAT, f'colour_{feat_manifest_other or manifest}_{mode}_{nm}.npy'))
        y = np.array([int(r['label']) for r in rows])
        tr, va, te = sel(rows, species, 'train'), sel(rows, species, 'val'), sel(rows, species, 'test')
        fo = np.concatenate([sel(rows_o, o, 'test') for o in other])
        tr = tr[y[tr] != IM]; vag = va[y[va] != IM]
        lw = LedoitWolf().fit(X[tr]); s = lambda Z: lw.mahalanobis(Z)
        tau = np.percentile(s(X[vag]), 97.5)
        st, sf = s(X[te]), s(Xo[fo])
        im = y[te] == IM; fl = st > tau
        out[nm] = dict(recall=float(fl[im].mean()), precision=float((fl & im).sum() / max(fl.sum(), 1)),
                       foreign_det=float((sf > tau).mean()), flag=float(fl.mean()),
                       auroc=float(roc_auc_score(np.r_[np.zeros((~im).sum()), np.ones(len(sf))], np.r_[st[~im], sf])),
                       n_test=int(len(te)), n_im=int(im.sum()), n_foreign=int(len(fo)))
    return out


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvals, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj
