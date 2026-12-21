"""Analysis library of the second revision.

Changes with respect to the first revision's analyze.py
 * foreign-cereal sets contain only kernels of the other cereal (impurity images of the other species removed);
 * every detector can be compared at a matched false-alarm rate on validation grain kernels;
 * further distance scores (KNN, class-conditional Mahalanobis, ViM) on the same embedding h;
 * grading is scored over the seven grain classes, and an end-to-end score grades only the crops the screen passes;
 * bootstrap p-values use the +1 correction and a fixed class set.
"""
import os, glob
import numpy as np
from scipy.stats import beta
from scipy.optimize import brentq
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.covariance import LedoitWolf
from c2 import RES, IM

GRAIN = list(range(7))


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def load_run(run):
    fs = sorted(glob.glob(os.path.join(RES, run, 'seed*.npz')))
    return [dict(np.load(f, allow_pickle=True)) for f in fs]


def exists(run):
    return len(glob.glob(os.path.join(RES, run, 'seed*.npz'))) > 0


# ---------------------------------------------------------------- grading
def mf1_8(y, p, labels=None):
    return f1_score(y, p, labels=labels if labels is not None else sorted(set(y.tolist())), average='macro', zero_division=0)


def mf1_7(y, p, labels=None):
    """Macro-F1 over the grain classes: impurity images removed from the reference; a grain kernel predicted
    as impurity counts as an error of its class."""
    g = y != IM
    lab = labels if labels is not None else sorted(set(y[g].tolist()))
    return f1_score(y[g], p[g], labels=lab, average='macro', zero_division=0)


# ---------------------------------------------------------------- gate scores and embeddings
def gate_scores(d, which='ensemble', k=0):
    if which == 'single':
        return d['gate_val'][k], d['gate_test'][k], d['gate_foreign'][k]
    mu = d['gate_val'].mean(1, keepdims=True); sd = d['gate_val'].std(1, keepdims=True)
    z = lambda s: ((s - mu) / sd).mean(0)
    return z(d['gate_val']), z(d['gate_test']), z(d['gate_foreign'])


def _norm(h):
    h = h.astype(np.float32)
    return h / np.linalg.norm(h, axis=1, keepdims=True).clip(1e-8)


def knn_scores(d, k=10):
    """deep nearest neighbours (cosine, k=10) to the training grain kernels."""
    bank = _norm(d['h_train'][d['y_train'] != IM])
    def s(h):
        out = []
        for i in range(0, len(h), 2048):
            sim = _norm(h[i:i + 2048]) @ bank.T
            out.append(-np.sort(sim, 1)[:, -k])
        return np.concatenate(out) if out else np.zeros(0)
    gv = d['y_val'] != IM
    return s(d['h_val'][gv]), s(d['h_test']), s(d['h_foreign'])


def maha_scores(d):
    """class-conditional Mahalanobis distance (shared Ledoit-Wolf covariance) to the nearest grain class."""
    H = d['h_train'].astype(np.float64); y = d['y_train']
    cls = [c for c in GRAIN if (y == c).any()]
    mus = np.stack([H[y == c].mean(0) for c in cls])
    lw = LedoitWolf().fit(np.concatenate([H[y == c] - mus[j] for j, c in enumerate(cls)]))
    P = lw.precision_
    def s(h):
        h = h.astype(np.float64)
        return np.min(np.stack([np.einsum('ij,jk,ik->i', h - m, P, h - m) for m in mus]), 0)
    gv = d['y_val'] != IM
    return s(d['h_val'][gv]), s(d['h_test']), s(d['h_foreign'])


def vim_scores(d, D=None):
    """ViM (virtual-logit matching): residual norm outside the principal subspace of the training features,
    scaled by alpha, minus the log-sum-exp of the grade logits; the origin is u = -pinv(W) b."""
    W, b = d['W_grade'].astype(np.float64), d['b_grade'].astype(np.float64)
    u = -np.linalg.pinv(W) @ b
    H = d['h_train'].astype(np.float64)[d['y_train'] != IM]
    D = D or H.shape[1] // 2
    C = np.cov((H - u).T)
    eigval, eigvec = np.linalg.eigh(C)
    NS = eigvec[:, np.argsort(eigval)[::-1][D:]]
    res = lambda h: np.linalg.norm((h.astype(np.float64) - u) @ NS, axis=1)
    logit = lambda h: h.astype(np.float64) @ W.T + b
    alpha = logit(H).max(1).mean() / res(H).mean()
    def s(h):
        L = logit(h); m = L.max(1, keepdims=True)
        return alpha * res(h) - (m[:, 0] + np.log(np.exp(L - m).sum(1)))
    gv = d['y_val'] != IM
    return s(d['h_val'][gv]), s(d['h_test']), s(d['h_foreign'])


def head_scores(d):
    return d['imp_val'], d['imp_test'], d['imp_foreign']


SCORERS = {'head': head_scores, 'gate_single': lambda d: gate_scores(d, 'single'),
           'gate': lambda d: gate_scores(d, 'ensemble'), 'knn': knn_scores, 'maha': maha_scores, 'vim': vim_scores}


# ---------------------------------------------------------------- screening
def fmask(d):
    """foreign set = kernels of the other cereal only (impurities of the other species excluded)."""
    return d['y_foreign'] != IM


def two_stage(d, head_thr='default', which='ensemble', q=97.5, stageA=None):
    """paper's rule. head_thr: 'default' (logit > 0) or 'cal' (97.5th percentile of validation grain scores).
    stageA: optional (val, test, foreign) scores replacing the Deep SVDD gate."""
    sv, st, sf = stageA if stageA is not None else gate_scores(d, which)
    ta = np.percentile(sv, q)
    tb = 0.0 if head_thr == 'default' else np.percentile(d['imp_val'], q)
    A_t, A_f, A_v = st > ta, sf > ta, sv > ta
    B_t, B_f, B_v = d['imp_test'] > tb, d['imp_foreign'] > tb, d['imp_val'] > tb
    y = d['y_test']; im = y == IM; g = ~im; fm = fmask(d)
    rej, ref = A_t & B_t, A_t ^ B_t
    return dict(
        n_im=int(im.sum()), im_recalled=int((A_t | B_t)[im].sum()), recall=float((A_t | B_t)[im].mean()),
        im_rejected=int(rej[im].sum()), n_rej=int(rej.sum()), rej_correct=int((rej & im).sum()),
        precision_rej=float((rej & im).sum() / max(rej.sum(), 1)),
        grain_rejected=int((rej & g).sum()), n_grain=int(g.sum()), grain_rej_rate=float((rej & g).mean() / g.mean()),
        referral=float(ref.mean()), n_ref=int(ref.sum()), n_test=int(len(y)),
        grain_flag_test=float((A_t | B_t)[g].mean()), grain_flag_val=float((A_v | B_v).mean()),
        foreign_det=float((A_f | B_f)[fm].mean()), foreign_rejected=float((A_f & B_f)[fm].mean()),
        n_foreign=int(fm.sum()), foreign_found=int((A_f | B_f)[fm].sum()),
        head_foreign=float(B_f[fm].mean()), gate_foreign=float(A_f[fm].mean()),
        head_recall=float(B_t[im].mean()), gate_recall=float(A_t[im].mean()))


def auroc_foreign(d, scorer):
    """grain test kernels of the inspected species against kernels of the other cereal."""
    sv, st, sf = SCORERS[scorer](d) if isinstance(scorer, str) else scorer(d)
    g = d['y_test'] != IM; fm = fmask(d)
    return float(roc_auc_score(np.r_[np.zeros(g.sum()), np.ones(fm.sum())], np.r_[st[g], sf[fm]]))


def at_fa(d, scorer, alpha=0.025, scores=None):
    """single detector thresholded at a false-alarm rate alpha on validation grain kernels."""
    sv, st, sf = scores if scores is not None else SCORERS[scorer](d)
    t = np.quantile(sv, 1 - alpha)
    y = d['y_test']; im = y == IM; g = ~im; fm = fmask(d)
    return dict(foreign_det=float((sf > t)[fm].mean()), im_recall=float((st > t)[im].mean()),
                grain_fa_test=float((st > t)[g].mean()), grain_fa_val=float((sv > t).mean()))


def union_at_fa(d, alpha=0.025, which='ensemble', stageA=None):
    """two-stage OR rule with both thresholds at the same validation quantile, chosen so that the
    union flags a fraction alpha of validation grain kernels. stageA: (val, test, foreign) scores of the
    stage-A detector (default: Deep SVDD gate ensemble)."""
    sv, st, sf = stageA if stageA is not None else gate_scores(d, which)
    hv, ht, hf = d['imp_val'], d['imp_test'], d['imp_foreign']
    f = lambda q: ((sv > np.quantile(sv, q)) | (hv > np.quantile(hv, q))).mean() - alpha
    q = brentq(f, 1 - alpha, 1 - alpha / 2 - 1e-9) if f(1 - alpha / 2 - 1e-9) < 0 else 1 - alpha / 2
    ta, tb = np.quantile(sv, q), np.quantile(hv, q)
    y = d['y_test']; im = y == IM; g = ~im; fm = fmask(d)
    A_t, A_f, B_t, B_f = st > ta, sf > ta, ht > tb, hf > tb
    return dict(foreign_det=float((A_f | B_f)[fm].mean()), im_recall=float((A_t | B_t)[im].mean()),
                grain_fa_test=float((A_t | B_t)[g].mean()), q=float(q),
                gate_only_part=float((A_f & ~B_f)[fm].mean()), head_only_part=float((B_f & ~A_f)[fm].mean()))


def end_to_end(d, head_thr='default', which='ensemble', q=97.5, stageA=None):
    """screen first (rejected or referred crops leave the automatic stream), then grade what passes."""
    sv, st, _ = stageA if stageA is not None else gate_scores(d, which)
    ta = np.percentile(sv, q); tb = 0.0 if head_thr == 'default' else np.percentile(d['imp_val'], q)
    flag = (st > ta) | (d['imp_test'] > tb)
    y, p = d['y_test'], d['pred']; g = y != IM
    keep = ~flag
    lab = sorted(set(y[g].tolist()))
    return dict(passed_grain=float(keep[g].mean()), passed_im=int(keep[~g].sum()),
                mf1_7_passed=float(f1_score(y[keep & g], p[keep & g], labels=lab, average='macro', zero_division=0)),
                mf1_7_all=float(mf1_7(y, p)))


def prevalence_precision(n_im_rej, n_im, n_grain_rej, n_grain, pis=(0.005, 0.01, 0.02)):
    """precision of automatic rejection at impurity prevalence pi, from the rejection rates of impurities and
    grain; 'lower' uses the exact 95% upper bound of the grain rejection rate."""
    tpr = n_im_rej / n_im; fpr = n_grain_rej / n_grain; fpr_hi = cp(n_grain_rej, n_grain)[1]
    out = {}
    for pi in pis:
        out[pi] = (pi * tpr / (pi * tpr + (1 - pi) * fpr) if tpr + fpr > 0 else float('nan'),
                   pi * tpr / (pi * tpr + (1 - pi) * fpr_hi))
    return out


# ---------------------------------------------------------------- statistics
def cluster_boot_diff(A, Bs, B=2000, seed=0, metric=mf1_7):
    """paired cluster bootstrap (resampling test groups) of the seed-averaged difference metric(A) - metric(B).
    The class set is fixed to the classes present in the full test set; p-value with the +1 correction."""
    yA = A[0]['y_test']; g = A[0]['group_test']
    assert all((d['test_rows'] == A[0]['test_rows']).all() for d in A + Bs)
    lab = sorted(set(yA[yA != IM].tolist())) if metric is mf1_7 else sorted(set(yA.tolist()))
    ug, inv = np.unique(g, return_inverse=True)
    members = [np.where(inv == j)[0] for j in range(len(ug))]
    pa = [d['pred'] for d in A]; pb = [d['pred'] for d in Bs]
    point = np.mean([metric(yA, p, lab) for p in pa]) - np.mean([metric(yA, p, lab) for p in pb])
    rng = np.random.default_rng(seed); diffs = np.empty(B)
    for i in range(B):
        ix = np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))])
        y = yA[ix]
        diffs[i] = np.mean([metric(y, p[ix], lab) for p in pa]) - np.mean([metric(y, p[ix], lab) for p in pb])
    p = min(1.0, 2 * min((1 + (diffs <= 0).sum()) / (B + 1), (1 + (diffs >= 0).sum()) / (B + 1)))
    return 100 * point, 100 * np.percentile(diffs, 2.5), 100 * np.percentile(diffs, 97.5), p


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def agg(vals):
    v = np.asarray(vals, float)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, min=float(v.min()), max=float(v.max()),
                per=[float(x) for x in v])


_SC_CACHE = {}


def _scores(d, kind):
    key = (id(d), kind)
    if key not in _SC_CACHE:
        _SC_CACHE[key] = SCORERS[kind](d)
    return _SC_CACHE[key]


def flags_at_fa(d, kind, alpha=0.025):
    """boolean flags on the foreign set (impurities excluded) for a detector or the two-stage union at alpha."""
    fm = fmask(d)
    if kind.startswith('union'):
        sc = kind.split('_', 1)[1] if '_' in kind else 'gate'
        sv, st, sf = _scores(d, sc)
        hv, hf = d['imp_val'], d['imp_foreign']
        f = lambda q: ((sv > np.quantile(sv, q)) | (hv > np.quantile(hv, q))).mean() - alpha
        q = brentq(f, 1 - alpha, 1 - alpha / 2 - 1e-9) if f(1 - alpha / 2 - 1e-9) < 0 else 1 - alpha / 2
        return ((sf > np.quantile(sv, q)) | (hf > np.quantile(hv, q)))[fm]
    sv, st, sf = _scores(d, kind)
    return (sf > np.quantile(sv, 1 - alpha))[fm]


def det_boot(ds, a, b, groups, alpha=0.025, B=2000, seed=0):
    """paired cluster bootstrap of the seed-averaged difference in foreign-cereal detection (a - b), %,
    resampling capture days of the foreign kernels. groups: capture-day id per foreign kernel (impurities excluded)."""
    FA = np.mean([flags_at_fa(d, a, alpha) for d in ds], 0); FB = np.mean([flags_at_fa(d, b, alpha) for d in ds], 0)
    diff = FA - FB
    ug, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, diff); n = np.bincount(inv)
    rng = np.random.default_rng(seed); out = np.empty(B)
    for i in range(B):
        j = rng.integers(0, len(ug), len(ug)); out[i] = s[j].sum() / n[j].sum()
    p = min(1.0, 2 * min((1 + (out <= 0).sum()) / (B + 1), (1 + (out >= 0).sum()) / (B + 1)))
    return 100 * diff.mean(), 100 * np.percentile(out, 2.5), 100 * np.percentile(out, 97.5), p
