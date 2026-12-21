"""Figures 7 and 8 for all four cereals (600 dpi PNG + PDF), computed from the per-run files:
fig_roc_all.png  ROC curves, kernels of unseen cereals (impurities excluded) against grain test kernels:
                 wheat, maize, sorghum, rice on GrainSet-tiny (foreign: the three other cereals) and the complete
                 maize and rice subsets (foreign: the other cereal); run 0 shown, AUROC mean (range) in the legend.
fig_fa_all.png   detection of those kernels against the false-alarm rate on validation grain (0.5-10%), mean over
                 runs with a minimum-maximum band. The GrainSet-tiny sweep is computed here and saved to
                 results/fa_sweep_tiny.json; the complete-subset sweep is read from R2.json (report2.py)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.covariance import LedoitWolf
from c2 import RES, FIG, OLD_FEAT, read_manifest
from an2 import load_run, SCORERS, at_fa, union_at_fa, IM, fmask
from figs_results import C, LAB, LS, style, colour_roc, TXT, AXC

R2 = json.load(open(os.path.join(RES, 'R2.json'))); R4 = json.load(open(os.path.join(RES, 'R4.json')))
TINY = ('wheat', 'maize', 'sorghum', 'rice'); SC = ['vim', 'maha', 'knn', 'head', 'gate']
ALPHAS = [0.005, 0.01, 0.025, 0.05, 0.1]
PANELS = [('tiny', 'wheat'), ('tiny', 'maize'), ('tiny', 'sorghum'), ('tiny', 'rice'), ('full', 'maize'), ('full', 'rice')]
OTH_FULL = {'maize': 'rice', 'rice': 'maize'}


def title(kind, sp):
    if kind == 'tiny':
        return f'{sp.capitalize()} model, GrainSet-tiny\nforeign: ' + ', '.join(o for o in TINY if o != sp)
    return f'{sp.capitalize()} model, complete subset\nforeign: {OTH_FULL[sp]}'


def tiny_colour_roc(sp):
    """kernel HSV histogram with a Mahalanobis (Ledoit-Wolf) detector, as in report2.py (tiny_colour)."""
    rows = read_manifest('tiny'); y = np.array([int(r['label']) for r in rows]); s = np.array([r['csplit'] for r in rows])
    spc = np.array([r['species'] for r in rows]); X = np.load(os.path.join(OLD_FEAT, 'colour_tiny_raw_hsv.npy'))
    tr = (spc == sp) & (s == 'train') & (y != IM); te = (spc == sp) & (s == 'test') & (y != IM)
    fo = (spc != sp) & (s == 'test') & (y != IM)
    lw = LedoitWolf().fit(X[tr]); st, sf = lw.mahalanobis(X[te]), lw.mahalanobis(X[fo])
    lab = np.r_[np.zeros(len(st)), np.ones(len(sf))]; sc = np.r_[st, sf]
    f, t, _ = roc_curve(lab, sc)
    return f, t, 100 * roc_auc_score(lab, sc)


def tiny_roc0(sp):
    d = load_run(f'tiny_{sp}_swin_csplit_raw_cb')[0]
    g = d['y_test'] != IM; fm = fmask(d); out = {}
    for s in SC:
        sv, st, sf = SCORERS[s](d)
        out[s] = roc_curve(np.r_[np.zeros(g.sum()), np.ones(fm.sum())], np.r_[st[g], sf[fm]])[:2]
    return out


# ------------------------------------------------------------------ false-alarm sweep on GrainSet-tiny
def tiny_sweep():
    fn = os.path.join(RES, 'fa_sweep_tiny.json')
    if os.path.exists(fn):
        return json.load(open(fn))
    out = {}
    for sp in TINY:
        ds = load_run(f'tiny_{sp}_swin_csplit_raw_cb'); out[sp] = {}
        cache = [{s: SCORERS[s](d) for s in SC} for d in ds]
        for a in ALPHAS:
            r = {s: [100 * at_fa(d, s, a, scores=c[s])['foreign_det'] for d, c in zip(ds, cache)] for s in SC}
            r['union'] = [100 * union_at_fa(d, a)['foreign_det'] for d in ds]
            out[sp][str(a)] = {k: dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)), per=v) for k, v in r.items()}
        print('sweep', sp, flush=True)
    json.dump(out, open(fn, 'w'), indent=1)
    return out


def fig_roc_all():
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 7.0), dpi=600)
    for ax, (kind, sp) in zip(axes.ravel(), PANELS):
        hs = []
        if kind == 'tiny':
            curves = tiny_roc0(sp); au = R4[sp]['auroc']; cf, ct, ca = tiny_colour_roc(sp)
        else:
            r = R2[f'full_{sp}_swin_csplit_raw_cb']; curves = {s: tuple(map(np.array, r['roc0'][s])) for s in SC}
            au = r['auroc']; cf, ct = colour_roc(sp); ca = R2[f'colour_full_{sp}']['hsv']['auroc']
        for s in SC:
            f, t = curves[s]
            ax.plot(100 * np.asarray(f), 100 * np.asarray(t), color=C[s], ls=LS[s], lw=1.0)
            hs.append(Line2D([], [], color=C[s], ls=LS[s], lw=1.0, label=f"{LAB[s].replace(' (score)', '').replace(', five-gate ensemble', '')} "
                                                                       f"{au[s]['mean']:.1f} ({au[s]['min']:.1f}–{au[s]['max']:.1f})"))
        ax.plot(100 * cf, 100 * ct, color=C['colour'], ls=LS['colour'], lw=1.0)
        hs.append(Line2D([], [], color=C['colour'], ls=LS['colour'], lw=1.0, label=f'Kernel HSV histogram {ca:.1f}'))
        ax.plot([0, 100], [0, 100], color='#cccccc', lw=0.5)
        ax.set_xlim(0, 100); ax.set_ylim(0, 101); style(ax)
        ax.set_title(title(kind, sp), fontsize=6.6, color=TXT)
        ax.set_xlabel('Grain test kernels flagged (%)', fontsize=6.3); ax.set_ylabel('Foreign kernels detected (%)', fontsize=6.3)
        ax.tick_params(labelsize=6)
        ax.legend(handles=hs, loc='lower right', fontsize=5.6, frameon=True, framealpha=0.9, edgecolor='#dddddd',
                  title='AUROC, %: mean (range)', title_fontsize=5.6, handlelength=2.2, borderpad=0.4)
    fig.tight_layout(h_pad=1.4, w_pad=1.0)
    fig.savefig(os.path.join(FIG, 'fig_roc_all.png'), dpi=600); fig.savefig(os.path.join(FIG, 'fig_roc_all.pdf')); plt.close(fig)


def fig_fa_all():
    sw = tiny_sweep()
    order = ['vim', 'maha', 'knn', 'union', 'gate', 'head']
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.6), dpi=600, sharey=True)
    x = [100 * a for a in ALPHAS]
    for ax, (kind, sp) in zip(axes.ravel(), PANELS):
        for s in order:
            if kind == 'tiny':
                r = sw[sp]; get = lambda a, k: r[str(a)][s][k]
            else:
                r = R2[f'full_{sp}_swin_csplit_raw_cb']['fa']; get = lambda a, k: r[str(a)][s]['foreign_det'][k]
            m = [get(a, 'mean') for a in ALPHAS]; lo = [get(a, 'min') for a in ALPHAS]; hi = [get(a, 'max') for a in ALPHAS]
            ax.plot(x, m, color=C[s], ls=LS[s], lw=1.1, marker='o', ms=2.0)
            ax.fill_between(x, lo, hi, color=C[s], alpha=0.10, lw=0)
        ax.axvline(2.5, color=AXC, lw=0.6, ls=(0, (1, 2)))
        ax.set_xscale('log'); ax.set_xticks(x, [f'{v:g}' for v in x]); ax.minorticks_off(); ax.tick_params(labelsize=6)
        ax.set_ylim(0, 101); style(ax)
        ax.set_title(title(kind, sp), fontsize=6.6, color=TXT)
        ax.set_xlabel('False-alarm rate on validation grain (%)', fontsize=6.3)
    for ax in axes[:, 0]:
        ax.set_ylabel('Foreign kernels detected (%)', fontsize=6.3)
    fig.legend(handles=[Line2D([], [], color=C[s], ls=LS[s], lw=1.2, marker='o', ms=2.2, label=LAB[s]) for s in order],
               loc='lower center', ncol=3, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=1.4, w_pad=1.0, rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, 'fig_fa_all.png'), dpi=600); fig.savefig(os.path.join(FIG, 'fig_fa_all.pdf')); plt.close(fig)


if __name__ == '__main__':
    fig_roc_all(); print('ok roc'); fig_fa_all(); print('ok fa')
