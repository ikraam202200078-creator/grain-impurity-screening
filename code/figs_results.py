"""Result figures of the revised manuscript (600 dpi), all from results/R2.json and the saved runs.
fig3_roc.png        ROC, foreign-cereal kernels (impurities excluded) vs grain test kernels; inset 0-10% FPR
fig4_fa.png         detection of foreign-cereal kernels against the false-alarm rate on validation grain
fig5_controls.png   modified images: AUROC (mean, min-max over seeds) of the detectors and colour histograms
fig6_confusion.png  Swin-T confusion matrices on the complete subsets (seed 0)
fig7_finetune.png   GrainSet-tiny: last-stage fine-tuning vs converged linear classifier and frozen fusion head
fig8_cost.png       GrainSet-tiny: seven-class Macro-F1 against backbone cost"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, confusion_matrix
from sklearn.covariance import LedoitWolf
from c2 import RES, FIG, OLD_FEAT, read_manifest
from an2 import load_run, exists, IM

R = json.load(open(os.path.join(RES, 'R2.json')))
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
GRID, AXC, TXT = '#e6e6e6', '#777777', '#333333'
# colour-blind-safe set (Okabe-Ito)
C = dict(head='#009E73', gate='#0072B2', gate_single='#56B4E9', union='#000000', maha='#D55E00', vim='#CC79A7',
         knn='#E69F00', colour='#999999')
LAB = dict(head='Impurity head (score)', gate='Deep SVDD gate, five-gate ensemble', gate_single='Deep SVDD gate, single',
           union='Two-stage rule (head or gate)', maha='Mahalanobis on $h$', vim='ViM on $h$', knn='KNN on $h$',
           colour='Kernel HSV histogram')
LS = dict(head='-.', gate='-', gate_single=':', union='-', maha='--', vim='-', knn=':', colour=(0, (1, 1)))
OTHER = {'rice': 'maize', 'maize': 'rice'}


def style(ax, grid=True):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXC)
    ax.tick_params(colors=TXT)
    if grid:
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)


def colour_roc(sp):
    rows, ro = read_manifest(f'{sp}_full'), read_manifest(f'{OTHER[sp]}_full')
    X = np.load(os.path.join(OLD_FEAT, f'colour_{sp}_full_raw_hsv.npy')); Xo = np.load(os.path.join(OLD_FEAT, f'colour_{OTHER[sp]}_full_raw_hsv.npy'))
    y = np.array([int(r['label']) for r in rows]); s = np.array([r['csplit'] for r in rows])
    yo = np.array([int(r['label']) for r in ro]); so = np.array([r['csplit'] for r in ro])
    lw = LedoitWolf().fit(X[(s == 'train') & (y != IM)])
    st = lw.mahalanobis(X[(s == 'test') & (y != IM)]); sf = lw.mahalanobis(Xo[(so == 'test') & (yo != IM)])
    f, t, _ = roc_curve(np.r_[np.zeros(len(st)), np.ones(len(sf))], np.r_[st, sf])
    return f, t


# ------------------------------------------------------------------ Figure 3: ROC
def fig_roc():
    sc = ['vim', 'maha', 'knn', 'head', 'gate']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=600)
    for ax, sp in zip(axes, ('maize', 'rice')):
        r = R[f'full_{sp}_swin_csplit_raw_cb']
        hs = []
        for s in sc:
            f, t = map(np.array, r['roc0'][s])
            a = r['auroc'][s]
            ax.plot(100 * f, 100 * t, color=C[s], ls=LS[s], lw=1.2)
            hs.append(Line2D([], [], color=C[s], ls=LS[s], lw=1.2, label=f"{LAB[s]} ({a['mean']:.1f}; {a['min']:.1f}–{a['max']:.1f})"))
        f, t = colour_roc(sp); ca = R[f'colour_full_{sp}']['hsv']['auroc']
        ax.plot(100 * f, 100 * t, color=C['colour'], ls=LS['colour'], lw=1.2)
        hs.append(Line2D([], [], color=C['colour'], ls=LS['colour'], lw=1.2, label=f'{LAB["colour"]} ({ca:.1f})'))
        ax.plot([0, 100], [0, 100], color='#cccccc', lw=0.5)
        ax.set_xlim(0, 100); ax.set_ylim(0, 101)
        ax.set_xlabel('Grain test kernels flagged (%)'); ax.set_ylabel(f'{OTHER[sp].capitalize()} kernels detected (%)')
        ax.set_title(f'{sp.capitalize()} model; foreign kernels: {OTHER[sp]}', fontsize=7, color=TXT)
        style(ax)
        ins = ax.inset_axes([0.42, 0.2, 0.54, 0.4])
        for s in sc:
            f, t = map(np.array, r['roc0'][s]); ins.plot(100 * f, 100 * t, color=C[s], ls=LS[s], lw=1.0)
        f, t = colour_roc(sp); ins.plot(100 * f, 100 * t, color=C['colour'], ls=LS['colour'], lw=1.0)
        ins.axvline(2.5, color=AXC, lw=0.5, ls=(0, (1, 2)))
        ins.set_xlim(0, 10); ins.set_ylim(0, 101); ins.tick_params(labelsize=5.5)
        ins.set_title('0–10% of grain flagged', fontsize=5.5, color=TXT, pad=2)
        style(ins)
        ax.legend(handles=hs, loc='upper left', bbox_to_anchor=(0.0, -0.2), fontsize=6.3, frameon=False, ncol=1,
                  title='AUROC, %: mean (range over three runs); run 0 shown', title_fontsize=6.3)
    fig.subplots_adjust(left=0.07, right=0.975, top=0.93, bottom=0.45, wspace=0.25)
    fig.savefig(os.path.join(FIG, 'fig3_roc.png'), dpi=600); plt.close(fig)


# ------------------------------------------------------------------ Figure 4: detection vs false-alarm rate
def fig_fa():
    sc = ['vim', 'maha', 'knn', 'union', 'gate', 'head']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), dpi=600, sharey=True)
    for ax, sp in zip(axes, ('maize', 'rice')):
        r = R[f'full_{sp}_swin_csplit_raw_cb']['fa']
        al = sorted(r, key=float); x = [100 * float(a) for a in al]
        for s in sc:
            m = [r[a][s]['foreign_det']['mean'] for a in al]
            lo = [r[a][s]['foreign_det']['min'] for a in al]; hi = [r[a][s]['foreign_det']['max'] for a in al]
            ax.plot(x, m, color=C[s], ls=LS[s], lw=1.3, marker='o', ms=2.5)
            ax.fill_between(x, lo, hi, color=C[s], alpha=0.12, lw=0)
        ax.axvline(2.5, color=AXC, lw=0.6, ls=(0, (1, 2)))
        ax.set_xscale('log'); ax.set_xticks(x, [f'{v:g}' for v in x]); ax.minorticks_off()
        ax.set_xlabel('False-alarm rate on validation grain kernels (%)')
        ax.set_title(f'{sp.capitalize()} model; foreign kernels: {OTHER[sp]}', fontsize=7, color=TXT)
        ax.set_ylim(0, 101); style(ax)
    axes[0].set_ylabel('Foreign-cereal kernels detected (%)')
    fig.legend(handles=[Line2D([], [], color=C[s], ls=LS[s], lw=1.3, marker='o', ms=2.5, label=LAB[s]) for s in sc],
               loc='lower center', ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(FIG, 'fig4_fa.png'), dpi=600); plt.close(fig)


# ------------------------------------------------------------------ Figure 5: controls
def fig_controls():
    modes = [('raw', 'Original'), ('masked', 'Background\nmasked'), ('greyworld', 'Grey-world\ncolour'), ('grey', 'Greyscale')]
    series = [('gate', 'auroc_gate', LAB['gate']), ('maha', 'auroc_maha', LAB['maha']), ('head', 'auroc_head', 'Impurity head (score)')]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), dpi=600, sharey=True)
    for ax, sp in zip(axes, ('maize', 'rice')):
        x = np.arange(4)
        for j, (k, key, lab) in enumerate(series):
            m, lo, hi = [], [], []
            for md, _ in modes:
                v = R.get(f'full_{sp}_swin_csplit_{md}_ctrl', {}).get(key)
                m.append(v['mean'] if v else np.nan); lo.append(v['mean'] - v['min'] if v else 0); hi.append(v['max'] - v['mean'] if v else 0)
            ax.errorbar(x + (j - 1.5) * 0.09, m, yerr=[lo, hi], color=C[k], ls=LS[k], lw=1.1, marker='o', ms=3.5, capsize=1.5, label=lab)
        cv = []
        for md, _ in modes:
            col = R.get(f'full_{sp}_swin_csplit_{md}_ctrl', {}).get('colour', {})
            cv.append(col['hsv']['auroc'] if col else np.nan)
        ax.plot(x + 1.5 * 0.09, cv, color=C['colour'], ls='--', lw=1.1, marker='s', ms=3.5, label='Kernel HSV histogram (deterministic)')
        ax.axhline(50, color='#bbbbbb', lw=0.6); ax.text(3.45, 51.5, 'chance', fontsize=5.5, color=AXC, ha='right')
        ax.set_xticks(x, [l for _, l in modes]); ax.set_xlim(-0.4, 3.5); ax.set_ylim(45, 101)
        ax.set_title(f'{sp.capitalize()} model; foreign kernels: {OTHER[sp]}', fontsize=7, color=TXT); style(ax)
    axes[0].set_ylabel('AUROC, foreign-cereal vs. grain (%)')
    axes[0].legend(loc='lower left', fontsize=5.5, frameon=False)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG, 'fig5_controls.png'), dpi=600); plt.close(fig)


# ------------------------------------------------------------------ Figure 6: confusion matrices
CLS = {'maize': ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', 'HD', 'IM'], 'rice': ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', 'UN', 'IM']}


def fig_confusion():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), dpi=600)
    for ax, sp in zip(axes, ('maize', 'rice')):
        d = load_run(f'full_{sp}_swin_csplit_raw_cb')[0]
        cm = confusion_matrix(d['y_test'], d['pred'], labels=range(8))
        rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(rn, cmap='Blues', vmin=0, vmax=1)
        for i in range(8):
            for j in range(8):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=5.3, color='white' if rn[i, j] > 0.55 else TXT)
        ax.set_xticks(range(8), CLS[sp], fontsize=6); ax.set_yticks(range(8), CLS[sp], fontsize=6)
        ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
        ax.set_title(f'{sp.capitalize()} (seed 0; {len(d["y_test"]):,} test crops)', fontsize=7, color=TXT)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=2)
    fig.savefig(os.path.join(FIG, 'fig6_confusion.png'), dpi=600); plt.close(fig)


# ------------------------------------------------------------------ Figure 7: fine-tuning
def fig_finetune():
    sps = ['wheat', 'maize', 'sorghum', 'rice']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), dpi=600, sharey=True)
    ref_run = {'resnet': 'resnet50_a1', 'swin': 'swin'}
    for ax, (bb, nm) in zip(axes, (('resnet', 'ResNet-50 (a1_in1k)'), ('swin', 'Swin-T'))):
        for i, sp in enumerate(sps):
            pts = [(R.get(f'ft_{bb}_linconv_{sp}', {}).get('mf1_7'), '#999999', 's', 'Frozen, linear classifier (tuned)'),
                   (R.get(f'tiny_{sp}_{ref_run[bb]}_csplit_raw_cb', {}).get('mf1_7'), C['head'], 'D', 'Frozen, fusion head'),
                   (R.get(f'ft_{bb}_ft_{sp}', {}).get('mf1_7'), C['gate'], 'o', 'Last stage fine-tuned')]
            xs = [p[0]['mean'] for p in pts if p[0]]
            if xs:
                ax.plot([min(xs), max(xs)], [i, i], color='#dddddd', lw=2.2, solid_capstyle='round', zorder=1)
            for k, (v, col, mk, _) in enumerate(pts):
                if v:
                    ax.errorbar(v['mean'], i + (k - 1) * 0.12, xerr=[[v['mean'] - v['min']], [v['max'] - v['mean']]], fmt=mk,
                                color=col, ms=4, lw=0.8, capsize=1.5, zorder=3)
            dd = R.get(f'diff_ft_{bb}_{sp}_ft-head')
            hh = {h['label']: h for h in R.get('holm', [])}.get(f'Tiny {sp}: {bb} last stage fine-tuned - frozen head')
            if dd:
                star = '*' if hh and hh['p_holm'] < 0.05 else ''
                ax.text(101.5, i, f'{dd[0]:+.1f}{star}'.replace('-', '−'), va='center', fontsize=6, color=TXT)
        ax.set_yticks(range(4), [s.capitalize() for s in sps]); ax.set_xlim(55, 104)
        ax.set_xlabel('Seven-class test Macro-F1 (%)'); ax.set_title(nm, fontsize=7, color=TXT)
        style(ax); ax.grid(axis='y', visible=False)
    axes[0].invert_yaxis()
    axes[1].legend(handles=[Line2D([], [], marker=m, ls='', color=c, ms=4, label=l) for _, c, m, l in
                            [(None, '#999999', 's', 'Frozen, linear classifier (tuned)'), (None, C['head'], 'D', 'Frozen, fusion head'),
                             (None, C['gate'], 'o', 'Last stage fine-tuned')]], loc='lower left', fontsize=5.6, frameon=False)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG, 'fig7_finetune.png'), dpi=600); plt.close(fig)


# ------------------------------------------------------------------ Figure 8: accuracy vs cost
_BC = json.load(open(os.path.join(RES, 'backbone_cost.json')))
COST = {k: (v, _BC[k]['gmacs']) for k, v in {'convnext': 'ConvNeXt-T', 'swin': 'Swin-T', 'convnext_s': 'ConvNeXt-S',
        'swin_s': 'Swin-S', 'resnet50_a1': 'ResNet-50 (a1)', 'resnet50_tv': 'ResNet-50 (tv)', 'dinov2': 'DINOv2 ViT-S/14',
        'convnext+swin': 'ConvNeXt-T + Swin-T'}.items()}


def fig_cost():
    fig, ax = plt.subplots(figsize=(3.6, 2.7), dpi=600)
    for bb, (nm, g) in COST.items():
        per = [R.get(f'tiny_{sp}_{bb}_csplit_raw_cb', {}).get('mf1_7') for sp in ('wheat', 'maize', 'sorghum', 'rice')]
        if not all(per):
            continue
        sm = np.mean([p['per'] for p in per], 0)  # species mean per seed
        col = C['gate'] if bb.startswith('swin') else (C['maha'] if bb.startswith('convnext') else (C['knn'] if bb.startswith('resnet') else C['vim']))
        ax.errorbar(g, sm.mean(), yerr=sm.std(ddof=1), fmt='o', color=col, ms=4, capsize=1.5, lw=0.8)
        dx, dy, ha = {'resnet50_a1': (-0.12, 0.0, 'right'), 'resnet50_tv': (-0.12, 0.0, 'right'),
                      'swin': (0.12, 0.0, 'left'), 'convnext': (0.12, 0.0, 'left'),
                      'swin_s': (-0.12, 0.0, 'right'), 'convnext+swin': (0.12, 0.0, 'left'),
                      'convnext_s': (0.12, 0.0, 'left'), 'dinov2': (0.12, 0.0, 'left')}[bb]
        ax.text(g + dx, sm.mean() + dy, nm, fontsize=6.5, color=TXT, ha=ha, va='center')
    ax.set_xlabel('Backbone GMACs per kernel (224 × 224)'); ax.set_ylabel('Mean seven-class Macro-F1 (%)')
    ax.set_xlim(2.2, 11.6); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig8_cost.png'), dpi=600); plt.close(fig)


if __name__ == '__main__':
    import sys
    todo = sys.argv[1:] or ['roc', 'fa', 'controls', 'confusion', 'finetune', 'cost']
    for t in todo:
        try:
            globals()['fig_' + t](); print('ok', t)
        except Exception as e:
            import traceback; traceback.print_exc(); print('FAILED', t, e)
