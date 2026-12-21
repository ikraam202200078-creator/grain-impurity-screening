"""Four-cereal figures (600 dpi PNG + vector PDF), all computed from results/R4.json, results/R2.json and the runs.
fig_backbones.png  grading Macro-F1 of every compared method, per cereal (mean ± SD over runs)
fig_perclass.png   per-class F1 of the Swin-T pipeline for the four cereals (mean over five runs)
fig_ablation.png   head ablation, per cereal (mean ± SD over five runs)
fig_detect4.png    detection of kernels of the other three cereals at 2.5% false alarms, per cereal and detector"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from c2 import RES, FIG

R4 = json.load(open(os.path.join(RES, 'R4.json'))); R2 = json.load(open(os.path.join(RES, 'R2.json')))
HOLM = {h['label']: h for h in R2.get('holm', [])}
sig = lambda l: bool(HOLM.get(l) and HOLM[l]['p_holm'] < 0.05)
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
GRID, AXC, TXT = '#e6e6e6', '#777777', '#333333'
TINY = ('wheat', 'maize', 'sorghum', 'rice')
# one colour per method, used in every figure (Okabe-Ito based)
MC = {'swin': '#0072B2', 'swin_s': '#56B4E9', 'convnext': '#D55E00', 'convnext_s': '#E69F00', 'convnext+swin': '#CC79A7',
      'resnet50_a1': '#009E73', 'resnet50_tv': '#7FC97F', 'dinov2': '#999999', 'ft_swin': '#000000', 'ft_resnet': '#555555',
      'lin_swin': '#B0B0B0'}
ML = {'swin': 'Swin-T (frozen)', 'swin_s': 'Swin-S (frozen)', 'convnext': 'ConvNeXt-T (frozen)', 'convnext_s': 'ConvNeXt-S (frozen)',
      'convnext+swin': 'ConvNeXt-T + Swin-T (frozen)', 'resnet50_a1': 'ResNet-50 a1 (frozen)', 'resnet50_tv': 'ResNet-50 tv (frozen)',
      'dinov2': 'DINOv2 ViT-S/14 (frozen)', 'ft_swin': 'Swin-T, last stage fine-tuned', 'ft_resnet': 'ResNet-50, last stage fine-tuned',
      'lin_swin': 'Swin-T, tuned linear classifier'}


def style(ax, grid=True):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXC)
    ax.tick_params(colors=TXT)
    if grid:
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=600); fig.savefig(os.path.join(FIG, name + '.pdf')); plt.close(fig)


# ------------------------------------------------------------------ method comparison
def fig_backbones():
    order = ['swin', 'swin_s', 'convnext', 'convnext_s', 'convnext+swin', 'resnet50_a1', 'resnet50_tv', 'dinov2',
             'lin_swin', 'ft_swin', 'ft_resnet']
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 3.0), dpi=600, sharey=True)
    for ax, sp in zip(axes, TINY):
        G = R4[sp]['grading_csplit']
        for i, m in enumerate(order):
            if m.startswith('ft_'):
                v = R2.get(f'ft_{m[3:]}_ft_{sp}', {}).get('mf1_7')
            elif m == 'lin_swin':
                v = R2.get(f'ft_swin_linconv_{sp}', {}).get('mf1_7')
            else:
                v = G.get(m, {}).get('mf1_7')
            if not v:
                continue
            y = len(order) - 1 - i
            ax.errorbar(v['mean'], y, xerr=v['sd'], fmt='o', color=MC[m], ms=3.6 if m == 'swin' else 3,
                        mec='black' if m == 'swin' else MC[m], mew=0.6, capsize=1.5, lw=0.8)
            star = ''
            if m not in ('swin', 'lin_swin', 'ft_swin', 'ft_resnet') and sig(f'Tiny {sp}: Swin-T - {m}'):
                star = '∗'
            if m == 'ft_swin' and sig(f'Tiny {sp}: swin last stage fine-tuned - frozen head'):
                star = '∗'
            if star:
                ax.text(v['mean'] + v['sd'] + 0.8, y, star, va='center', fontsize=7, color=TXT)
        ax.axvline(G['swin']['mf1_7']['mean'], color=MC['swin'], lw=0.6, ls=(0, (2, 2)))
        ax.set_title(sp.capitalize(), fontsize=7.5, color=TXT)
        ax.set_xlim(55, 100); ax.set_xticks([60, 70, 80, 90, 100]); style(ax)
    axes[0].set_yticks(range(len(order)), [ML[m] for m in order[::-1]])
    fig.supxlabel('Seven-class Macro-F1 (%)', fontsize=7, x=0.62, y=0.02)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.04, 1, 1))
    save(fig, 'fig_backbones')


# ------------------------------------------------------------------ per-class F1 heatmap
def fig_perclass():
    cols = ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', '6th', 'IM']
    sixth = {'wheat': 'BP', 'maize': 'HD', 'sorghum': 'HD', 'rice': 'UN'}
    M = np.full((4, 8), np.nan); N = np.zeros((4, 8), int)
    for i, sp in enumerate(TINY):
        pc = R4[sp]['per_class']
        for j, c in enumerate(cols):
            k = sixth[sp] if c == '6th' else c
            if k in pc:
                M[i, j] = pc[k]['mean']; N[i, j] = pc[k]['n_test']
    fig, ax = plt.subplots(figsize=(5.2, 2.1), dpi=600)
    im = ax.imshow(M, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    for i in range(4):
        for j in range(8):
            if np.isnan(M[i, j]):
                ax.text(j, i, 'no test\nimages', ha='center', va='center', fontsize=4.8, color=TXT)
            else:
                ax.text(j, i, f'{M[i, j]:.0f}\n(n={N[i, j]})', ha='center', va='center', fontsize=5.4,
                        color='white' if M[i, j] > 60 else TXT)
    ax.set_xticks(range(8), ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', '6th DU class\n(BP/HD/HD/UN)', 'IM'], fontsize=6)
    ax.set_yticks(range(4), [s.capitalize() for s in TINY])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label('F1 (%)', fontsize=6); cb.ax.tick_params(labelsize=5.5)
    fig.tight_layout()
    save(fig, 'fig_perclass')


# ------------------------------------------------------------------ head ablation
def fig_ablation():
    V = [('linear', 'Linear probe on frozen stage 4'), ('s4', 'Stage 4 only, no CBAM'),
         ('nocbam', 'Stages 2–4, no attention'), ('full', 'Full head (Section 3.3)'), ('lam0', r'Full head, $\lambda_{\mathrm{IM}}=0$')]
    col = ['#B0B0B0', '#56B4E9', '#E69F00', '#0072B2', '#CC79A7']
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9), dpi=600, sharey=True)
    for ax, sp in zip(axes, TINY):
        A = R4[sp]['ablation']
        for i, (v, lab) in enumerate(V):
            if v not in A:
                continue
            r = A[v]['mf1_7']; y = len(V) - 1 - i
            ax.errorbar(r['mean'], y, xerr=r['sd'], fmt='o', color=col[i], ms=3.2, capsize=1.5, lw=0.8)
            if v != 'full' and sig(f'Tiny {sp}: head ablation {v} - full'):
                ax.text(r['mean'] + r['sd'] + 0.8, y, '∗', va='center', fontsize=7, color=TXT)
        ax.set_title(sp.capitalize(), fontsize=7.5, color=TXT); ax.set_xlim(55, 100); style(ax)
    axes[0].set_yticks(range(len(V)), [l for _, l in V[::-1]])
    fig.supxlabel('Seven-class Macro-F1 (%)', fontsize=7, x=0.62, y=0.02)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.06, 1, 1))
    save(fig, 'fig_ablation')


# ------------------------------------------------------------------ foreign-kernel detection, four cereals
def fig_detect4():
    D = [('head', 'Impurity head (recalibrated)', '#009E73'), ('gate', 'Deep SVDD gate', '#0072B2'),
         ('union', 'Two-stage rule (head or gate)', '#000000'), ('knn', 'KNN on h', '#E69F00'),
         ('vim', 'ViM on h', '#CC79A7'), ('maha', 'Mahalanobis on h', '#D55E00'),
         ('size', 'Size and sharpness descriptors', '#999999'), ('hsv', 'Kernel HSV histogram', '#BBBBBB')]
    fig, ax = plt.subplots(figsize=(7.0, 2.4), dpi=600)
    w = 0.1
    for j, (k, lab, c) in enumerate(D):
        xs, ms, lo, hi = [], [], [], []
        for i, sp in enumerate(TINY):
            if k == 'size':
                m_ = R4[sp]['size']['foreign_det']; a, b = m_, m_
            elif k == 'hsv':
                m_ = R2[f'tiny_colour_{sp}']['hsv']['foreign_det']; a, b = m_, m_
            else:
                r = R4[sp]['detect'][k]; m_, a, b = r['mean'], r['min'], r['max']
            xs.append(i + (j - (len(D) - 1) / 2) * w); ms.append(m_); lo.append(m_ - a); hi.append(b - m_)
        ax.bar(xs, ms, width=w * 0.92, color=c, label=lab, yerr=[lo, hi], error_kw=dict(lw=0.6, capsize=1, ecolor='#444444'))
    ax.set_xticks(range(4), [f'{s.capitalize()} model' for s in TINY])
    ax.set_ylim(0, 100); ax.set_ylabel('Kernels of the other three\ncereals detected (%)')
    ax.legend(ncol=4, fontsize=5.8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.12))
    style(ax)
    fig.tight_layout()
    save(fig, 'fig_detect4')


# ------------------------------------------------------------------ summary of results per cereal
def fig_summary():
    """(a) grading: frozen Swin-T pipeline against the range of the seven other frozen backbones (GrainSet-tiny);
    (b) impurity recall with the lowest exact 95% lower bound over runs; (c) detection of kernels of unseen cereals:
    impurity classifier at its default threshold, Deep SVDD gate and Mahalanobis stage A (2.5% false alarms)."""
    from an2 import cp
    groups = [('tiny', s) for s in TINY] + [('full', 'maize'), ('full', 'rice')]
    lab = [s.capitalize() for s in TINY] + ['Maize, complete', 'Rice, complete']
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.3), dpi=600, gridspec_kw=dict(width_ratios=[1.0, 1.15, 1.6]))
    # (a) grading
    ax = axes[0]
    for i, s in enumerate(TINY):
        g = R4[s]['grading_csplit']; others = [v['mf1_7']['mean'] for b, v in g.items() if b != 'swin']
        ax.plot([min(others), max(others)], [i, i], color='#BBBBBB', lw=4, solid_capstyle='round')
        best = max(g, key=lambda b: g[b]['mf1_7']['mean'])
        ax.plot(g['swin']['mf1_7']['mean'], i, 'o', color=MC['swin'], ms=4.5, mec='black', mew=0.5)
        if best != 'swin':
            ax.text(max(others) + 0.8, i, ML[best].split(' (')[0].replace(' ViT-S/14', ''), va='center', fontsize=5.2, color=TXT)
    ax.set_yticks(range(4), [s.capitalize() for s in TINY]); ax.invert_yaxis()
    ax.set_xlim(60, 100); ax.set_xlabel('Seven-class Macro-F1 (%)', fontsize=6.3); style(ax)
    ax.set_title('(a) Grading, GrainSet-tiny', fontsize=7, color=TXT, loc='left')
    ax.legend(handles=[plt.Line2D([], [], color='#BBBBBB', lw=4, label='Range of 7 other frozen backbones'),
                       plt.Line2D([], [], marker='o', ls='', color=MC['swin'], mec='black', label='Swin-T pipeline')],
              fontsize=5.4, frameon=False, loc='upper left', bbox_to_anchor=(-0.05, -0.33))
    # (b) impurity recall
    ax = axes[1]; rec, low = [], []
    for kind, s in groups:
        if kind == 'tiny':
            rec.append(R4[s]['screen']['recall']['mean']); low.append(R4[s]['im_recall_cp_lower'])
        else:
            c = R2[f'full_{s}_swin_csplit_raw_cb']['screen_default_ensemble']['counts']
            rec.append(100 * np.mean([x['im_recalled'] / x['n_im'] for x in c])); low.append(min(100 * cp(x['im_recalled'], x['n_im'])[0] for x in c))
    x = np.arange(len(groups))
    ax.bar(x, rec, width=0.6, color='#009E73', label='Impurities recalled (mean over runs)')
    ax.scatter(x, low, marker='_', s=60, color='black', lw=1.2, zorder=3, label='Lowest exact 95% lower bound')
    ax.set_xticks(x, lab, fontsize=5.4); ax.set_ylim(0, 105); ax.set_ylabel('%', fontsize=6.3); style(ax)
    ax.set_title('(b) Impurity screening', fontsize=7, color=TXT, loc='left')
    ax.legend(fontsize=5.4, frameon=False, loc='upper left', bbox_to_anchor=(-0.05, -0.33))
    # (c) unseen cereals
    ax = axes[2]; w = 0.26
    vals = {'default': [], 'gate': [], 'maha': []}; err = {'gate': [[], []], 'maha': [[], []]}
    for kind, s in groups:
        if kind == 'tiny':
            vals['default'].append(R2[f'tiny_{s}_swin_csplit_raw_cb']['screen']['head_foreign']['mean'])
            for k in ('gate', 'maha'):
                r = R4[s]['detect'][k]; vals[k].append(r['mean']); err[k][0].append(r['mean'] - r['min']); err[k][1].append(r['max'] - r['mean'])
        else:
            F = R2[f'full_{s}_swin_csplit_raw_cb']
            vals['default'].append(100 * F['screen_default_ensemble']['head_foreign']['mean'])
            for k in ('gate', 'maha'):
                r = F['fa']['0.025'][k]['foreign_det']; vals[k].append(r['mean']); err[k][0].append(r['mean'] - r['min']); err[k][1].append(r['max'] - r['mean'])
    ax.bar(x - w, vals['default'], w, color='#009E73', label='Impurity classifier, default threshold')
    ax.bar(x, vals['gate'], w, color='#0072B2', yerr=err['gate'], error_kw=dict(lw=0.5, capsize=1), label='Deep SVDD gate (2.5% false alarms)')
    ax.bar(x + w, vals['maha'], w, color='#D55E00', yerr=err['maha'], error_kw=dict(lw=0.5, capsize=1), label='Mahalanobis stage A (2.5% false alarms)')
    ax.set_xticks(x, lab, fontsize=5.4); ax.set_ylim(0, 105); ax.set_ylabel('Foreign kernels detected (%)', fontsize=6.3); style(ax)
    ax.set_title('(c) Kernels of unseen cereals', fontsize=7, color=TXT, loc='left')
    ax.legend(fontsize=5.4, frameon=False, loc='upper left', bbox_to_anchor=(-0.05, -0.33))
    for a in axes:
        a.tick_params(labelsize=5.6)
    for a in axes[1:]:
        plt.setp(a.get_xticklabels(), rotation=35, ha='right', rotation_mode='anchor')
    axes[1].set_ylabel('Impurities recalled (%)', fontsize=6.3)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.40, wspace=0.42)
    save(fig, 'fig_summary')


if __name__ == '__main__':
    for t in (sys.argv[1:] or ['backbones', 'perclass', 'ablation', 'detect4', 'summary']):
        try:
            globals()['fig_' + t](); print('ok', t)
        except Exception as e:
            import traceback; traceback.print_exc(); print('FAILED', t, e)
