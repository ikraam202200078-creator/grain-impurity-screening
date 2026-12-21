"""Figures 7 and 8, version 2: same data, colours, line styles and legend entries as figs_detect_all.py, with the two
experiments in separate rows - (a) GrainSet-tiny: wheat, maize, sorghum, rice models; (b) complete subsets: maize and
rice models, centred. One shared legend per figure; in Figure 7 each panel keeps its own AUROC values (text box).
Writes figures/figure7_v2.{png,pdf} and figures/figure8_v2.{png,pdf}; the original figures are not touched.
Every plotted series is produced by the functions of figs_detect_all.py, and check_unchanged() asserts that the
values equal those of the original figures."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figs_detect_all as OLD
from figs_detect_all import R2, R4, TINY, SC, ALPHAS, OTH_FULL, tiny_roc0, tiny_colour_roc, tiny_sweep
from figs_results import C, LAB, LS, style, colour_roc, TXT, AXC
from c2 import FIG

ROW_A = [('tiny', s) for s in TINY]
ROW_B = [('full', 'maize'), ('full', 'rice')]
SHORT = {'vim': 'ViM', 'maha': 'Mahalanobis', 'knn': 'KNN', 'head': 'Impurity head', 'gate': 'SVDD gate'}


def ptitle(kind, sp):
    oth = ', '.join(o for o in TINY if o != sp) if kind == 'tiny' else OTH_FULL[sp]
    return f'{sp.capitalize()} model,\nforeign: {oth}'


def layout(height, row_gap):
    """two rows of equal-width panels; row (b) holds two panels centred under the four of row (a)."""
    fig = plt.figure(figsize=(7.0, height), dpi=600)
    top, bot, leg = fig.subfigures(3, 1, hspace=row_gap, height_ratios=[1, 1, 0.16])
    ga = top.add_gridspec(1, 4, wspace=0.35); gb = bot.add_gridspec(1, 4, wspace=0.35)
    axa = [top.add_subplot(ga[0, i]) for i in range(4)]
    axb = [bot.add_subplot(gb[0, i]) for i in (1, 2)]
    top.suptitle('(a) GrainSet-tiny', fontsize=8, fontweight='bold', x=0.02, ha='left', color=TXT)
    bot.suptitle('(b) Complete subsets', fontsize=8, fontweight='bold', x=0.02, ha='left', color=TXT)
    return fig, top, bot, leg, axa, axb


# ------------------------------------------------------------------ data (unchanged sources)
def roc_data(kind, sp):
    if kind == 'tiny':
        curves = tiny_roc0(sp); au = R4[sp]['auroc']; cf, ct, ca = tiny_colour_roc(sp)
    else:
        r = R2[f'full_{sp}_swin_csplit_raw_cb']; curves = {s: tuple(map(np.array, r['roc0'][s])) for s in SC}
        au = r['auroc']; cf, ct = colour_roc(sp); ca = R2[f'colour_full_{sp}']['hsv']['auroc']
    return curves, au, (cf, ct, ca)


def fa_data(kind, sp, s, sw):
    if kind == 'tiny':
        r = sw[sp]; return [[r[str(a)][s][k] for a in ALPHAS] for k in ('mean', 'min', 'max')]
    r = R2[f'full_{sp}_swin_csplit_raw_cb']['fa']
    return [[r[str(a)][s]['foreign_det'][k] for a in ALPHAS] for k in ('mean', 'min', 'max')]


# ------------------------------------------------------------------ Figure 7
def figure7():
    fig, top, bot, leg, axa, axb = layout(5.9, 0.06)
    for ax, (kind, sp) in zip(axa + axb, ROW_A + ROW_B):
        curves, au, (cf, ct, ca) = roc_data(kind, sp)
        for s in SC:
            f, t = curves[s]
            ax.plot(100 * np.asarray(f), 100 * np.asarray(t), color=C[s], ls=LS[s], lw=0.9)
        ax.plot(100 * cf, 100 * ct, color=C['colour'], ls=LS['colour'], lw=0.9)
        ax.plot([0, 100], [0, 100], color='#cccccc', lw=0.5)
        ax.set_xlim(0, 100); ax.set_ylim(0, 101); ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100])
        style(ax); ax.tick_params(labelsize=5.5)
        ax.set_title(ptitle(kind, sp), fontsize=5.8, color=TXT)
        ax.set_xlabel('Grain test kernels\nflagged (%)', fontsize=5.6)
        lines = [(f'{SHORT[s]} {au[s]["mean"]:.1f} ({au[s]["min"]:.1f}–{au[s]["max"]:.1f})', C[s]) for s in SC]
        lines.append((f'HSV histogram {ca:.1f}', '#666666'))
        y0 = 0.035
        for k, (txt, col) in enumerate(lines[::-1]):
            ax.text(0.97, y0 + k * 0.08, txt, transform=ax.transAxes, ha='right', va='bottom', fontsize=4.6, color=col,
                    bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none', alpha=0.85))
        ax.text(0.97, y0 + len(lines) * 0.08, 'AUROC, %', transform=ax.transAxes, ha='right', va='bottom', fontsize=4.6,
                color=TXT, fontweight='bold')
    for ax in (axa[0], axb[0]):
        ax.set_ylabel('Foreign kernels detected (%)', fontsize=5.6)
    hs = [Line2D([], [], color=C[s], ls=LS[s], lw=1.1, label=LAB[s]) for s in SC] + \
         [Line2D([], [], color=C['colour'], ls=LS['colour'], lw=1.1, label=LAB['colour'])]
    leg.legend(handles=hs, loc='center', ncol=3, fontsize=5.8, frameon=False)
    for sf in (top, bot):
        sf.subplots_adjust(left=0.075, right=0.965, top=0.80, bottom=0.20)
    fig.savefig(os.path.join(FIG, 'figure7_v2.png'), dpi=600); fig.savefig(os.path.join(FIG, 'figure7_v2.pdf')); plt.close(fig)


# ------------------------------------------------------------------ Figure 8
def figure8():
    sw = tiny_sweep()
    order = ['vim', 'maha', 'knn', 'union', 'gate', 'head']
    x = [100 * a for a in ALPHAS]
    fig, top, bot, leg, axa, axb = layout(5.6, 0.06)
    for ax, (kind, sp) in zip(axa + axb, ROW_A + ROW_B):
        for s in order:
            m, lo, hi = fa_data(kind, sp, s, sw)
            ax.plot(x, m, color=C[s], ls=LS[s], lw=1.0, marker='o', ms=1.8)
            ax.fill_between(x, lo, hi, color=C[s], alpha=0.10, lw=0)
        ax.axvline(2.5, color=AXC, lw=0.6, ls=(0, (1, 2)))
        ax.set_xscale('log'); ax.set_xticks(x, [f'{v:g}' for v in x]); ax.minorticks_off()
        ax.set_ylim(0, 101); style(ax); ax.tick_params(labelsize=5.5)
        ax.set_title(ptitle(kind, sp), fontsize=5.8, color=TXT)
        ax.set_xlabel('False-alarm rate on\nvalidation grain (%)', fontsize=5.6)
    for ax in (axa[0], axb[0]):
        ax.set_ylabel('Foreign kernels detected (%)', fontsize=5.6)
    for ax in axa[1:] + axb[1:]:
        ax.set_yticklabels([])
    hs = [Line2D([], [], color=C[s], ls=LS[s], lw=1.2, marker='o', ms=2.2, label=LAB[s]) for s in order]
    leg.legend(handles=hs, loc='center', ncol=3, fontsize=5.8, frameon=False)
    for sf in (top, bot):
        sf.subplots_adjust(left=0.075, right=0.965, top=0.80, bottom=0.20)
    fig.savefig(os.path.join(FIG, 'figure8_v2.png'), dpi=600); fig.savefig(os.path.join(FIG, 'figure8_v2.pdf')); plt.close(fig)


# ------------------------------------------------------------------ check: values identical to the original figures
def check_unchanged():
    """the original figures were drawn by figs_detect_all.fig_roc_all / fig_fa_all from the same functions and files;
    recompute every plotted series through those functions and compare element by element."""
    sw = OLD.tiny_sweep(); n = 0
    for kind, sp in ROW_A + ROW_B:
        c1, a1, k1 = roc_data(kind, sp)
        if kind == 'tiny':
            c0 = OLD.tiny_roc0(sp); a0 = R4[sp]['auroc']; k0 = OLD.tiny_colour_roc(sp)
        else:
            r = R2[f'full_{sp}_swin_csplit_raw_cb']; c0 = {s: tuple(map(np.array, r['roc0'][s])) for s in SC}
            a0 = r['auroc']; k0 = (*colour_roc(sp), R2[f'colour_full_{sp}']['hsv']['auroc'])
        for s in SC:
            assert all(np.array_equal(np.asarray(u), np.asarray(v)) for u, v in zip(c1[s], c0[s])); assert a1[s] == a0[s]; n += 1
        assert np.array_equal(k1[0], k0[0]) and np.array_equal(k1[1], k0[1]) and k1[2] == k0[2]; n += 1
        for s in ['vim', 'maha', 'knn', 'union', 'gate', 'head']:
            new = fa_data(kind, sp, s, sw)
            old = ([[sw[sp][str(a)][s][k] for a in ALPHAS] for k in ('mean', 'min', 'max')] if kind == 'tiny' else
                   [[R2[f'full_{sp}_swin_csplit_raw_cb']['fa'][str(a)][s]['foreign_det'][k] for a in ALPHAS] for k in ('mean', 'min', 'max')])
            assert new == old; n += 1
    return n


if __name__ == '__main__':
    print('series checked, identical to the original figures:', check_unchanged())
    figure7(); print('ok figure7_v2'); figure8(); print('ok figure8_v2')
