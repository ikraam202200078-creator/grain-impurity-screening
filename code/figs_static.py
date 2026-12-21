"""Figures that do not depend on results: Figure 1 (example images, 600 dpi) and Figure 2 (two-stage screen)."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from PIL import Image
from c2 import IMG, FIG, ROOT, read_manifest

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7})


def square(p):
    im = Image.open(p).convert('RGB'); w, h = im.size; s = max(w, h)
    c = Image.new('RGB', (s, s)); c.paste(im, ((s - w) // 2, (s - h) // 2))
    return c.resize((300, 300), Image.BICUBIC)


# ------------------------------------------------------------------ Figure 1
rows = read_manifest('tiny')
LAB = {'wheat': ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', 'BP', 'IM'], 'maize': ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', 'HD', 'IM'],
       'sorghum': ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', 'HD', 'IM'], 'rice': ['NOR', 'F&S', 'SP', 'MY', 'AP', 'BN', 'UN', 'IM']}
rng = np.random.default_rng(3)
fig, axes = plt.subplots(5, 8, figsize=(7.0, 4.6), dpi=600)
for r, sp in enumerate(LAB):
    for c in range(8):
        cand = [x for x in rows if x['species'] == sp and int(x['label']) == c]
        x = cand[rng.integers(len(cand))]
        ax = axes[r, c]; ax.imshow(square(os.path.join(IMG, x['path']))); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(LAB[sp][c], fontsize=6.5, pad=2)
        if c == 0:
            ax.set_ylabel(sp.capitalize(), fontsize=7)
# row 5: varied impurity images of the complete subsets (from the random inspection sample)
picks = [('rice', 2), ('rice', 23), ('rice', 58), ('rice', 59), ('maize', 15), ('maize', 58), ('maize', 88), ('maize', 89)]
titles = ['dark fragment', 'light stone', 'speckled stone', 'seed-like', 'grey stone', 'white stone', 'fibrous clod', 'seed-like']
for c, ((sp, k), t) in enumerate(zip(picks, titles)):
    im_rows = [x for x in read_manifest(f'{sp}_full') if x['label'] == '7']
    sel = np.load(os.path.join(ROOT, 'inspect', f'im_sample_{sp}.npy'))
    ax = axes[4, c]; ax.imshow(square(os.path.join(IMG, im_rows[sel[k]]['path']))); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f'{sp}:\n{t}', fontsize=5.6, pad=2, linespacing=1.0)
    if c == 0:
        ax.set_ylabel('Impurities', fontsize=7)
fig.subplots_adjust(left=0.04, right=0.995, top=0.965, bottom=0.005, wspace=0.08, hspace=0.36)
fig.savefig(os.path.join(FIG, 'fig1_examples.png'), dpi=600); plt.close(fig)

# ------------------------------------------------------------------ Figure 2: two-stage screen
fig, ax = plt.subplots(figsize=(7.0, 3.9), dpi=600); ax.set_xlim(0, 100); ax.set_ylim(0, 58.5); ax.axis('off')


def box(x, y, w, h, txt, fc, ec, fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=1.0, color='#555555', shrinkA=0, shrinkB=0))


def line(xs, ys):
    ax.plot(xs, ys, color='#555555', lw=1.0)


box(0.5, 44, 13.5, 10, 'Kernel crop $x$\npadded to\n224×224 px', '#efefef', '#888888')
box(17.5, 44, 17, 10, 'Frozen Swin-T\n(ImageNet-1k)\nstages 2–4', '#fde3c8', '#e07b20')
box(38.5, 41.5, 33, 15, 'Head (trainable)\nstage 4: 1×1 conv → LN → CBAM → GAP\nstages 2, 3: GAP → linear → channel att.\nconcat → linear → GELU → dropout 0.2\nembedding $h\\in\\mathbb{R}^{384}$', '#ffffff', '#333333', 6.0)
box(76, 44, 23.5, 10, 'Grade head\n$g(h)=W_g h+b_g$\n(seven grain classes + IM)', '#e6f0fb', '#257de0')
arrow(14.5, 49, 17.5, 49); arrow(35.0, 49, 38.5, 49); arrow(72.0, 49, 76, 49)
line([55, 55], [41.2, 37.5]); line([22, 78], [37.5, 37.5]); arrow(22, 37.5, 22, 34.6); arrow(78, 37.5, 78, 34.6)
box(1, 22.5, 42, 11.8, 'Stage A: one-class detector, fitted on all grain\nclasses (sound and damaged): five-gate Deep SVDD\nensemble, or Mahalanobis distance (alternative);\nfires above the 97.5th percentile of validation grain', '#ece0f2', '#8e44ad', 6.0)
box(57, 22.5, 42, 11.8, 'Stage B: supervised impurity head\n$p_{\\mathrm{IM}}(h)=\\sigma(w_{\\mathrm{IM}}^{\\top}h+b_{\\mathrm{IM}})$\ndefault: fires if logit > 0\ncalibrated: 97.5th percentile of validation grain', '#ece0f2', '#8e44ad', 6.0)
ax.add_patch(Polygon([[40, 15.5], [50, 20.5], [60, 15.5], [50, 10.5]], closed=True, fc='white', ec='#333333', lw=1.1))
ax.text(50, 15.5, 'stages firing?', ha='center', va='center', fontsize=6.2)
line([22, 22], [22.2, 15.5]); arrow(22, 15.5, 40, 15.5); line([78, 78], [22.2, 15.5]); arrow(78, 15.5, 60, 15.5)
line([50, 50], [10.5, 8.5]); line([16, 84], [8.5, 8.5])
for xx, lab in ((16, 'both'), (50, 'exactly one'), (84, 'neither')):
    arrow(xx, 8.5, xx, 6.6); ax.text(xx + 1, 7.0, lab, fontsize=5.8, color='#444444')
box(4, 0.6, 24, 5.4, 'Reject automatically', '#f9d9d6', '#c0392b')
box(38, 0.6, 24, 5.4, 'Refer to inspector', '#fdf2cc', '#b8860b')
box(72, 0.6, 24, 5.4, 'Pass to grading', '#d5f2e3', '#27ae60')
fig.savefig(os.path.join(FIG, 'fig2_screen.png'), dpi=600, bbox_inches='tight', pad_inches=0.03); plt.close(fig)
print('ok')
