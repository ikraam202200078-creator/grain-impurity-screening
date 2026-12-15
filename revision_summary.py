"""Collect all re-implemented runs into results/revision_summary.json (numbers quoted in the manuscript)
and print a human-readable report."""
import os, json, glob
import numpy as np
from analyze import summarise, cluster_boot_diff, colour_gate, cp, load_run, macro_f1
from holm_reported import FAMILY, p_from_ci, holm
from common import RES, read_manifest

S = {}
sp_other = {'rice': 'maize', 'maize': 'rice'}


def exists(run):
    return len(glob.glob(os.path.join(RES, run, 'seed*.npz'))) > 0


def fmt(x, d=1):
    return f'{100 * x:.{d}f}'


rep = []
for sp in ('maize', 'rice'):
    for arch in ('convnext', 'swin', 'hybrid'):
        for split in ('split', 'rsplit'):
            run = f'full_{sp}_{arch}_{split}_raw_cb'
            if not exists(run):
                continue
            for which in ('single', 'ensemble', 'single_all'):
                s = summarise(run, which)
                S[f'{run}|{which}'] = {k: s[k] for k in ('n', 'mean', 'sd', 'min', 'max')}
            # Clopper-Pearson for IM recall per seed (k of n)
            s = summarise(run, 'single')
            cps = [cp(p['im_recalled'], p['n_im']) for p in s['per']]
            S[f'{run}|cp_recall'] = [[100 * lo, 100 * hi] for lo, hi in cps]
            S[f'{run}|im_counts'] = [[p['im_recalled'], p['n_im']] for p in s['per']]
            S[f'{run}|rej_counts'] = [[p['rej_correct'], p['n_rej']] for p in s['per']]
            S[f'{run}|macro_f1_seeds'] = [p['macro_f1'] for p in s['per']]
    # control experiment (subset-trained Swin-T)
    for mode in ('raw', 'masked', 'greyworld', 'grey'):
        run = f'full_{sp}_swin_split_{mode}_sub_cb'
        if exists(run):
            for which in ('single', 'ensemble'):
                s = summarise(run, which)
                S[f'{run}|{which}'] = {k: s[k] for k in ('n', 'mean', 'sd', 'min', 'max')}
    # colour baselines at full scale (grouped split): manifest per species, foreign from the other species
    try:
        S[f'colour_full_{sp}'] = colour_gate(f'{sp}_full', sp, [sp_other[sp]], feat_manifest_other=f'{sp_other[sp]}_full')
    except Exception as e:
        print('colour', sp, e)

for sp in ('wheat', 'maize', 'sorghum', 'rice'):
    for mode in ('raw', 'masked', 'greyworld'):
        run = f'tiny_{sp}_swin_split_{mode}_cb'
        if exists(run):
            for which in ('single', 'ensemble'):
                s = summarise(run, which)
                S[f'{run}|{which}'] = {k: s[k] for k in ('n', 'mean', 'sd', 'min', 'max')}
# paired bootstrap comparisons (re-implemented runs)
new_cmp = []
for sp in ('maize', 'rice'):
    for a, bb in (('hybrid', 'swin'), ('hybrid', 'convnext'), ('swin', 'convnext')):
        ra, rb = f'full_{sp}_{a}_split_raw_cb', f'full_{sp}_{bb}_split_raw_cb'
        if exists(ra) and exists(rb):
            d, lo, hi, p = cluster_boot_diff(ra, rb)
            new_cmp.append((f'Re-impl. full {sp}: {a} - {bb}', d, lo, hi, p))
for bb in ('resnet', 'swin'):
    for spc in ('wheat', 'maize', 'sorghum', 'rice'):
        fa = sorted(glob.glob(os.path.join(RES, f'tiny_finetune_{bb}_ft', f'{spc}_seed*.npz')))
        fb = sorted(glob.glob(os.path.join(RES, f'tiny_finetune_{bb}_frozen', f'{spc}_seed*.npz')))
        if fa and fb:
            # write temp run dirs for the bootstrap helper
            for tag, fs in (('A', fa), ('B', fb)):
                dd = os.path.join(RES, f'_tmp_{tag}'); os.makedirs(dd, exist_ok=True)
                for f in glob.glob(os.path.join(dd, '*')):
                    os.remove(f)
                for k, f in enumerate(fs):
                    np.savez(os.path.join(dd, f'seed{k}.npz'), **dict(np.load(f)))
            d, lo, hi, p = cluster_boot_diff('_tmp_A', '_tmp_B')
            ftm = [100 * macro_f1(dict(np.load(f))['y_test'], dict(np.load(f))['pred']) for f in fa]
            frm = [100 * macro_f1(dict(np.load(f))['y_test'], dict(np.load(f))['pred']) for f in fb]
            S[f'ft_{bb}_{spc}'] = dict(ft=[float(np.mean(ftm)), float(np.std(ftm, ddof=1))],
                                       frozen=[float(np.mean(frm)), float(np.std(frm, ddof=1))], diff=[d, lo, hi, p])
            new_cmp.append((f'Tiny {spc}: last-stage fine-tuned - frozen {bb}', d, lo, hi, p))

fam = [(lab, d, lo, hi, p_from_ci(d, lo, hi), src) for lab, d, lo, hi, src in FAMILY] + \
      [(lab, d, lo, hi, p, 'Re-implemented') for lab, d, lo, hi, p in new_cmp]
adj = holm([f[4] for f in fam])
S['holm'] = [dict(label=f[0], diff=f[1], lo=f[2], hi=f[3], p=f[4], source=f[5], p_holm=float(a)) for f, a in zip(fam, adj)]
S['holm_m'] = len(fam)
json.dump(S, open(os.path.join(RES, 'revision_summary_raw.json'), 'w'), indent=1, default=float)
for f in S['holm']:
    print(f"{f['label']:55s} {f['diff']:+6.2f} [{f['lo']:+.2f},{f['hi']:+.2f}] p={f['p']:.4f} holm={f['p_holm']:.4f}")
for k, v in S.items():
    if '|single' in k or '|ensemble' in k:
        m = v['mean']
        print(f"{k:50s} F1 {fmt(m['macro_f1'])} rec {fmt(m['recall'])} prec {fmt(m['precision_rej'])} ref {fmt(m['referral'], 2)} "
              f"for {fmt(m['foreign_det'])} [{fmt(v['min']['foreign_det'])}-{fmt(v['max']['foreign_det'])}] sd {fmt(v['sd']['foreign_det'])} "
              f"head {fmt(m['head_foreign'])} gate {fmt(m['gate_foreign'])} auc {fmt(m['gate_auroc'])} flag {fmt(m['gate_flag'])}")
for k, v in S.items():
    if k.startswith('colour_full'):
        print(k, {n: {a: round(100 * b, 1) if isinstance(b, float) else b for a, b in d.items()} for n, d in v.items()})
