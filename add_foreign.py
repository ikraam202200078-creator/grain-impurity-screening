"""Add foreign-cereal scores to finished runs (when the other species' features became available later).
usage: python add_foreign.py <run_dir_name> --other maize [--dataset full --mode raw --split split]"""
import os, argparse, glob
import numpy as np, torch
from common import FEAT, RES, read_manifest
from heads import Head, load_stream, FeatSet, run_eval, svdd_scorer
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--other', nargs='+', required=True)
ap.add_argument('--dataset', default='full'); ap.add_argument('--mode', default='raw'); ap.add_argument('--split', default='split')
ap.add_argument('--arch', required=True)
a = ap.parse_args(); torch.set_num_threads(4)
backbones = {'swin': ['swin'], 'convnext': ['convnext'], 'hybrid': ['convnext', 'swin']}[a.arch]
fsets = []
for o in a.other:
    mname = f'{o}_full' if a.dataset == 'full' else 'tiny'
    rows = read_manifest(mname)
    tag = lambda b: f'{mname}_{b}_{a.mode}' + ('_sub' if (a.mode != 'raw' and a.dataset == 'full') else '')
    streams = [load_stream(tag(b), len(rows), FEAT) for b in backbones]
    have = np.all([s['pos'] >= 0 for s in streams], 0)
    sel = np.where(np.array([r[a.split] == 'test' and (a.dataset == 'full' or r['species'] == o) for r in rows]) & have)[0]
    fsets.append((o, FeatSet(streams, sel), np.array([int(rows[i]['label']) for i in sel])))
for f in sorted(glob.glob(os.path.join(RES, a.run, 'seed*.npz'))):
    d = dict(np.load(f, allow_pickle=True))
    st = torch.load(f.replace('.npz', '.pt'), weights_only=False)
    m = Head(st['n_streams']); m.load_state_dict(st['head']); m.eval()
    H, I, Y, S = [], [], [], []
    for o, fs, yo in fsets:
        h, _, imp = run_eval(m, fs); H.append(h); I.append(imp); Y.append(yo); S += [o] * len(yo)
    H = np.concatenate(H)
    d['gate_foreign'] = np.stack([svdd_scorer(g)(H) for g in st['gates']])
    d['imp_foreign'] = np.concatenate(I); d['y_foreign'] = np.concatenate(Y); d['foreign_species'] = np.array(S)
    np.savez_compressed(f, **d); print('updated', f, H.shape)
