"""Mahalanobis colour gate on the control subsets (raw, masked, colour-normalised images); same protocol as
analyze.colour_gate but restricted to the training subset. Saves results/colour_control.json."""
import os, json
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from common import FEAT, RES, DATA, read_manifest
out = {}
other = {'rice': 'maize', 'maize': 'rice'}
def load(sp, mode, nm):
    rows = read_manifest(f'{sp}_full'); idx = np.load(os.path.join(DATA, f'subset_{sp}_full.npy'))
    if mode == 'raw':
        X = np.load(os.path.join(FEAT, f'colour_{sp}_full_raw_{nm}.npy'))[idx]
    else:
        X = np.load(os.path.join(FEAT, f'colour_{sp}_full_{mode}_sub_{nm}.npy'))
    y = np.array([int(rows[i]['label']) for i in idx]); s = np.array([rows[i]['split'] for i in idx])
    return X, y, s
for sp in ('rice', 'maize'):
    for mode in ('raw', 'masked', 'greyworld', 'grey'):
        for nm in ('rgb', 'hsv', 'mom'):
            if not os.path.exists(os.path.join(FEAT, f'colour_{sp}_full_{mode}_sub_{nm}.npy')) and mode != 'raw':
                continue
            X, y, s = load(sp, mode, nm); Xo, yo, so = load(other[sp], mode, nm)
            tr = (s == 'train') & (y != 7); va = (s == 'val') & (y != 7); te = s == 'test'
            lw = LedoitWolf().fit(X[tr]); tau = np.percentile(lw.mahalanobis(X[va]), 97.5)
            st, sf = lw.mahalanobis(X[te]), lw.mahalanobis(Xo[so == 'test'])
            im = y[te] == 7; g = ~im
            out[f'{sp}|{mode}|{nm}'] = dict(foreign_det=float((sf > tau).mean()), recall=float((st > tau)[im].mean()),
                auroc=float(roc_auc_score(np.r_[np.zeros(g.sum()), np.ones(len(sf))], np.r_[st[g], sf])))
            print(sp, mode, nm, {k: round(100 * v, 1) for k, v in out[f'{sp}|{mode}|{nm}'].items()})
json.dump(out, open(os.path.join(RES, 'colour_control.json'), 'w'), indent=1)
