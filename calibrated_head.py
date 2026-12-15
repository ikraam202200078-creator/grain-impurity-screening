"""High-recall operating point of the two-stage rule: the impurity-head threshold is set, like the gate's,
at the 97.5th percentile of its scores on validation grain kernels (no test data used).
Writes results/calibrated_head.json."""
import json, os
import numpy as np
from sklearn.metrics import roc_auc_score
from analyze import load_run, gate_scores, IM, cp
from common import RES

out = {}
for sp in ('maize', 'rice'):
    for arch in ('swin', 'hybrid'):
        per = []
        for d in load_run(f'full_{sp}_{arch}_split_raw_cb'):
            y = d['y_test']; im = y == IM; g = ~im
            tau_b = np.percentile(d['imp_val'], 97.5)
            sv, st, sf = gate_scores(d, 'ensemble'); tau_a = np.percentile(sv, 97.5)
            A_t, A_f = st > tau_a, sf > tau_a
            B_t, B_f = d['imp_test'] > tau_b, d['imp_foreign'] > tau_b
            rej, ref = A_t & B_t, A_t ^ B_t
            per.append(dict(
                n_im=int(im.sum()), im_recalled=int((A_t | B_t)[im].sum()),
                n_rej=int(rej.sum()), rej_correct=int((rej & im).sum()),
                precision_rej=float((rej & im).sum() / max(rej.sum(), 1)), referral=float(ref.mean()),
                foreign_det=float((A_f | B_f).mean()), foreign_rejected=float((A_f & B_f).mean()),
                head_cal_foreign=float(B_f.mean()), head_default_foreign=float((d['imp_foreign'] > 0).mean()),
                head_auroc=float(roc_auc_score(np.r_[np.zeros(g.sum()), np.ones(len(sf))],
                                               np.r_[d['imp_test'][g], d['imp_foreign']]))))
        m = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        m.update(min_foreign=min(p['foreign_det'] for p in per), max_foreign=max(p['foreign_det'] for p in per),
                 recall_lower=min(cp(p['im_recalled'], p['n_im'])[0] for p in per), per=per)
        out[f'{sp}_{arch}'] = m
        print(sp, arch, {k: round(100 * v, 1) for k, v in m.items() if isinstance(v, float)})
json.dump(out, open(os.path.join(RES, 'calibrated_head.json'), 'w'), indent=1)
