"""Accuracy check from saved per-run files only (no training).
Per configuration: mean over seeds of 8-class accuracy, 8-class Macro-F1 (incl. impurities) and 7-class Macro-F1
(grain classes, as in the paper), and the same metrics for the seed ensemble (mean softmax over seeds).
Cross-backbone ensemble (Swin-T + DINOv2): weight w in {0,0.1,...,1} chosen on VALIDATION Macro-F1 only."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from an2 import load_run, exists, mf1_7, mf1_8, IM
from c2 import RES
from sklearn.metrics import accuracy_score
sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
def metr(y, p): return dict(acc8=100*accuracy_score(y, p), mf1_8=100*mf1_8(y, p), mf1_7=100*mf1_7(y, p))
def seeds(run):
    R = load_run(run)
    assert all((r['test_rows'] == R[0]['test_rows']).all() for r in R), run
    return R
out = {}
def cfg(run):
    if not exists(run): return
    R = seeds(run); y = R[0]['y_test']
    per = [metr(y, r['logits'].argmax(1)) for r in R]
    ens = metr(y, np.mean([sm(r['logits']) for r in R], 0).argmax(1))
    out[run] = dict(n_seeds=len(R), n_test=len(y), mean={k: float(np.mean([m[k] for m in per])) for k in per[0]},
                    min={k: float(np.min([m[k] for m in per])) for k in per[0]},
                    max={k: float(np.max([m[k] for m in per])) for k in per[0]}, seed_ensemble=ens)
for c in ['maize', 'rice']:
    for s in ['osplit_raw_cb', 'csplit_raw_cb', 'csplit_r1_raw_cb', 'csplit_r2_raw_cb', 'csplit_raw_cb_e16']:
        cfg(f'full_{c}_swin_{s}')
    cfg(f'full_{c}_convnext+swin_csplit_raw_cb')
for c in ['wheat', 'maize', 'sorghum', 'rice']:
    for b in ['swin', 'dinov2']:
        for s in ['csplit_raw_cb', 'csplit_r1_raw_cb', 'csplit_r2_raw_cb', 'tsplit_raw_cb']:
            cfg(f'tiny_{c}_{b}_{s}')
    for s in ['csplit_raw_cb', 'csplit_r1_raw_cb', 'csplit_r2_raw_cb', 'tsplit_raw_cb']:   # Swin-T + DINOv2
        a, b = f'tiny_{c}_swin_{s}', f'tiny_{c}_dinov2_{s}'
        if not (exists(a) and exists(b)): continue
        A, B = seeds(a), seeds(b)
        if not ((A[0]['test_rows'] == B[0]['test_rows']).all() and (A[0]['val_rows'] == B[0]['val_rows']).all()): continue
        pa_v = np.mean([sm(r['logits_val']) for r in A], 0); pb_v = np.mean([sm(r['logits_val']) for r in B], 0)
        pa_t = np.mean([sm(r['logits']) for r in A], 0); pb_t = np.mean([sm(r['logits']) for r in B], 0)
        yv, yt = A[0]['y_val'], A[0]['y_test']
        ws = np.round(np.arange(0, 1.01, 0.1), 1)
        vf = [mf1_7(yv, (w*pa_v + (1-w)*pb_v).argmax(1)) for w in ws]
        w = float(ws[int(np.argmax(vf))])
        out[f'tiny_{c}_swin+dinov2_{s}'] = dict(w_swin_chosen_on_val=w, val_mf1_7=100*max(vf),
                                                test=metr(yt, (w*pa_t + (1-w)*pb_t).argmax(1)))
json.dump(out, open(os.path.join(RES, "R4_cmp.json"), "w"), indent=1)
for k, v in out.items():
    if 'mean' in v:
        print(f"{k:42s} n={v['n_test']:5d} seeds={v['n_seeds']} | mean acc8 {v['mean']['acc8']:5.1f} mF1_8 {v['mean']['mf1_8']:5.1f} mF1_7 {v['mean']['mf1_7']:5.1f}"
              f" | seed-ens acc8 {v['seed_ensemble']['acc8']:5.1f} mF1_8 {v['seed_ensemble']['mf1_8']:5.1f} mF1_7 {v['seed_ensemble']['mf1_7']:5.1f}")
    else:
        t = v['test']; print(f"{k:42s} w_swin={v['w_swin_chosen_on_val']} | acc8 {t['acc8']:5.1f} mF1_8 {t['mf1_8']:5.1f} mF1_7 {t['mf1_7']:5.1f}")
