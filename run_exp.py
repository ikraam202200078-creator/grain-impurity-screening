"""Train frozen-feature heads, fit Deep SVDD gates, and save per-seed predictions.

usage: python run_exp.py --species rice --other maize --arch swin|convnext|hybrid
                         [--split split|rsplit] [--mode raw|masked|greyworld] [--dataset full|tiny]
                         [--seeds 0 1 2] [--epochs 8] [--train-subset FILE] [--gates 5]
Per seed it stores results/<run>/seed<k>.npz with test labels/predictions, impurity logits,
and the scores of `--gates` Deep SVDD gates (different initialisation seeds) on validation grain
kernels, own test crops and foreign-cereal test crops.
"""
import os, sys, json, time, argparse
import numpy as np, torch
from sklearn.metrics import f1_score
from common import FEAT, RES, read_manifest
from heads import load_stream, FeatSet, train_head, run_eval, fit_svdd

ap = argparse.ArgumentParser()
ap.add_argument('--species', required=True); ap.add_argument('--other', nargs='*', default=[])
ap.add_argument('--arch', required=True); ap.add_argument('--split', default='split')
ap.add_argument('--mode', default='raw'); ap.add_argument('--dataset', default='full')
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--epochs', type=int, default=8)
ap.add_argument('--warmup', type=int, default=1)
ap.add_argument('--train-subset', default=None); ap.add_argument('--gates', type=int, default=5)
ap.add_argument('--loss', default='cb'); ap.add_argument('--in-ram', action='store_true')
ap.add_argument('--tag', default='')
a = ap.parse_args()
torch.set_num_threads(4)

backbones = {'swin': ['swin'], 'convnext': ['convnext'], 'hybrid': ['convnext', 'swin']}[a.arch]
sub = '_sub' if a.train_subset else ''
run = f'{a.dataset}_{a.species}_{a.arch}_{a.split}_{a.mode}{sub}_{a.loss}{a.tag}'
outd = os.path.join(RES, run); os.makedirs(outd, exist_ok=True)
logf = open(os.path.join(outd, 'log.txt'), 'a')


def log(*m):
    s = ' '.join(str(x) for x in m); print(s, flush=True); logf.write(s + '\n'); logf.flush()


def split_sets(sp):
    """manifest name, rows, stream dicts and split indices for one species."""
    if a.dataset == 'full':
        mname = f'{sp}_full'
    else:
        mname = 'tiny'
    rows = read_manifest(mname)
    if a.dataset == 'tiny':
        keep = np.array([r['species'] == sp for r in rows])
    else:
        keep = np.ones(len(rows), bool)
    sk = np.array([r[a.split] for r in rows])
    y = np.array([int(r['label']) for r in rows])
    grp = np.array([int(r['group']) for r in rows])
    # raw features exist for every image; masked / colour-normalised full-scale features were
    # extracted only for the training subset plus all validation and test images ('_sub')
    feat_tag = lambda b: f'{mname}_{b}_{a.mode}' + ('_sub' if (a.mode != 'raw' and a.dataset == 'full') else '')
    streams = [load_stream(feat_tag(b), len(rows), FEAT) for b in backbones]
    have = np.all([s['pos'] >= 0 for s in streams], 0)
    idx = {s: np.where(keep & (sk == s) & have)[0] for s in ('train', 'val', 'test')}
    return rows, streams, y, grp, idx


rows, streams, y, grp, idx = split_sets(a.species)
if a.train_subset:
    allowed = set(np.load(a.train_subset).tolist())
    idx['train'] = np.array([i for i in idx['train'] if i in allowed])
log(f'== {run}: train {len(idx["train"])} val {len(idx["val"])} test {len(idx["test"])}')
tr = FeatSet(streams, idx['train'], in_ram=a.in_ram)
va = FeatSet(streams, idx['val']); te = FeatSet(streams, idx['test'])
foreign = []
for o in a.other:
    ro, so, yo, go, io = split_sets(o)
    foreign.append((o, FeatSet(so, io['test']), yo[io['test']]))
    log(f'   foreign {o}: {len(io["test"])} test crops')

for seed in a.seeds:
    f = os.path.join(outd, f'seed{seed}.npz')
    if os.path.exists(f):
        log('skip existing', f); continue
    t0 = time.time()
    model, bestval = train_head(tr, y[idx['train']], va, y[idx['val']], len(backbones), seed,
                                epochs=a.epochs, loss=a.loss, warmup=a.warmup, log=log)
    htr, _, _ = run_eval(model, tr)
    hva, gva, iva = run_eval(model, va)
    hte, gte, ite = run_eval(model, te)
    fo = [(o, *run_eval(model, fs), yo) for o, fs, yo in foreign]
    ytr = y[idx['train']]
    grain_tr = htr[ytr != 7]
    grain_va = y[idx['val']] != 7
    G = {'gate_val': [], 'gate_test': [], 'gate_foreign': []}
    gstates = []
    for k in range(a.gates):
        score = fit_svdd(grain_tr, seed=1000 * seed + k)
        gstates.append(score.state)
        G['gate_val'].append(score(hva[grain_va])); G['gate_test'].append(score(hte))
        G['gate_foreign'].append(np.concatenate([score(h) for _, h, _, _, _ in fo] + [np.zeros(0)]))
    torch.save({'head': model.state_dict(), 'gates': gstates, 'n_streams': len(backbones)},
               os.path.join(outd, f'seed{seed}.pt'))
    yte = y[idx['test']]
    present = sorted(set(yte.tolist()))
    mf1 = f1_score(yte, gte.argmax(1), labels=present, average='macro')
    np.savez_compressed(f, y_test=yte, pred=gte.argmax(1), logits=gte, imp_test=ite, group_test=grp[idx['test']],
                        imp_val=iva[grain_va], y_val=y[idx['val']], pred_val=gva.argmax(1),
                        imp_foreign=np.concatenate([i for _, _, _, i, _ in fo] + [np.zeros(0)]),
                        y_foreign=np.concatenate([yy for *_, yy in fo] + [np.zeros(0, int)]),
                        foreign_species=np.array(sum([[o] * len(yy) for o, *_, yy in fo], [])),
                        gate_val=np.stack(G['gate_val']), gate_test=np.stack(G['gate_test']),
                        gate_foreign=np.stack(G['gate_foreign']), test_rows=idx['test'], bestval=bestval)
    log(f'seed {seed}: test Macro-F1 {100 * mf1:.2f} (best val {100 * bestval:.2f}) [{time.time() - t0:.0f}s]')
log('finished', run)
