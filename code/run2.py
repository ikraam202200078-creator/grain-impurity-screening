"""Train frozen-feature heads, fit Deep SVDD gates and save per-seed predictions AND embeddings
(so that further distance scores can be computed later without retraining).

usage: python run2.py --dataset full|tiny --species rice --other maize --backbones swin [convnext]
                      [--split csplit] [--mode raw] [--seeds 0 1 2] [--epochs 8] [--loss cb]
                      [--train-subset FILE] [--feat-suffix _c] [--name RUN]
"""
import os, sys, json, time, argparse
import numpy as np, torch
from sklearn.metrics import f1_score
from c2 import RES, read_manifest, feat_dir
from heads2 import load_stream, FeatSet, run_eval, fit_svdd, train_head2, stream_dims

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='full'); ap.add_argument('--species', required=True)
ap.add_argument('--other', nargs='*', default=[]); ap.add_argument('--backbones', nargs='+', required=True)
ap.add_argument('--split', default='csplit'); ap.add_argument('--mode', default='raw')
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--epochs', type=int, default=8)
ap.add_argument('--warmup', type=int, default=1); ap.add_argument('--loss', default='cb')
ap.add_argument('--train-subset', default=None); ap.add_argument('--gates', type=int, default=5)
ap.add_argument('--feat-suffix', default=''); ap.add_argument('--name', default=None)
ap.add_argument('--in-ram', action='store_true')
ap.add_argument('--variant', default='full'); ap.add_argument('--lam-imp', type=float, default=0.5)
a = ap.parse_args()
torch.set_num_threads(4)
arch = '+'.join(a.backbones)
run = a.name or f'{a.dataset}_{a.species}_{arch}_{a.split}_{a.mode}_{a.loss}'
outd = os.path.join(RES, run); os.makedirs(outd, exist_ok=True)
if all(os.path.exists(os.path.join(outd, f'seed{k}.npz')) for k in a.seeds):
    print('skip (done)', run, flush=True); sys.exit()
logf = open(os.path.join(outd, 'log.txt'), 'a')


def log(*m):
    s = ' '.join(str(x) for x in m); print(s, flush=True); logf.write(s + '\n'); logf.flush()


def sets(sp):
    mname = f'{sp}_full' if a.dataset == 'full' else 'tiny'
    rows = read_manifest(mname)
    keep = np.ones(len(rows), bool) if a.dataset == 'full' else np.array([r['species'] == sp for r in rows])
    sk = np.array([r[a.split] for r in rows]); y = np.array([int(r['label']) for r in rows])
    grp = np.array([int(r['cgroup'] if a.split not in ('split', 'rsplit') else r['group']) for r in rows])
    streams = []
    for b in a.backbones:
        tag = f'{mname}_{b}_{a.mode}{a.feat_suffix}'
        streams.append(load_stream(tag, len(rows), feat_dir(tag)))
    have = np.all([s['pos'] >= 0 for s in streams], 0)
    idx = {s: np.where(keep & (sk == s) & have)[0] for s in ('train', 'val', 'test')}
    miss = {s: int((keep & (sk == s) & ~have).sum()) for s in ('train', 'val', 'test')}
    return rows, streams, y, grp, idx, miss


rows, streams, y, grp, idx, miss = sets(a.species)
if a.train_subset:
    allowed = set(np.load(a.train_subset).tolist())
    idx['train'] = np.array([i for i in idx['train'] if i in allowed])
log(f'== {run}: train {len(idx["train"])} val {len(idx["val"])} test {len(idx["test"])}; without features {miss}')
dims = stream_dims(streams)
tr = FeatSet(streams, idx['train'], in_ram=a.in_ram and all(d[2] == 768 for d in dims)); va = FeatSet(streams, idx['val']); te = FeatSet(streams, idx['test'])
foreign = []
for o in a.other:
    ro, so, yo, go, io, mo = sets(o)
    foreign.append((o, FeatSet(so, io['test']), yo[io['test']], io['test']))
    log(f'   foreign {o}: {len(io["test"])} test crops ({int((yo[io["test"]] == 7).sum())} impurities); without features {mo["test"]}')

for seed in a.seeds:
    f = os.path.join(outd, f'seed{seed}.npz')
    if os.path.exists(f):
        log('skip existing', f); continue
    t0 = time.time()
    model, bestval = train_head2(tr, y[idx['train']], va, y[idx['val']], dims, seed, epochs=a.epochs,
                                 loss=a.loss, warmup=a.warmup, log=log, variant=a.variant, lam_imp=a.lam_imp)
    htr, _, _ = run_eval(model, tr)
    hva, gva, iva = run_eval(model, va)
    hte, gte, ite = run_eval(model, te)
    fo = [(o, *run_eval(model, fs), yo, ro) for o, fs, yo, ro in foreign]
    ytr = y[idx['train']]
    grain_va = y[idx['val']] != 7
    G = {'gate_val': [], 'gate_test': [], 'gate_foreign': []}
    gstates = []
    for k in range(a.gates):
        score = fit_svdd(htr[ytr != 7], seed=1000 * seed + k)
        gstates.append(score.state)
        G['gate_val'].append(score(hva[grain_va])); G['gate_test'].append(score(hte))
        G['gate_foreign'].append(np.concatenate([score(h) for _, h, _, _, _, _ in fo] + [np.zeros(0)]))
    torch.save({'head': model.state_dict(), 'gates': gstates, 'dims': dims}, os.path.join(outd, f'seed{seed}.pt'))
    yte = y[idx['test']]
    present = sorted(set(yte.tolist()))
    mf1 = f1_score(yte, gte.argmax(1), labels=present, average='macro')
    fcat = lambda k: np.concatenate([x[k] for x in fo]) if fo else np.zeros(0)
    np.savez_compressed(
        f, y_test=yte, pred=gte.argmax(1), logits=gte, imp_test=ite, group_test=grp[idx['test']],
        imp_val=iva[grain_va], y_val=y[idx['val']], pred_val=gva.argmax(1), logits_val=gva, imp_val_all=iva,
        imp_foreign=fcat(3), logits_foreign=fcat(2), y_foreign=fcat(4).astype(int) if fo else np.zeros(0, int),
        foreign_rows=fcat(5).astype(int) if fo else np.zeros(0, int),
        foreign_species=np.array(sum([[z[0]] * len(z[4]) for z in fo], [])),
        gate_val=np.stack(G['gate_val']), gate_test=np.stack(G['gate_test']), gate_foreign=np.stack(G['gate_foreign']),
        test_rows=idx['test'], val_rows=idx['val'], train_rows=idx['train'], bestval=bestval,
        h_train=htr.astype(np.float16), y_train=ytr, h_val=hva.astype(np.float16), h_test=hte.astype(np.float16),
        h_foreign=fcat(1).astype(np.float16) if fo else np.zeros((0, htr.shape[1]), np.float16),
        W_grade=model.grade.weight.detach().numpy(), b_grade=model.grade.bias.detach().numpy())
    log(f'seed {seed}: test Macro-F1 {100 * mf1:.2f} (best val {100 * bestval:.2f}) [{time.time() - t0:.0f}s]')
log('finished', run)
