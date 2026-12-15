"""Experiment 7 (CPU-feasible variant): partial fine-tuning of ResNet-50 and Swin-T on the
metadata-grouped GrainSet-tiny split. Stages 1-3 stay frozen (their outputs are cached once);
the last stage (ResNet-50 layer4 / Swin-T stage 4 + final norm) and a linear classifier are trained
with the class-balanced loss. The 'frozen' arm trains only the linear classifier on the same pooled
last-stage features, giving a within-script frozen vs fine-tuned comparison.

usage: python finetune.py cache <resnet|swin>
       python finetune.py train <resnet|swin> <frozen|ft> --seeds 0 1 2
"""
import os, sys, math, time, argparse, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from sklearn.metrics import f1_score
from common import DATA, FEAT, RES, read_manifest, load_image, to_tensor_array
from heads import cb_weights

ap = argparse.ArgumentParser()
ap.add_argument('cmd'); ap.add_argument('bb'); ap.add_argument('arm', nargs='?', default='ft')
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--epochs', type=int, default=10)
a = ap.parse_args()
torch.set_num_threads(4)
NAMES = {'resnet': 'resnet50.a1_in1k', 'swin': 'swin_tiny_patch4_window7_224.ms_in1k'}
rows = read_manifest('tiny')
cache = os.path.join(FEAT, f'tiny_{a.bb}_stage3.npy')

if a.cmd == 'cache':
    # stage-3 output: ResNet-50 layer3 is feature index 3 (index 0 is the stem); Swin-T stage 3 is index 2
    m = timm.create_model(NAMES[a.bb], pretrained=True, features_only=True,
                          out_indices=(3,) if a.bb == 'resnet' else (2,)).eval()
    shape = (len(rows), 1024, 14, 14) if a.bb == 'resnet' else (len(rows), 14, 14, 384)
    out = np.lib.format.open_memmap(cache, 'w+', np.float16, shape)
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(rows), 32):
            x = np.stack([to_tensor_array(load_image(os.path.join(DATA, r['path']))) for r in rows[i:i + 32]])
            out[i:i + len(x)] = m(torch.from_numpy(x))[0].numpy().astype(np.float16)
            if i % 640 == 0:
                out.flush()
                print(a.bb, i, f'{time.time() - t0:.0f}s', flush=True)
    out.flush(); del out
    open(cache + '.done', 'w').write('ok'); print('cached', cache); sys.exit()


class Last(nn.Module):
    def __init__(self, bb, K=8):
        super().__init__()
        full = timm.create_model(NAMES[bb], pretrained=True)
        self.bb = bb
        if bb == 'resnet':
            self.stage, self.norm, d = full.layer4, nn.Identity(), 2048
        else:
            self.stage, self.norm, d = full.layers[3], full.norm, 768
        self.fc = nn.Linear(d, K)

    def pooled(self, x):
        z = self.norm(self.stage(x))
        return z.mean((2, 3)) if self.bb == 'resnet' else z.mean((1, 2))

    def forward(self, x):
        return self.fc(self.pooled(x))


from heads import RowReader
X = RowReader(cache)  # buffered row reads: the cache (1-2.6 GB) is never mapped into RAM
species = ['wheat', 'maize', 'sorghum', 'rice']
outd = os.path.join(RES, f'tiny_finetune_{a.bb}_{a.arm}'); os.makedirs(outd, exist_ok=True)
summary = {}
for sp in species:
    sel = {s: np.array([i for i, r in enumerate(rows) if r['species'] == sp and r['split'] == s]) for s in ('train', 'val', 'test')}
    y = np.array([int(r['label']) for r in rows])
    for seed in a.seeds:
        f = os.path.join(outd, f'{sp}_seed{seed}.npz')
        if os.path.exists(f):
            continue
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = Last(a.bb)
        if a.arm == 'frozen':  # train the classifier only, on fixed pooled last-stage features
            for p in list(model.stage.parameters()) + list(model.norm.parameters()):
                p.requires_grad = False
            groups = [{'params': model.fc.parameters(), 'lr': 1e-3}]
        else:
            groups = [{'params': list(model.stage.parameters()) + list(model.norm.parameters()), 'lr': 1e-4},
                      {'params': model.fc.parameters(), 'lr': 1e-3}]
        opt = torch.optim.AdamW(groups, weight_decay=0.05)
        bs = 32; tr = sel['train']; steps = math.ceil(len(tr) / bs); total = a.epochs * steps
        base = [g['lr'] for g in opt.param_groups]
        w = cb_weights(np.bincount(y[tr], minlength=8))
        aug = lambda t: torch.flip(t, dims=[3] if a.bb == 'resnet' else [2]) if rng.random() < 0.5 else t
        def feats(ix):
            return torch.from_numpy(np.asarray(X[np.sort(ix)]).astype(np.float32))
        def predict(ix):
            model.eval(); out = []
            with torch.no_grad():
                for i in range(0, len(ix), 128):
                    out.append(model(feats(ix[i:i + 128])))
            return torch.cat(out).numpy()
        best, state, step, t0 = -1, None, 0, time.time()
        present_v = sorted(set(y[sel['val']].tolist()))
        for ep in range(a.epochs):
            model.train()
            if a.arm == 'frozen':
                model.stage.eval()
            perm = rng.permutation(tr)
            for b in range(steps):
                ix = np.sort(perm[b * bs:(b + 1) * bs])
                lr_mult = (step + 1) / steps if step < steps else 0.5 * (1 + math.cos(math.pi * (step - steps) / max(1, total - steps)))
                for g, b0 in zip(opt.param_groups, base):
                    g['lr'] = b0 * lr_mult
                xb = aug(feats(ix))  # horizontal flip of the cached stage-3 map (only augmentation possible here)
                loss = F.cross_entropy(model(xb), torch.from_numpy(y[ix]).long(), weight=w)
                opt.zero_grad(); loss.backward(); opt.step(); step += 1
            pv = predict(sel['val']).argmax(1)
            f1 = f1_score(y[sel['val']], pv, labels=present_v, average='macro')
            if f1 > best:
                best, state = f1, {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        pt = predict(sel['test']).argmax(1); yt = y[sel['test']]
        mf1 = f1_score(yt, pt, labels=sorted(set(yt.tolist())), average='macro')
        np.savez_compressed(f, y_test=yt, pred=pt, test_rows=sel['test'],
                            group_test=np.array([int(rows[i]['group']) for i in sel['test']]), bestval=best)
        print(f'{a.bb} {a.arm} {sp} seed {seed}: test Macro-F1 {100 * mf1:.2f} val {100 * best:.2f} [{time.time() - t0:.0f}s]', flush=True)
