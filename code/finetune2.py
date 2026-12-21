"""Partial fine-tuning on GrainSet-tiny (capture-day split), and a converged linear reference.

arm 'ft'      : stages 1-3 frozen (cached stage-3 maps of the first revision); last stage (ResNet-50 layer4 /
                Swin-T stage 4 + final norm) and a linear classifier trained with the class-balanced loss,
                10 epochs, batch 32, AdamW (1e-4 stage, 1e-3 classifier, weight decay 0.05), 1-epoch warm-up,
                cosine decay, horizontal flip of the cached maps; epoch with best validation Macro-F1 kept.
arm 'linconv' : frozen last stage; pooled features computed once; linear classifier trained with the
                class-balanced loss to convergence (300 epochs, full-batch AdamW) for each learning rate in
                {1e-3, 3e-3, 1e-2, 3e-2} and weight decay in {0, 1e-4, 1e-2}; the setting and epoch with the best
                validation Macro-F1 are kept.
usage: python finetune2.py <resnet|swin> <ft|linconv> [--seeds 0 1 2]
"""
import os, math, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from sklearn.metrics import f1_score
from c2 import OLD_FEAT, RES, read_manifest
from heads import cb_weights, RowReader

ap = argparse.ArgumentParser()
ap.add_argument('bb'); ap.add_argument('arm')
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--epochs', type=int, default=10)
a = ap.parse_args()
torch.set_num_threads(4)
NAMES = {'resnet': 'resnet50.a1_in1k', 'swin': 'swin_tiny_patch4_window7_224.ms_in1k'}
rows = read_manifest('tiny')  # same row order as the first revision's manifest (only columns were added)
X = RowReader(os.path.join(OLD_FEAT, f'tiny_{a.bb}_stage3.npy'))
assert len(X) == len(rows)
y = np.array([int(r['label']) for r in rows]); grp = np.array([int(r['cgroup']) for r in rows])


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


def feats(ix):
    return torch.from_numpy(np.asarray(X[np.sort(ix)]).astype(np.float32))


outd = os.path.join(RES, f'tiny_finetune_{a.bb}_{a.arm}'); os.makedirs(outd, exist_ok=True)
for sp in ('wheat', 'maize', 'sorghum', 'rice'):
    sel = {s: np.array([i for i, r in enumerate(rows) if r['species'] == sp and r['csplit'] == s]) for s in ('train', 'val', 'test')}
    tr, va, te = sel['train'], sel['val'], sel['test']
    pv_labels = sorted(set(y[va].tolist()))
    w = cb_weights(np.bincount(y[tr], minlength=8))
    if a.arm == 'linconv':
        m = Last(a.bb).eval()
        with torch.no_grad():
            P = {s: torch.cat([m.pooled(feats(ix[i:i + 128])) for i in range(0, len(ix), 128)]) for s, ix in sel.items()}
    for seed in a.seeds:
        f = os.path.join(outd, f'{sp}_seed{seed}.npz')
        if os.path.exists(f):
            continue
        t0 = time.time()
        if a.arm == 'linconv':
            ytr_t = torch.from_numpy(y[tr]).long()
            best, cfg = (-1, None), None
            for lr in (1e-3, 3e-3, 1e-2, 3e-2):
                for wd in (0.0, 1e-4, 1e-2):
                    torch.manual_seed(seed)
                    fc = nn.Linear(P['train'].shape[1], 8)
                    opt = torch.optim.AdamW(fc.parameters(), lr=lr, weight_decay=wd)
                    for ep in range(300):
                        loss = F.cross_entropy(fc(P['train']), ytr_t, weight=w)
                        opt.zero_grad(); loss.backward(); opt.step()
                        if ep % 5 == 4:
                            with torch.no_grad():
                                f1 = f1_score(y[va], fc(P['val']).argmax(1).numpy(), labels=pv_labels, average='macro')
                            if f1 > best[0]:
                                best = (f1, {k: v.clone() for k, v in fc.state_dict().items()}); cfg = (lr, wd, ep + 1)
            fc = nn.Linear(P['train'].shape[1], 8); fc.load_state_dict(best[1])
            with torch.no_grad():
                pt = fc(P['test']).argmax(1).numpy()
            bestval = best[0]
        else:
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            model = Last(a.bb)
            groups = [{'params': list(model.stage.parameters()) + list(model.norm.parameters()), 'lr': 1e-4},
                      {'params': model.fc.parameters(), 'lr': 1e-3}]
            opt = torch.optim.AdamW(groups, weight_decay=0.05)
            bs = 32; steps = math.ceil(len(tr) / bs); total = a.epochs * steps
            base = [g['lr'] for g in opt.param_groups]
            aug = lambda t: torch.flip(t, dims=[3] if a.bb == 'resnet' else [2]) if rng.random() < 0.5 else t

            def predict(ix):
                model.eval(); out = []
                with torch.no_grad():
                    for i in range(0, len(ix), 128):
                        out.append(model(feats(ix[i:i + 128])))
                return torch.cat(out).numpy()
            bestval, state, step = -1, None, 0
            for ep in range(a.epochs):
                model.train(); perm = rng.permutation(tr)
                for b in range(steps):
                    ix = np.sort(perm[b * bs:(b + 1) * bs])
                    mult = (step + 1) / steps if step < steps else 0.5 * (1 + math.cos(math.pi * (step - steps) / max(1, total - steps)))
                    for g, b0 in zip(opt.param_groups, base):
                        g['lr'] = b0 * mult
                    loss = F.cross_entropy(model(aug(feats(ix))), torch.from_numpy(y[ix]).long(), weight=w)
                    opt.zero_grad(); loss.backward(); opt.step(); step += 1
                f1 = f1_score(y[va], predict(va).argmax(1), labels=pv_labels, average='macro')
                if f1 > bestval:
                    bestval, state = f1, {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(state)
            pt = predict(te).argmax(1); cfg = None
        yt = y[te]
        mf1 = f1_score(yt, pt, labels=sorted(set(yt.tolist())), average='macro')
        np.savez_compressed(f, y_test=yt, pred=pt, test_rows=te, group_test=grp[te], bestval=bestval,
                            cfg=np.array(cfg if cfg else [0, 0, 0], float))
        print(f'{a.bb} {a.arm} {sp} seed {seed}: test Macro-F1 {100 * mf1:.2f} val {100 * bestval:.2f} cfg {cfg} [{time.time() - t0:.0f}s]', flush=True)
