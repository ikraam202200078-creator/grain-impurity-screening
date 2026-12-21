"""Head of the first revision generalised to any backbone widths, plus the long-tail losses.
For ConvNeXt-T / Swin-T streams the architecture is identical to heads.Head:
  stage-4 map: 1x1 conv to D=384, GroupNorm(1) (layer normalisation over c,h,w), CBAM;
  stage-2/3 pooled vectors: linear projection + channel attention;
  embedding h = Dropout(GELU(W_h [z2; z3; z4] + b)), grade logits g = W_g h + b_g, impurity logit w_imp^T h + b.
"""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from heads import CBAM, ChannelAtt, cb_weights, FeatSet, load_stream, run_eval, fit_svdd, svdd_scorer  # noqa


class Head2(nn.Module):
    """variant (head ablation): 'full' (default, Section 3.3); 'nocbam' (stages 2-4, no CBAM, no channel attention);
    's4' (stage 4 only: 1x1 conv, LN, GAP, embedding layer; no CBAM); 'linear' (linear probe: h = GAP of the frozen
    stage-4 map, linear grade and impurity outputs, no trainable embedding)."""
    def __init__(self, dims, D=384, K=8, p=0.2, variant='full'):
        super().__init__()
        self.variant = variant
        c2, c3, c4 = (sum(d[i] for d in dims) for i in range(3))
        if variant == 'linear':
            self.grade = nn.Linear(c4, K); self.imp = nn.Linear(c4, 1)
            return
        self.p4 = nn.Conv2d(c4, D, 1); self.gn = nn.GroupNorm(1, D)
        self.cbam = CBAM(D) if variant == 'full' else nn.Identity()
        if variant in ('full', 'nocbam'):
            # same creation order as the original head (p2, a2, p3, a3) so that 'full' initialises identically
            self.p2 = nn.Linear(c2, 192); self.a2 = ChannelAtt(192) if variant == 'full' else nn.Identity()
            self.p3 = nn.Linear(c3, 384); self.a3 = ChannelAtt(384) if variant == 'full' else nn.Identity()
            din = 192 + 384 + D
        else:
            din = D
        self.fc = nn.Sequential(nn.Linear(din, D), nn.GELU(), nn.Dropout(p))
        self.grade = nn.Linear(D, K); self.imp = nn.Linear(D, 1)

    def embed(self, s2, s3, s4):
        if self.variant == 'linear':
            return s4.mean((2, 3))
        z = self.cbam(self.gn(self.p4(s4))).mean((2, 3))
        if self.variant == 's4':
            return self.fc(z)
        return self.fc(torch.cat([self.a2(self.p2(s2)), self.a3(self.p3(s3)), z], 1))

    def forward(self, s2, s3, s4):
        h = self.embed(s2, s3, s4)
        return h, self.grade(h), self.imp(h).squeeze(1)


def stream_dims(streams):
    return [(s['s2'].shape[1], s['s3'].shape[1], s['s4'].shape[1]) for s in streams]


class LDAM(nn.Module):
    def __init__(self, counts, max_m=0.5, s=30.0):
        super().__init__()
        m = 1.0 / np.sqrt(np.sqrt(np.maximum(counts, 1)))
        self.m = torch.tensor(m * (max_m / m.max()), dtype=torch.float32); self.s = s

    def forward(self, g, y, weight=None):
        gm = g - F.one_hot(y, g.shape[1]).float() * self.m[None, :]
        return F.cross_entropy(self.s * gm, y, weight=weight)


def grade_loss(kind, g, y, counts, w_cb, ep, epochs, ldam=None):
    if kind == 'ce':
        return F.cross_entropy(g, y)
    if kind in ('cb', 'cbcrt'):
        return F.cross_entropy(g, y, weight=w_cb)
    if kind == 'focal':
        logp = F.log_softmax(g, 1).gather(1, y[:, None]).squeeze(1)
        return (-(1 - logp.exp()) ** 2 * logp).mean()
    if kind == 'la':  # logit adjustment, tau = 1
        prior = torch.tensor(np.maximum(counts, 1) / np.maximum(counts, 1).sum(), dtype=torch.float32)
        return F.cross_entropy(g + torch.log(prior)[None, :], y)
    if kind == 'ldam':  # LDAM with deferred re-weighting in the last 20% of epochs
        return ldam(g, y, weight=w_cb if ep >= int(0.8 * epochs) else None)
    raise ValueError(kind)


def train_head2(tr, ytr, va, yva, dims, seed, epochs=8, bs=128, lr=1e-3, wd=0.05, loss='cb', lam_imp=0.5,
                warmup=1, log=print, variant='full'):
    torch.manual_seed(seed); np.random.seed(seed)
    K = 8
    model = Head2(dims, variant=variant)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = math.ceil(tr.n / bs); total = epochs * steps; wsteps = warmup * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / wsteps if s < wsteps else
                                              0.5 * (1 + math.cos(math.pi * (s - wsteps) / max(1, total - wsteps))))
    counts = np.bincount(ytr, minlength=K)
    w = cb_weights(counts)
    ldam = LDAM(counts) if loss == 'ldam' else None
    present = sorted(set(yva.tolist()))
    best, best_state, rng = -1, None, np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr.n)
        for b in range(steps):
            ix = np.sort(perm[b * bs:(b + 1) * bs])
            y = torch.from_numpy(ytr[ix]).long()
            _, g, imp = model(*tr.batch(ix))
            l = grade_loss(loss, g, y, counts, w, ep, epochs, ldam) + \
                lam_imp * F.binary_cross_entropy_with_logits(imp, (y == 7).float())
            opt.zero_grad(); l.backward(); opt.step(); sched.step()
        _, gv, _ = run_eval(model, va)
        f1 = f1_score(yva, gv.argmax(1), labels=present, average='macro')
        log(f'  seed {seed} epoch {ep + 1}/{epochs} val Macro-F1 {100 * f1:.2f}')
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if loss == 'cbcrt':  # decoupled classifier retraining: re-initialise W_g, b_g; class-balanced sampling, CE, 10 epochs
        model.grade.reset_parameters()
        for n_, p_ in model.named_parameters():
            p_.requires_grad = n_.startswith('grade.')
        opt2 = torch.optim.AdamW(model.grade.parameters(), lr=lr, weight_decay=wd)
        pw = 1.0 / np.maximum(counts, 1)[ytr]; pw /= pw.sum()
        best = -1
        for ep in range(10):
            model.eval()  # trunk (and dropout) fixed
            for b in range(steps):
                ix = np.sort(rng.choice(tr.n, size=bs, p=pw))
                y = torch.from_numpy(ytr[ix]).long()
                with torch.no_grad():
                    h = model.embed(*tr.batch(ix))
                l = F.cross_entropy(model.grade(h), y)
                opt2.zero_grad(); l.backward(); opt2.step()
            _, gv, _ = run_eval(model, va)
            f1 = f1_score(yva, gv.argmax(1), labels=present, average='macro')
            if f1 > best:
                best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        for p_ in model.parameters():
            p_.requires_grad = True
    return model, best
