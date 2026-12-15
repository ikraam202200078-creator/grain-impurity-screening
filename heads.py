"""Trainable heads on frozen features (re-implementation of Tables S2/S10) and the Deep SVDD gate."""
import math, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score


class ChannelAtt(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, max(c // r, 4)), nn.ReLU(), nn.Linear(max(c // r, 4), c))

    def forward(self, v):  # v: B x C (pooled)
        return v * torch.sigmoid(self.mlp(v))


class CBAM(nn.Module):
    def __init__(self, c, r=16, k=7):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c))
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2)

    def forward(self, z):
        a = self.mlp(z.mean((2, 3))) + self.mlp(z.amax((2, 3)))
        z = z * torch.sigmoid(a)[:, :, None, None]
        s = torch.cat([z.mean(1, keepdim=True), z.amax(1, keepdim=True)], 1)
        return z * torch.sigmoid(self.conv(s))


class Head(nn.Module):
    """n_streams = 1 (single backbone) or 2 (CBAM hybrid of ConvNeXt-T and Swin-T)."""

    def __init__(self, n_streams=1, D=384, K=8, p=0.2):
        super().__init__()
        self.p4 = nn.Conv2d(768 * n_streams, D, 1)
        self.gn = nn.GroupNorm(1, D)
        self.cbam = CBAM(D)
        self.p2 = nn.Linear(192 * n_streams, 192); self.a2 = ChannelAtt(192)
        self.p3 = nn.Linear(384 * n_streams, 384); self.a3 = ChannelAtt(384)
        self.fc = nn.Sequential(nn.Linear(192 + 384 + D, D), nn.GELU(), nn.Dropout(p))
        self.grade = nn.Linear(D, K)
        self.imp = nn.Linear(D, 1)

    def embed(self, s2, s3, s4):
        z = self.cbam(self.gn(self.p4(s4))).mean((2, 3))
        return self.fc(torch.cat([self.a2(self.p2(s2)), self.a3(self.p3(s3)), z], 1))

    def forward(self, s2, s3, s4):
        h = self.embed(s2, s3, s4)
        return h, self.grade(h), self.imp(h).squeeze(1)


def cb_weights(counts, beta=0.9999):
    counts = np.maximum(np.asarray(counts, float), 1)
    w = (1 - beta) / (1 - beta ** counts)
    return torch.tensor(w / w.sum() * len(counts), dtype=torch.float32)


class FeatSet:
    """Features of one or two backbones for a subset of manifest rows. s2/s3 are held in RAM;
    the stage-4 maps are kept in RAM when in_ram=True, otherwise read lazily from the memmaps."""

    def __init__(self, streams, rows_idx, in_ram=False):
        self.streams, self.n = streams, len(rows_idx)
        self.pos = [s['pos'][rows_idx] for s in streams]
        assert all((p >= 0).all() for p in self.pos), 'missing features for some rows'
        self.s2 = np.concatenate([np.asarray(s['s2'][p]) for s, p in zip(streams, self.pos)], 1)
        self.s3 = np.concatenate([np.asarray(s['s3'][p]) for s, p in zip(streams, self.pos)], 1)
        self.s4 = None
        if in_ram:
            self.s4 = np.empty((self.n, 768 * len(streams), 7, 7), np.float16)
            for k, (s, p) in enumerate(zip(streams, self.pos)):
                o = np.argsort(p)
                for c in range(0, self.n, 2048):
                    sel = o[c:c + 2048]
                    self.s4[sel, 768 * k:768 * (k + 1)] = s['s4'][p[sel]]

    def batch(self, ix):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.float32))
        if self.s4 is not None:
            s4 = self.s4[ix]
        else:
            s4 = np.concatenate([s['s4'][p[ix]] for s, p in zip(self.streams, self.pos)], 1)
        return t(self.s2[ix]), t(self.s3[ix]), t(s4)


class RowReader:
    """Reads rows of a 2-D+ .npy file with ordinary buffered file reads (no memory mapping), so
    the data never accumulates in the process working set; indexing with an int array returns a copy."""

    def __init__(self, path):
        with open(path, 'rb') as f:
            ver = np.lib.format.read_magic(f)
            rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = rd(f)
            self.offset = f.tell()
        self.path, self.shape, self.dtype = path, shape, np.dtype(dtype)
        self.row = int(np.prod(shape[1:])) * self.dtype.itemsize
        self.f = open(path, 'rb', buffering=0)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, ix):
        ix = np.atleast_1d(np.asarray(ix))
        out = np.empty((len(ix),) + tuple(self.shape[1:]), self.dtype)
        order = np.argsort(ix, kind='stable'); srt = ix[order]
        buf = out.reshape(len(ix), -1).view(np.uint8)
        i = 0
        while i < len(srt):  # read contiguous runs in one call
            j = i
            while j + 1 < len(srt) and srt[j + 1] == srt[j] + 1:
                j += 1
            self.f.seek(self.offset + int(srt[i]) * self.row)
            tmp = np.frombuffer(self.f.read((j - i + 1) * self.row), np.uint8).reshape(j - i + 1, self.row)
            buf[order[i:j + 1]] = tmp
            i = j + 1
        return out


def load_stream(tag, n_rows, feat_dir):
    idx = np.load(os.path.join(feat_dir, f'{tag}_idx.npy'))
    pos = np.full(n_rows, -1, np.int64); pos[idx] = np.arange(len(idx))
    return dict(s2=np.load(os.path.join(feat_dir, f'{tag}_s2.npy'), mmap_mode='r'),
                s3=np.load(os.path.join(feat_dir, f'{tag}_s3.npy'), mmap_mode='r'),
                s4=RowReader(os.path.join(feat_dir, f'{tag}_s4.npy')), pos=pos)


@torch.no_grad()
def run_eval(model, fs, bs=512):
    model.eval()
    H, L, I = [], [], []
    for i in range(0, fs.n, bs):
        h, g, imp = model(*fs.batch(np.arange(i, min(i + bs, fs.n))))
        H.append(h); L.append(g); I.append(imp)
    return torch.cat(H).numpy(), torch.cat(L).numpy(), torch.cat(I).numpy()


def train_head(tr, ytr, va, yva, n_streams, seed, epochs=8, bs=128, lr=1e-3, wd=0.05,
               loss='cb', lam_imp=0.5, warmup=1, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    K = 8
    model = Head(n_streams)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = math.ceil(tr.n / bs); total = epochs * steps; wsteps = warmup * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / wsteps if s < wsteps else
                                              0.5 * (1 + math.cos(math.pi * (s - wsteps) / max(1, total - wsteps))))
    w = cb_weights(np.bincount(ytr, minlength=K)) if loss == 'cb' else None
    present = sorted(set(yva.tolist()))
    best, best_state, rng = -1, None, np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr.n)
        for b in range(steps):
            ix = np.sort(perm[b * bs:(b + 1) * bs])
            y = torch.from_numpy(ytr[ix]).long()
            _, g, imp = model(*tr.batch(ix))
            l = F.cross_entropy(g, y, weight=w) + lam_imp * F.binary_cross_entropy_with_logits(imp, (y == 7).float())
            opt.zero_grad(); l.backward(); opt.step(); sched.step()
        _, gv, _ = run_eval(model, va)
        f1 = f1_score(yva, gv.argmax(1), labels=present, average='macro')
        log(f'  seed {seed} epoch {ep + 1}/{epochs} val Macro-F1 {100 * f1:.2f}')
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


class SVDD(nn.Module):
    def __init__(self, d=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256, bias=False), nn.LeakyReLU(), nn.Linear(256, 64, bias=False))

    def forward(self, x):
        return self.net(x)


def fit_svdd(h_train, seed, epochs=60, bs=128):
    torch.manual_seed(seed)
    net = SVDD(h_train.shape[1])
    X = torch.from_numpy(h_train).float()
    with torch.no_grad():
        c = net(X).mean(0)
        c[(c.abs() < 0.01) & (c < 0)] = -0.01; c[(c.abs() < 0.01) & (c >= 0)] = 0.01
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), bs):
            z = net(X[perm[i:i + bs]])
            l = ((z - c) ** 2).sum(1).mean()
            opt.zero_grad(); l.backward(); opt.step()
    net.eval()

    def score(h):
        with torch.no_grad():
            return ((net(torch.from_numpy(h).float()) - c) ** 2).sum(1).numpy()
    score.state = {'net': net.state_dict(), 'c': c}
    return score


def svdd_scorer(state, d=384):
    net = SVDD(d); net.load_state_dict(state['net']); net.eval(); c = state['c']

    def score(h):
        with torch.no_grad():
            return ((net(torch.from_numpy(h).float()) - c) ** 2).sum(1).numpy()
    return score
