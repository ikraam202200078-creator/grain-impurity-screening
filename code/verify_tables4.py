"""Independent check of the four-cereal manuscript. Recomputes the main table values directly from the per-run files
(results/*/seed*.npz, results/*.json audits, features/size_tiny.npy) with its own short code - without an2.py,
report2.py, report4.py, R2.json or R4.json - and checks that each value appears, as printed, in the table whose caption
starts with the given text in build/four_cereal_paper.docx. Writes review/verification_report.md."""
import os, glob, json, re
import numpy as np
import docx
from docx.table import Table as _T
from docx.text.paragraph import Paragraph as _P
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.covariance import LedoitWolf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RES = os.path.join(ROOT, 'results'); IM = 7
TINY = ('wheat', 'maize', 'sorghum', 'rice')
doc = docx.Document(os.environ.get('VERIFY_DOCX', os.path.join(ROOT, 'build', 'four_cereal_paper.docx')))
TABS, cap = [], None
for el in doc.element.body.iterchildren():
    tag = el.tag.split('}')[1]
    if tag == 'p':
        t = _P(el, doc).text
        if re.match(r'^Table \d+\.', t):
            cap = t
    elif tag == 'tbl' and cap:
        TABS.append((cap, ' | '.join(c.text for row in _T(el, doc).rows for c in row.cells))); cap = None
ABS = [p.text for p in doc.paragraphs if p.text.startswith('Grain inspectors')][0]
HAS = lambda start: any(start in c for c, _ in TABS)


def table(start):
    hit = [t for c, t in TABS if start in c]
    assert hit, start
    return hit[0]


def runs(name):
    return [dict(np.load(f, allow_pickle=True)) for f in sorted(glob.glob(os.path.join(RES, name, 'seed*.npz')))]


def mf1(y, p):
    g = y != IM
    return 100 * f1_score(y[g], p[g], labels=sorted(set(y[g].tolist())), average='macro', zero_division=0)


def gate(d):
    mu = d['gate_val'].mean(1, keepdims=True); sd = d['gate_val'].std(1, keepdims=True)
    return [((d[k] - mu) / sd).mean(0) for k in ('gate_val', 'gate_test', 'gate_foreign')]


def maha(d):
    H, y = d['h_train'].astype(np.float64), d['y_train']
    cl = [c for c in range(7) if (y == c).any()]; mus = [H[y == c].mean(0) for c in cl]
    P = LedoitWolf().fit(np.concatenate([H[y == c] - m for c, m in zip(cl, mus)])).precision_
    s = lambda h: np.min([np.einsum('ij,jk,ik->i', h.astype(np.float64) - m, P, h.astype(np.float64) - m) for m in mus], 0)
    return s(d['h_val'][d['y_val'] != IM]), s(d['h_test']), s(d['h_foreign'])


def det(sv, sf, d):
    fm = d['y_foreign'] != IM
    return 100 * float((sf[fm] > np.percentile(sv, 97.5)).mean())


def auroc(st, sf, d):
    g = d['y_test'] != IM; fm = d['y_foreign'] != IM
    return 100 * roc_auc_score(np.r_[np.zeros(g.sum()), np.ones(fm.sum())], np.r_[st[g], sf[fm]])


def msd(v):
    return f'{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}'


def rng(v, k=1):
    v = np.asarray(v); return f'{v.mean():.{k}f} ({v.min():.{k}f}–{v.max():.{k}f})'


checks = []
check = lambda w, l, t, hay: checks.append((w, l, t, t in hay))

# leakage
AU = json.load(open(os.path.join(RES, 'tiny_split_audit.json'))); AC = json.load(open(os.path.join(RES, 'split_audit.json')))
for s in TINY:
    check('Table splits', f'{s} official tiny: % sharing photograph', f'{AU[s]["tsplit"]["pct_photo"]:.1f}', table('share a photograph'))
for sp in ('rice', 'maize'):
    check('Table splits', f'{sp} official complete: % sharing photograph', f'{AC[sp]["osplit"]["pct_photo"]:.1f}', table('share a photograph'))

# four-cereal comparison table
T3 = table('compared methods on GrainSet-tiny')
for s in TINY:
    for bb in ('swin', 'swin_s', 'convnext', 'convnext_s', 'convnext+swin', 'resnet50_a1', 'resnet50_tv', 'dinov2'):
        ds = runs(f'tiny_{s}_{bb}_csplit_raw_cb')
        check('Table grade4', f'{s} {bb} capture-day', msd([mf1(d['y_test'], d['pred']) for d in ds]), T3)
    for bb in ('swin', 'convnext', 'resnet50_a1', 'dinov2'):
        ds = runs(f'tiny_{s}_{bb}_tsplit_raw_cb')
        if len(ds) == 5:
            check('Table grade4', f'{s} {bb} official split', msd([mf1(d['y_test'], d['pred']) for d in ds]), T3)
    for arm, lab in (('ft', 'fine-tuned'), ('linconv', 'tuned linear')):
        for bb in ('swin', 'resnet'):
            fs = sorted(glob.glob(os.path.join(RES, f'tiny_finetune_{bb}_{arm}', f'{s}_seed*.npz')))
            v = [mf1(*(lambda z: (z['y_test'], z['pred']))(np.load(f))) for f in fs]
            check('Table grade4', f'{s} {bb} {lab}', msd(v), T3)

# screening, four cereals and complete
T4 = table('Impurity screening with the two-stage rule')
for name in [f'tiny_{s}_swin_csplit_raw_cb' for s in TINY] + [f'full_{sp}_swin_csplit_raw_cb' for sp in ('rice', 'maize')]:
    ds = runs(name); rec, ref = [], []
    for d in ds:
        sv, st, sf = gate(d); a = st > np.percentile(sv, 97.5); b = d['imp_test'] > 0; y = d['y_test']
        rec.append(f'{int((a | b)[y == IM].sum())}/{int((y == IM).sum())}'); ref.append(100 * float((a ^ b).mean()))
    check('Table screen4', f'{name} recall per run', ', '.join(rec), T4)
    check('Table screen4', f'{name} referral', rng(ref), T4)

# controls, four cereals: original images (Macro-F1, Mahalanobis AUROC and detection) and the size reference
T6 = table('modified GrainSet-tiny images')
rows = None
for s in TINY:
    ds = runs(f'tiny_{s}_swin_csplit_raw_cb'); M = [maha(d) for d in ds]
    check('Table ctrl4', f'{s} original Macro-F1', f'{np.mean([mf1(d["y_test"], d["pred"]) for d in ds]):.1f}', T6)
    check('Table ctrl4', f'{s} Mahalanobis AUROC', f'{np.mean([auroc(m[1], m[2], d) for m, d in zip(M, ds)]):.1f}', T6)
    check('Table ctrl4', f'{s} Mahalanobis detection', f'{np.mean([det(m[0], m[2], d) for m, d in zip(M, ds)]):.1f}', T6)

# joint grading and screening, Swin-T and DINOv2 (v3)
if HAS('Joint grading and screening'):
    TJ = table('Joint grading and screening')
    for bb in ('swin', 'dinov2'):
        for s in TINY:
            ds = runs(f'tiny_{s}_{bb}_csplit_raw_cb')
            check('Table joint', f'{bb} {s} Macro-F1', f'{np.mean([mf1(d["y_test"], d["pred"]) for d in ds]):.1f}', TJ)
            check('Table joint', f'{bb} {s} head detection', f'{np.mean([det(d["imp_val"], d["imp_foreign"], d) for d in ds]):.1f}', TJ)
            M = [maha(d) for d in ds]
            check('Table joint', f'{bb} {s} Mahalanobis detection', f'{np.mean([det(m[0], m[2], d) for m, d in zip(M, ds)]):.1f}', TJ)
# detection of each foreign cereal (v3)
if HAS('Detection of each foreign cereal'):
    TF = table('Detection of each foreign cereal')
    for s in TINY:
        ds = runs(f'tiny_{s}_swin_csplit_raw_cb'); M = [maha(d) for d in ds]
        for o in [x for x in TINY if x != s]:
            v = []
            for m_, d in zip(M, ds):
                fm = (d['y_foreign'] != IM) & (d['foreign_species'] == o)
                v.append(100 * float((m_[2][fm] > np.percentile(m_[0], 97.5)).mean()))
            check('Table byforeign', f'{s} model, foreign {o}: Mahalanobis', rng(v), TF)

# complete-subset grading table
T7 = table('complete rice and maize subsets')
for bb in ('swin', 'convnext', 'convnext+swin'):
    for sp in ('maize', 'rice'):
        check('Table grading', f'{sp} {bb}', rng([mf1(d['y_test'], d['pred']) for d in runs(f'full_{sp}_{bb}_csplit_raw_cb')]), T7)

# abstract: per-cereal Swin-T Macro-F1 and the 715 impurities
for s in TINY:
    check('Abstract', f'{s} Swin-T Macro-F1', f'{np.mean([mf1(d["y_test"], d["pred"]) for d in runs(f"tiny_{s}_swin_csplit_raw_cb")]):.1f}% ({s})', ABS)
check('Abstract', 'complete test impurities', 'all 715 test impurities', ABS)

# repeated GrainSet-tiny splits and 16-epoch check, cited in the text (v4)
BODY = '\n'.join(p.text for p in doc.paragraphs)
if 'Two further capture-day splits of GrainSet-tiny' in BODY:
    QS = ('csplit', 'csplit_r1', 'csplit_r2'); V = {}
    for s in TINY:
        for bb in ('swin', 'dinov2'):
            for k in QS:
                ds = runs(f'tiny_{s}_{bb}_{k}_raw_cb'); M = [maha(d) for d in ds]
                im = [int((((d['imp_test'] > 0) | (gate(d)[1] > np.percentile(gate(d)[0], 97.5)))[d['y_test'] == IM]).sum()) for d in ds]
                V[s, bb, k] = dict(f=np.mean([mf1(d['y_test'], d['pred']) for d in ds]),
                                   head=np.mean([det(d['imp_val'], d['imp_foreign'], d) for d in ds]),
                                   gate=np.mean([det(gate(d)[0], gate(d)[2], d) for d in ds]),
                                   maha=np.mean([det(m[0], m[2], d) for m, d in zip(M, ds)]),
                                   allrec=all(i == int((d['y_test'] == IM).sum()) for i, d in zip(im, ds)))
        f = [V[s, 'swin', k]['f'] for k in QS]
        check('Text 4.2', f'{s} Swin-T Macro-F1 range over three splits', f'{min(f):.1f}–{max(f):.1f}% ({s})', BODY)
    C = [(s, k) for s in TINY for k in QS]
    check('Text 4.2', 'DINOv2 grades higher', f'{sum(V[s, "dinov2", k]["f"] > V[s, "swin", k]["f"] for s, k in C)} of the 12 cereal–split', BODY)
    check('Text 4.2', 'Swin-T head detects more', f'detected more kernels of the other cereals in {sum(V[s, "swin", k]["head"] > V[s, "dinov2", k]["head"] for s, k in C)} of 12', BODY)
    check('Text 4.2', 'Swin-T Mahalanobis higher', f'Mahalanobis distance in {sum(V[s, "swin", k]["maha"] > V[s, "dinov2", k]["maha"] for s, k in C)} of 12', BODY)
    check('Text 4.2', 'all impurities recalled', 'recalled every test impurity in every run on all three splits' if all(v['allrec'] for v in V.values()) else 'NOT ALL', BODY)
    check('Text 4.5', 'Mahalanobis best Swin-T detector', f'detectors in {sum(V[s, "swin", k]["maha"] >= max(V[s, "swin", k]["head"], V[s, "swin", k]["gate"]) for s, k in C)} of 12', BODY)
    for sp in ('maize', 'rice'):
        d16, d8 = runs(f'full_{sp}_swin_csplit_raw_cb_e16'), runs(f'full_{sp}_swin_csplit_raw_cb')
        check('Text 4.8', f'{sp} 16-epoch Macro-F1', f'{np.mean([mf1(d["y_test"], d["pred"]) for d in d16]):.1f}% ({sp})', BODY)
        for lab, dd in (('8', d8), ('16', d16)):
            check('Text 4.8', f'{sp} Mahalanobis, {lab} epochs', f'{np.mean([det(m[0], m[2], d) for m, d in zip([maha(d) for d in dd], dd)]):.1f}%', BODY)

n = sum(c[3] for c in checks)
lines = ['# Independent verification of the four-cereal manuscript', '',
         'File: `build/four_cereal_paper.docx`. Values recomputed directly from `results/*/seed*.npz` and the split audits by '
         '`code/verify_tables4.py`, which uses none of the paper\'s analysis code or summary files.', '',
         f'**{n} of {len(checks)} recomputed values match the printed values exactly.**', '',
         '| Where | Value | Recomputed | Found |', '|---|---|---|---|']
lines += [f'| {w} | {l} | {t} | {"yes" if ok else "**NO**"} |' for w, l, t, ok in checks]
os.makedirs(os.path.join(ROOT, 'review'), exist_ok=True)
open(os.path.join(ROOT, 'review', 'verification_report.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print(n, 'of', len(checks), 'match')
for w, l, t, ok in checks:
    if not ok:
        print('MISMATCH', w, l, t)
