"""Background / colour controls on the capture-day split.
step 'plan'   : training subset = 6,000 class-stratified csplit-training images among those whose modified-image
                features were extracted in the first revision; all csplit validation and test images.
                Writes data/ctrl_{sp}.npy (rows of the control set) and data/ctrl_train_{sp}.npy.
step 'extract <sp> <mode>' : Swin-T features + colour descriptors of the control rows that lack them.
step 'merge <sp> <mode>'   : writes features/<sp>_full_swin_<mode>_c_* and colour_<sp>_full_<mode>_c_*.
"""
import os, sys, time
import numpy as np, torch, timm
from sklearn.model_selection import train_test_split
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from c2 import DATA, FEAT, OLD_FEAT, IMG, read_manifest, common

cmd = sys.argv[1]
MODES = ('masked', 'greyworld', 'grey')


def old_idx(sp):
    return np.load(os.path.join(OLD_FEAT, f'{sp}_full_swin_masked_sub_idx.npy'))


if cmd == 'plan':
    for sp in ('rice', 'maize'):
        rows = read_manifest(f'{sp}_full')
        y = np.array([int(r['label']) for r in rows]); s = np.array([r['csplit'] for r in rows])
        have = np.zeros(len(rows), bool); have[old_idx(sp)] = True
        for m in MODES:  # identical index sets in all modes
            assert (np.load(os.path.join(OLD_FEAT, f'{sp}_full_swin_{m}_sub_idx.npy')) == old_idx(sp)).all()
        cand = np.where((s == 'train') & have)[0]
        tr, _ = train_test_split(cand, train_size=6000, stratify=y[cand], random_state=0)
        ctrl = np.sort(np.concatenate([tr, np.where(s != 'train')[0]]))
        np.save(os.path.join(DATA, f'ctrl_{sp}.npy'), ctrl); np.save(os.path.join(DATA, f'ctrl_train_{sp}.npy'), np.sort(tr))
        miss = ctrl[~have[ctrl]]
        np.save(os.path.join(DATA, f'ctrl_missing_{sp}.npy'), miss)
        print(sp, 'control rows', len(ctrl), 'train', len(tr), np.bincount(y[tr], minlength=8), 'to extract', len(miss))
    sys.exit()

sp, mode = sys.argv[2], sys.argv[3]
rows = read_manifest(f'{sp}_full')


def img_of(i, size=224):
    r = rows[i]
    return common.load_image(os.path.join(IMG, r['path']), mode, os.path.join(IMG, r['mask']), size=size)


def colour_desc(img):  # identical to the first revision's colour.py / colour_subset.py
    a = np.asarray(img); hsv = np.asarray(img.convert('HSV')); k = a.max(2) > 20
    if k.sum() < 10:
        k = np.ones_like(k)
    h, s_, v = hsv[..., 0][k], hsv[..., 1][k], hsv[..., 2][k]
    hh = np.histogramdd(np.stack([h // 32, s_ // 64, v // 64], 1), bins=(8, 4, 4), range=((0, 8), (0, 4), (0, 4)))[0].ravel()
    rgb = np.concatenate([np.histogram(a[..., c], bins=16, range=(0, 256))[0] for c in range(3)]).astype(float)
    px = np.concatenate([a[k], hsv[k]], 1).astype(float)
    return np.sqrt(hh / hh.sum()), np.sqrt(rgb / rgb.sum() * 3), np.concatenate([px.mean(0), px.std(0)])


if cmd == 'extract':
    torch.set_num_threads(4)
    miss = np.load(os.path.join(DATA, f'ctrl_missing_{sp}.npy'))
    tag = f'{sp}_full_swin_{mode}_add'
    if os.path.exists(os.path.join(FEAT, f'{tag}_idx.npy')):
        print('exists', tag); sys.exit()
    model = timm.create_model('swin_tiny_patch4_window7_224.ms_in1k', pretrained=True, features_only=True,
                              out_indices=(1, 2, 3)).eval()
    N = len(miss)
    out = {'s2': np.empty((N, 192), np.float16), 's3': np.empty((N, 384), np.float16),
           's4': np.lib.format.open_memmap(os.path.join(FEAT, f'{tag}_s4.npy'), 'w+', np.float16, (N, 768, 7, 7))}
    col = []
    pool = ThreadPoolExecutor(2); t0 = time.time()

    def prep(b):
        ims = [img_of(i) for i in b]
        return np.stack([common.to_tensor_array(im) for im in ims]), [colour_desc(im) for im in ims]
    batches = [miss[i:i + 32] for i in range(0, N, 32)]
    futs = [pool.submit(prep, b) for b in batches[:2]]
    pos = 0
    with torch.inference_mode():
        for j in range(len(batches)):
            x, cd = futs[j].result(); futs[j] = None
            if j + 2 < len(batches):
                futs.append(pool.submit(prep, batches[j + 2]))
            f = [t.permute(0, 3, 1, 2) for t in model(torch.from_numpy(x))]
            n = len(x)
            out['s2'][pos:pos + n] = f[0].mean((2, 3)).numpy(); out['s3'][pos:pos + n] = f[1].mean((2, 3)).numpy()
            out['s4'][pos:pos + n] = f[2].numpy(); col += cd; pos += n
            if j % 20 == 0:
                print(f'{tag} {pos}/{N} {pos / (time.time() - t0):.1f} img/s', flush=True)
    out['s4'].flush()
    np.save(os.path.join(FEAT, f'{tag}_s2.npy'), out['s2']); np.save(os.path.join(FEAT, f'{tag}_s3.npy'), out['s3'])
    for j, nm in enumerate(('hsv', 'rgb', 'mom')):
        np.save(os.path.join(FEAT, f'colour_{sp}_full_{mode}_add_{nm}.npy'), np.stack([c[j] for c in col]).astype(np.float32))
    np.save(os.path.join(FEAT, f'{tag}_idx.npy'), miss)
    print('done', tag, f'{time.time() - t0:.0f}s', flush=True)

if cmd == 'merge':
    ctrl = np.load(os.path.join(DATA, f'ctrl_{sp}.npy'))
    oi = old_idx(sp); ai = np.load(os.path.join(FEAT, f'{sp}_full_swin_{mode}_add_idx.npy'))
    po = {r: k for k, r in enumerate(oi)}; pa = {r: k for k, r in enumerate(ai)}
    src = [('o', po[r]) if r in po else ('a', pa[r]) for r in ctrl]
    tag = f'{sp}_full_swin_{mode}_c'
    for k, shp in (('s2', (192,)), ('s3', (384,)), ('s4', (768, 7, 7))):
        O = np.load(os.path.join(OLD_FEAT, f'{sp}_full_swin_{mode}_sub_{k}.npy'), mmap_mode='r')
        A = np.load(os.path.join(FEAT, f'{sp}_full_swin_{mode}_add_{k}.npy'), mmap_mode='r')
        M = np.lib.format.open_memmap(os.path.join(FEAT, f'{tag}_{k}.npy'), 'w+', np.float16, (len(ctrl),) + shp)
        for c in range(0, len(ctrl), 1024):
            part = src[c:c + 1024]
            M[c:c + len(part)] = np.stack([O[p] if w == 'o' else A[p] for w, p in part])
        M.flush(); del M
    np.save(os.path.join(FEAT, f'{tag}_idx.npy'), ctrl)
    # colour descriptors on the modified images
    oc = np.load(os.path.join(OLD_FEAT, f'colour_{sp}_full_{mode}_sub_idx.npy')); poc = {r: k for k, r in enumerate(oc)}
    for nm in ('hsv', 'rgb', 'mom'):
        O = np.load(os.path.join(OLD_FEAT, f'colour_{sp}_full_{mode}_sub_{nm}.npy'))
        A = np.load(os.path.join(FEAT, f'colour_{sp}_full_{mode}_add_{nm}.npy'))
        np.save(os.path.join(FEAT, f'colour_{sp}_full_{mode}_c_{nm}.npy'),
                np.stack([O[poc[r]] if r in poc else A[pa[r]] for r in ctrl]))
    np.save(os.path.join(FEAT, f'colour_{sp}_full_{mode}_c_idx.npy'), ctrl)
    print('merged', tag, len(ctrl))
