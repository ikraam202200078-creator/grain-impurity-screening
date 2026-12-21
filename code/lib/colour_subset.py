"""Colour descriptors for the control subsets only (training subset + all validation and test images),
computed on the transformed images: python colour_subset.py <species> <mode>"""
import os, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from common import DATA, FEAT, read_manifest, load_image
sp, mode = sys.argv[1], sys.argv[2]
rows = read_manifest(f'{sp}_full'); idx = np.load(os.path.join(DATA, f'subset_{sp}_full.npy'))
def desc(i):
    r = rows[i]
    img = load_image(os.path.join(DATA, r['path']), mode, os.path.join(DATA, r['mask']), size=224) if mode != 'raw' \
        else Image.open(os.path.join(DATA, r['path'])).convert('RGB')
    a = np.asarray(img); hsv = np.asarray(img.convert('HSV')); k = a.max(2) > 20
    if k.sum() < 10: k = np.ones_like(k)
    h, s, v = hsv[..., 0][k], hsv[..., 1][k], hsv[..., 2][k]
    hh = np.histogramdd(np.stack([h // 32, s // 64, v // 64], 1), bins=(8, 4, 4), range=((0, 8), (0, 4), (0, 4)))[0].ravel()
    rgb = np.concatenate([np.histogram(a[..., c], bins=16, range=(0, 256))[0] for c in range(3)]).astype(float)
    px = np.concatenate([a[k], hsv[k]], 1).astype(float)
    return np.sqrt(hh / hh.sum()), np.sqrt(rgb / rgb.sum() * 3), np.concatenate([px.mean(0), px.std(0)])
with ThreadPoolExecutor(2) as ex:
    out = list(ex.map(desc, idx, chunksize=64))
for j, nm in enumerate(('hsv', 'rgb', 'mom')):
    np.save(os.path.join(FEAT, f'colour_{sp}_full_{mode}_sub_{nm}.npy'), np.stack([o[j] for o in out]).astype(np.float32))
np.save(os.path.join(FEAT, f'colour_{sp}_full_{mode}_sub_idx.npy'), idx)
print('done', sp, mode, len(idx))
