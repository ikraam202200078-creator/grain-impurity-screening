"""Colour descriptors (Table S10): kernel pixels = max(R,G,B) > 20.
  hsv  : 128-bin joint HSV histogram of kernel pixels (8 H x 4 S x 4 V), square-root normalised
  rgb  : 48-bin RGB histogram of the whole image incl. background (16 per channel), square-root normalised
  mom  : mean and SD of R,G,B,H,S,V of kernel pixels (12-d)
usage: python colour.py <manifest> [mode raw|greyworld|masked]
"""
import os, sys
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from common import DATA, FEAT, read_manifest, load_image

name = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else 'raw'
rows = read_manifest(name)


def desc(r):
    p = os.path.join(DATA, r['path'])
    if mode == 'raw':
        img = Image.open(p).convert('RGB')
    else:  # same pre-processing as the feature extractor, without resizing artefacts in colour
        img = load_image(p, mode, os.path.join(DATA, r['mask']), size=224)
    a = np.asarray(img)
    hsv = np.asarray(img.convert('HSV'))
    k = a.max(2) > 20
    if k.sum() < 10:
        k = np.ones_like(k)
    h, s, v = hsv[..., 0][k], hsv[..., 1][k], hsv[..., 2][k]
    hh = np.histogramdd(np.stack([h // 32, s // 64, v // 64], 1), bins=(8, 4, 4), range=((0, 8), (0, 4), (0, 4)))[0].ravel()
    hh = np.sqrt(hh / hh.sum())
    rgb = np.concatenate([np.histogram(a[..., c], bins=16, range=(0, 256))[0] for c in range(3)]).astype(float)
    rgb = np.sqrt(rgb / rgb.sum() * 3)
    px = np.concatenate([a[k], hsv[k]], 1).astype(float)
    mom = np.concatenate([px.mean(0), px.std(0)])
    return hh, rgb, mom


with ThreadPoolExecutor(6) as ex:
    out = list(ex.map(desc, rows, chunksize=64))
for j, nm in enumerate(('hsv', 'rgb', 'mom')):
    np.save(os.path.join(FEAT, f'colour_{name}_{mode}_{nm}.npy'), np.stack([o[j] for o in out]).astype(np.float32))
print('done', name, mode, len(rows))
