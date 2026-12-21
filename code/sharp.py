"""B14: size and sharpness descriptors of every full-scale image, to test whether image size or sharpness alone
separates the cereals (small kernels are enlarged more when resized to 224 x 224 pixels).
Per image: log width, log height, log kernel area (GrainSet mask), variance of the Laplacian of the grey
kernel image at the original resolution and after the 224 x 224 resizing used by the backbones, and the mean
gradient magnitude after resizing. Writes features/size_<sp>_full.npy and features/size_tiny.npy."""
import os, sys
import numpy as np
from PIL import Image, ImageFilter
from c2 import IMG, FEAT, read_manifest, common

LAP = ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128)


def lapvar(g, m):
    a = np.asarray(g.filter(LAP), np.float32) - 128
    return float(a[m].var()) if m.sum() > 10 else float(a.var())


import sys as _s
for sp in (_s.argv[1:] or ['rice', 'maize']):
    name = 'tiny' if sp == 'tiny' else f'{sp}_full'
    rows = read_manifest(name); out = np.zeros((len(rows), 6), np.float32)
    for i, r in enumerate(rows):
        im = Image.open(os.path.join(IMG, r['path'])).convert('RGB'); w, h = im.size
        mk = Image.open(os.path.join(IMG, r['mask'])).convert('L')
        if mk.size != im.size:
            mk = mk.resize(im.size, Image.NEAREST)
        m = np.asarray(mk) > 127
        g = im.convert('L')
        small = common.pad_square_resize(im, 224).convert('L')
        ms = np.asarray(common.pad_square_resize(mk.convert('RGB'), 224).convert('L')) > 127
        gs = np.asarray(small, np.float32)
        gy, gx = np.gradient(gs)
        out[i] = [np.log(w), np.log(h), np.log(max(m.sum(), 1)), np.log1p(lapvar(g, m)), np.log1p(lapvar(small, ms)),
                  float(np.hypot(gx, gy)[ms].mean()) if ms.sum() > 10 else 0.0]
        if i % 5000 == 0:
            print(sp, i, out[i], flush=True)
    np.save(os.path.join(FEAT, f'size_{name}.npy'), out)
    print('done', sp, flush=True)
