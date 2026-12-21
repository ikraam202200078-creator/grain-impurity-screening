"""Frozen feature extraction for further backbones (same format as the first revision's extract.py:
pooled stage-2/3 vectors and the last-stage map, float16).

usage: python extract2.py <manifest> <backbone> [mode raw|lowres] [--species rice ...]
backbones: convnext | convnext_s | swin | swin_s | resnet50_a1 | resnet50_tv | dinov2
mode lowres: image padded to a square, reduced to 56 x 56 pixels and enlarged back to 224 x 224, so
that every kernel has the same effective resolution (control for image sharpness / enlargement).
"""
import os, sys, time, argparse
import numpy as np, torch, timm
from PIL import Image
from c2 import IMG, FEAT, read_manifest, common

ap = argparse.ArgumentParser()
ap.add_argument('manifest'); ap.add_argument('backbone'); ap.add_argument('mode', nargs='?', default='raw')
ap.add_argument('--bs', type=int, default=32); ap.add_argument('--threads', type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
NAMES = {'convnext': 'convnext_tiny.fb_in1k', 'convnext_s': 'convnext_small.fb_in1k',
         'swin': 'swin_tiny_patch4_window7_224.ms_in1k', 'swin_s': 'swin_small_patch4_window7_224.ms_in1k',
         'resnet50_a1': 'resnet50.a1_in1k', 'resnet50_tv': 'resnet50.tv_in1k',
         'dinov2': 'vit_small_patch14_dinov2.lvd142m'}
name = NAMES[a.backbone]
if a.backbone == 'dinov2':
    model = timm.create_model(name, pretrained=True, img_size=224).eval()
elif a.backbone.startswith('resnet'):
    model = timm.create_model(name, pretrained=True, features_only=True, out_indices=(2, 3, 4)).eval()
else:
    model = timm.create_model(name, pretrained=True, features_only=True, out_indices=(1, 2, 3)).eval()


def feats(x):
    if a.backbone == 'dinov2':  # blocks 4, 8 and 12 -> (B, 384, 16, 16)
        f = model.forward_intermediates(x, indices=[3, 7, 11], norm=True, output_fmt='NCHW', intermediates_only=True)
    else:
        f = list(model(x))
        if a.backbone.startswith('swin'):
            f = [t.permute(0, 3, 1, 2) for t in f]  # timm swin returns NHWC
    return f


rows = read_manifest(a.manifest)
idx = np.arange(len(rows))


def load(i):
    r = rows[i]
    p = os.path.join(IMG, r['path'])
    if a.mode == 'raw':
        img = common.load_image(p, 'raw')
    elif a.mode == 'lowres':
        img = common.load_image(p, 'raw').resize((56, 56), Image.BICUBIC).resize((224, 224), Image.BICUBIC)
    else:
        raise ValueError(a.mode)
    return common.to_tensor_array(img)


tag = f'{a.manifest}_{a.backbone}_{a.mode}'
with torch.inference_mode():
    f0 = feats(torch.from_numpy(np.stack([load(0)])))
shapes = {'s2': (len(idx), f0[0].shape[1]), 's3': (len(idx), f0[1].shape[1]), 's4': (len(idx),) + tuple(f0[2].shape[1:])}
print(tag, {k: v[1:] for k, v in shapes.items()}, flush=True)
out = {k: np.lib.format.open_memmap(os.path.join(FEAT, f'{tag}_{k}.npy'), 'w+', np.float16, s) for k, s in shapes.items()}
t0 = time.time()
with torch.inference_mode():
    for i in range(0, len(idx), a.bs):
        b = idx[i:i + a.bs]
        f = feats(torch.from_numpy(np.stack([load(j) for j in b])))
        out['s2'][i:i + len(b)] = f[0].mean((2, 3)).numpy()
        out['s3'][i:i + len(b)] = f[1].mean((2, 3)).numpy()
        out['s4'][i:i + len(b)] = f[2].numpy()
        if (i // a.bs) % 20 == 0:
            el = time.time() - t0
            print(f'{tag} {i + len(b)}/{len(idx)} {(i + len(b)) / el:.1f} img/s', flush=True)
for m in out.values():
    m.flush()
del out
np.save(os.path.join(FEAT, f'{tag}_idx.npy'), idx)
print('done', tag, f'{time.time() - t0:.0f}s', flush=True)
