"""Extract frozen stage-2/3 pooled features and the stage-4 map (float16) once per image.

Memory-safe and resumable: features are written into .npy memmaps that are flushed to disk after every
chunk, and the number of completed images is recorded in <tag>.progress, so an interrupted run resumes.

usage: python extract.py <manifest_name> <backbone: swin|convnext> [mode: raw|masked|greyworld] [--subset file]
"""
import os, sys, time, argparse, gc
import numpy as np, torch, timm
from concurrent.futures import ThreadPoolExecutor
from common import DATA, FEAT, read_manifest, load_image, to_tensor_array

ap = argparse.ArgumentParser()
ap.add_argument('manifest'); ap.add_argument('backbone'); ap.add_argument('mode', nargs='?', default='raw')
ap.add_argument('--subset', default=None, help='npy file with manifest row indices to extract')
ap.add_argument('--bs', type=int, default=32); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--threads', type=int, default=4); ap.add_argument('--chunk', type=int, default=1024)
a = ap.parse_args()
torch.set_num_threads(a.threads)
NAMES = {'swin': 'swin_tiny_patch4_window7_224.ms_in1k', 'convnext': 'convnext_tiny.fb_in1k'}
model = timm.create_model(NAMES[a.backbone], pretrained=True, features_only=True, out_indices=(1, 2, 3)).eval()

rows = read_manifest(a.manifest)
idx = np.load(a.subset) if a.subset else np.arange(len(rows))
if a.limit:
    idx = idx[:a.limit]
tag = f'{a.manifest}_{a.backbone}_{a.mode}' + ('_sub' if a.subset else '')
N = len(idx)
shapes = {'s2': (N, 192), 's3': (N, 384), 's4': (N, 768, 7, 7)}
path = {k: os.path.join(FEAT, f'{tag}_{k}.npy') for k in shapes}
prog_f = os.path.join(FEAT, f'{tag}.progress')
start = int(open(prog_f).read()) if os.path.exists(prog_f) else 0
if start == 0 or not all(os.path.exists(p) for p in path.values()):
    start = 0
    for k, p in path.items():
        m = np.lib.format.open_memmap(p, 'w+', np.float16, shapes[k]); del m
print(f'{tag}: {N} images, resuming at {start}', flush=True)


def load(i):
    r = rows[i]
    m = os.path.join(DATA, r['mask']) if r.get('mask') else None
    return to_tensor_array(load_image(os.path.join(DATA, r['path']), a.mode, m))


pool = ThreadPoolExecutor(2)
t0 = time.time(); done = 0
with torch.inference_mode():
    for c0 in range(start, N, a.chunk):
        c1 = min(c0 + a.chunk, N)
        out = {k: np.empty((c1 - c0,) + shapes[k][1:], np.float16) for k in shapes}
        batches = [idx[i:i + a.bs] for i in range(c0, c1, a.bs)]
        pos = 0
        def bounded(bs_list):  # prefetch at most two batches instead of a whole chunk
            futs = [pool.submit(lambda b: np.stack([load(i) for i in b]), bb) for bb in bs_list[:2]]
            for j in range(len(bs_list)):
                x = futs[j].result(); futs[j] = None
                if j + 2 < len(bs_list):
                    futs.append(pool.submit(lambda b: np.stack([load(i) for i in b]), bs_list[j + 2]))
                yield x
        for x in bounded(batches):
            f = model(torch.from_numpy(x))
            f = [t if t.shape[1] in (192, 384, 768) else t.permute(0, 3, 1, 2) for t in f]  # swin returns NHWC
            n = x.shape[0]
            out['s2'][pos:pos + n] = f[0].mean((2, 3)).numpy()
            out['s3'][pos:pos + n] = f[1].mean((2, 3)).numpy()
            out['s4'][pos:pos + n] = f[2].numpy()
            pos += n
        for k in shapes:  # open, write, flush and close: no dirty pages accumulate in RAM
            m = np.load(path[k], mmap_mode='r+'); m[c0:c1] = out[k]; m.flush(); del m
        del out; gc.collect()
        with open(prog_f, 'w') as fh:
            fh.write(str(c1))
        done += c1 - c0
        el = time.time() - t0
        print(f'{tag} {c1}/{N} {done / el:.1f} img/s eta {(N - c1) / max(done / el, 1e-6) / 60:.0f} min', flush=True)
open(os.path.join(FEAT, f'{tag}.done'), 'w').write(str(N))
np.save(os.path.join(FEAT, f'{tag}_idx.npy'), idx)
print('done', tag, N, f'{time.time() - t0:.0f}s', flush=True)
