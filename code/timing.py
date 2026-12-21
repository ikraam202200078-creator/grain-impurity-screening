"""B17: time the complete recommended pipeline on this laptop CPU, per kernel crop:
PNG decoding + padding/resizing + normalisation -> frozen Swin-T (stages 1-4) -> head (grade + impurity logit)
-> five Deep SVDD gates -> decision. Kernel detection and cropping are not included (no detector is part of
GrainSet). Uses a trained seed-0 model of the capture-day split. Writes results/timing.json."""
import os, time, json, platform, glob
import numpy as np, torch, timm
from c2 import RES, IMG, read_manifest, common
from heads2 import Head2
from heads import svdd_scorer

torch.set_num_threads(4)
cpu = os.popen('powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name"').read().strip()
st = torch.load(os.path.join(RES, 'full_rice_swin_csplit_raw_cb', 'seed0.pt'), weights_only=False)
head = Head2(st['dims']); head.load_state_dict(st['head']); head.eval()
gates = [svdd_scorer(g) for g in st['gates']]
bb = timm.create_model('swin_tiny_patch4_window7_224.ms_in1k', pretrained=True, features_only=True, out_indices=(1, 2, 3)).eval()
rows = read_manifest('rice_full'); rng = np.random.default_rng(0)
paths = [os.path.join(IMG, rows[i]['path']) for i in rng.choice(len(rows), 320, replace=False)]


def run(batch):
    t = {'load': 0, 'backbone': 0, 'head_gates': 0}; n = 0
    for i in range(0, len(paths), batch):
        t0 = time.perf_counter()
        x = torch.from_numpy(np.stack([common.to_tensor_array(common.load_image(p, 'raw')) for p in paths[i:i + batch]]))
        t1 = time.perf_counter()
        with torch.inference_mode():
            f = [z.permute(0, 3, 1, 2) for z in bb(x)]
            t2 = time.perf_counter()
            h, g, imp = head(f[0].mean((2, 3)), f[1].mean((2, 3)), f[2])
            sc = np.mean([gt(h.numpy()) for gt in gates], 0)
        t3 = time.perf_counter()
        t['load'] += t1 - t0; t['backbone'] += t2 - t1; t['head_gates'] += t3 - t2; n += len(x)
    return {k: 1000 * v / n for k, v in t.items()} | {'total_ms': 1000 * sum(t.values()) / n, 'kernels_per_s': n / sum(t.values())}


run(32)  # warm-up
out = dict(cpu=cpu, threads=4, torch=torch.__version__, timm=timm.__version__, python=platform.python_version(),
           batch1=run(1), batch32=run(32))
out['min_per_1500'] = 1500 / out['batch32']['kernels_per_s'] / 60
json.dump(out, open(os.path.join(RES, 'timing.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
