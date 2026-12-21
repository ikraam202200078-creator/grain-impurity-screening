"""Parameters and multiply-accumulate operations (MACs) of every frozen backbone at 224 x 224, counted with
torch.utils.flop_counter on the timm models (FLOPs / 2 = MACs). Writes results/backbone_cost.json."""
import os, json, torch, timm
from torch.utils.flop_counter import FlopCounterMode
from c2 import RES

NAMES = {'swin': 'swin_tiny_patch4_window7_224.ms_in1k', 'convnext': 'convnext_tiny.fb_in1k',
         'swin_s': 'swin_small_patch4_window7_224.ms_in1k', 'convnext_s': 'convnext_small.fb_in1k',
         'resnet50_a1': 'resnet50.a1_in1k', 'resnet50_tv': 'resnet50.tv_in1k',
         'dinov2': 'vit_small_patch14_dinov2.lvd142m'}
out = {}
for k, n in NAMES.items():
    kw = dict(img_size=224) if k == 'dinov2' else {}
    m = timm.create_model(n, pretrained=False, num_classes=0, **kw).eval()
    x = torch.zeros(1, 3, 224, 224)
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        m(x)
    out[k] = dict(model=n, params_M=sum(p.numel() for p in m.parameters()) / 1e6, gmacs=fc.get_total_flops() / 2e9)
    print(f"{k:12s} {out[k]['params_M']:6.1f} M  {out[k]['gmacs']:5.2f} GMACs")
out['convnext+swin'] = dict(model='convnext+swin', params_M=out['convnext']['params_M'] + out['swin']['params_M'],
                            gmacs=out['convnext']['gmacs'] + out['swin']['gmacs'])
json.dump(out, open(os.path.join(RES, 'backbone_cost.json'), 'w'), indent=1)
