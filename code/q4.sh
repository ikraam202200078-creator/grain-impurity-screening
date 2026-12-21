#!/bin/bash
# Four-cereal experiments on GrainSet-tiny: official split (4 backbones) and head ablation (capture-day split).
cd "$(dirname "$0")"
others() { for s in wheat maize sorghum rice; do [ $s != $1 ] && echo -n "$s "; done; }
python sharp.py tiny
for sp in wheat maize sorghum rice; do
  T="--dataset tiny --species $sp --other $(others $sp) --epochs 20 --warmup 2 --seeds 0 1 2 3 4 --in-ram"
  for bb in swin convnext resnet50_a1 dinov2; do
    python run2.py $T --split tsplit --backbones $bb
  done
  for v in linear s4 nocbam; do
    python run2.py $T --split csplit --backbones swin --variant $v --name tiny_${sp}_swin_csplit_raw_cb_$v
  done
  python run2.py $T --split csplit --backbones swin --lam-imp 0 --name tiny_${sp}_swin_csplit_raw_cb_lam0
done
echo Q4DONE
