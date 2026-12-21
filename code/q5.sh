#!/bin/bash
# Repeated GrainSet-tiny capture-day splits (Swin-T and DINOv2, all four cereals) and the 16-epoch check on the
# complete rice and maize subsets (identical initialisation to the published 8-epoch runs).
cd "$(dirname "$0")"
others() { for s in wheat maize sorghum rice; do [ $s != $1 ] && echo -n "$s "; done; }
for k in 1 2; do for sp in wheat maize sorghum rice; do for bb in swin dinov2; do
  python run2.py --dataset tiny --species $sp --other $(others $sp) --backbones $bb --split csplit_r$k \
     --epochs 20 --warmup 2 --seeds 0 1 2 3 4 --in-ram
done; done; done
oth() { [ $1 = rice ] && echo maize || echo rice; }
for sp in maize rice; do
  python run2.py --dataset full --species $sp --other $(oth $sp) --backbones swin --split csplit --in-ram \
     --epochs 16 --name full_${sp}_swin_csplit_raw_cb_e16
done
echo Q5DONE
