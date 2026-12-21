#!/bin/bash
cd "$(dirname "$0")"
for m in masked greyworld grey; do for sp in maize rice; do
  python ctrl_prepare.py extract $sp $m && python ctrl_prepare.py merge $sp $m
done; done
echo CTRL_DONE
for bb in convnext resnet50_a1 resnet50_tv dinov2 swin_s convnext_s; do python extract2.py tiny $bb raw; done
python extract2.py tiny swin lowres
echo ALLDONE
