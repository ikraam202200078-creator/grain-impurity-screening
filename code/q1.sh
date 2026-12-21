#!/bin/bash
# stage 1: main full-scale runs (capture-day split), controls, official split. Sequential (4-core laptop).
cd "$(dirname "$0")"
oth() { [ $1 = rice ] && echo maize || echo rice; }
for sp in rice maize; do
  python run2.py --dataset full --species $sp --other $(oth $sp) --backbones swin --split csplit --in-ram
done
for sp in rice maize; do
  python run2.py --dataset full --species $sp --other $(oth $sp) --backbones convnext --split csplit --in-ram
  python run2.py --dataset full --species $sp --other $(oth $sp) --backbones convnext swin --split csplit --in-ram
done
for m in masked greyworld grey; do for sp in maize rice; do
  [ -f ../features/${sp}_full_swin_${m}_add_idx.npy ] || python ctrl_prepare.py extract $sp $m
  [ -f ../features/colour_${sp}_full_${m}_c_idx.npy ] || python ctrl_prepare.py merge $sp $m
done; done
for sp in rice maize; do
  python run2.py --dataset full --species $sp --other $(oth $sp) --backbones swin --split csplit --mode raw \
     --train-subset ../data/ctrl_train_$sp.npy --name full_${sp}_swin_csplit_raw_ctrl --in-ram
  for m in masked greyworld grey; do
    python run2.py --dataset full --species $sp --other $(oth $sp) --backbones swin --split csplit --mode $m \
       --feat-suffix _c --train-subset ../data/ctrl_train_$sp.npy --name full_${sp}_swin_csplit_${m}_ctrl --in-ram
  done
done
for sp in rice maize; do
  python run2.py --dataset full --species $sp --other $(oth $sp) --backbones swin --split osplit --in-ram
done
echo Q1DONE
