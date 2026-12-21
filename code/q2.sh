#!/bin/bash
# stage 2: GrainSet-tiny (capture-day split): extra backbones, screening, controls, losses, fine-tuning; full-scale CE loss
cd "$(dirname "$0")"
for bb in convnext resnet50_a1 resnet50_tv dinov2 swin_s convnext_s; do
  [ -f ../features/tiny_${bb}_raw_idx.npy ] || python extract2.py tiny $bb raw
done
[ -f ../features/tiny_swin_lowres_idx.npy ] || python extract2.py tiny swin lowres
others() { for s in wheat maize sorghum rice; do [ $s != $1 ] && echo -n "$s "; done; }
T="--dataset tiny --split csplit --epochs 20 --warmup 2 --seeds 0 1 2 3 4 --in-ram"
for sp in wheat maize sorghum rice; do
  for bbs in "swin" "convnext" "convnext swin" "resnet50_a1" "resnet50_tv" "dinov2" "swin_s" "convnext_s"; do
    python run2.py $T --species $sp --other $(others $sp) --backbones $bbs
  done
  for m in masked greyworld lowres; do
    python run2.py $T --species $sp --other $(others $sp) --backbones swin --mode $m
  done
  for l in ce focal ldam la cbcrt; do
    python run2.py $T --species $sp --backbones swin --loss $l
  done
done
python finetune2.py swin ft; python finetune2.py resnet ft
python finetune2.py swin linconv; python finetune2.py resnet linconv
for sp in rice maize; do
  o=$([ $sp = rice ] && echo maize || echo rice)
  python run2.py --dataset full --species $sp --other $o --backbones swin --split csplit --loss ce --in-ram
done
python split_repeats.py
for k in 1 2; do for sp in rice maize; do
  o=$([ $sp = rice ] && echo maize || echo rice)
  python run2.py --dataset full --species $sp --other $o --backbones swin --split csplit_r$k --in-ram
done; done
[ -f ../features/size_maize_full.npy ] || python sharp.py
python timing.py
echo Q2DONE
