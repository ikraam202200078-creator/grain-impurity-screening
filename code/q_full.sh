#!/bin/bash
# main full-scale runs on the capture-day split, then the official split, then CE loss (supplement)
cd "$(dirname "$0")"
for sp in rice maize; do
  o=$([ $sp = rice ] && echo maize || echo rice)
  python run2.py --dataset full --species $sp --other $o --backbones swin --split csplit
  python run2.py --dataset full --species $sp --other $o --backbones convnext --split csplit
  python run2.py --dataset full --species $sp --other $o --backbones convnext swin --split csplit
done
for sp in rice maize; do
  o=$([ $sp = rice ] && echo maize || echo rice)
  python run2.py --dataset full --species $sp --other $o --backbones swin --split osplit
done
for sp in rice maize; do
  o=$([ $sp = rice ] && echo maize || echo rice)
  python run2.py --dataset full --species $sp --other $o --backbones swin --split csplit --loss ce
done
echo ALLDONE
