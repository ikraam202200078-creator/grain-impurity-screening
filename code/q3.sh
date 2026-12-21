#!/bin/bash
# Head ablation (complete subsets, capture-day split, 3 seeds) and the 16-epoch check of the full head.
cd "$(dirname "$0")"
oth() { [ $1 = rice ] && echo maize || echo rice; }
for sp in maize rice; do
  B="--dataset full --species $sp --other $(oth $sp) --backbones swin --split csplit --in-ram"
  for v in linear s4 nocbam; do
    python run2.py $B --variant $v --name full_${sp}_swin_csplit_raw_cb_$v
  done
  python run2.py $B --lam-imp 0 --name full_${sp}_swin_csplit_raw_cb_lam0
  python run2.py $B --epochs 16 --name full_${sp}_swin_csplit_raw_cb_e16
done
echo Q3DONE
