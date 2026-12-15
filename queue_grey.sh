#!/bin/bash
# Follow-up control (greyscale kernels), started after the main queue has finished.
cd "$(dirname "$0")"
F=../features; D=../data; R=../results
until grep -q QUEUE_DONE ../logs/queue_all.log; do sleep 60; done
step() { echo "[$(date +%H:%M)] $*"; }
for sp in rice maize; do
  [ -f $F/${sp}_full_swin_grey_sub.done ] || { step "extract $sp grey"; python extract.py ${sp}_full swin grey --subset $D/subset_${sp}_full.npy | grep -E "done|Error|resuming"; }
done
for sp in rice maize; do
  o=$([ $sp = rice ] && echo maize || echo rice)
  step "train $sp grey"; python run_exp.py --species $sp --other $o --arch swin --mode grey --train-subset $D/subset_${sp}_full.npy | grep -E "^seed|==|finished|Error|Traceback"
done
for sp in rice maize; do [ -f $F/colour_${sp}_full_grey_sub_mom.npy ] || python colour_subset.py $sp grey; done
python colour_control.py > $R/colour_control.txt 2>&1
python revision_summary.py > $R/summary_final.txt 2>&1
step GREY_DONE
