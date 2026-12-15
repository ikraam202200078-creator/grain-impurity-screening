#!/bin/bash
# Runs every revision experiment strictly one job at a time. Each step is skipped if already complete,
# so the script can simply be restarted after an interruption.
cd "$(dirname "$0")"
F=../features; D=../data; R=../results
step() { echo "[$(date +%H:%M)] $*"; }
ex() { [ -f $F/$1_$2_$3$4.done ] || { step "extract $1 $2 $3$4"; python extract.py $1 $2 $3 ${5:+--subset $5} | grep -E "img/s|done|Error|resuming" ; }; }
run() { step "train $*"; python run_exp.py "$@" | grep -E "^seed|==|finished|Error|Traceback"; }

# 1. complete the maize download (resumable)
for i in 1 2 3 4 5 6 7 8 9 10; do
  s=$(stat -c %s $D/downloads/maize.zip); [ "$s" -ge 6042360954 ] && break
  step "resume maize download at $s bytes"
  curl -sL -C - --retry 5 -o $D/downloads/maize.zip https://ndownloader.figshare.com/files/40737164
done
# 2. raw features, rice
ex rice_full swin raw; ex rice_full convnext raw
# 3. maize data, manifest and raw features
if [ ! -f $D/manifest_maize_full.csv ]; then
  step "unzip maize"
  python -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $D/downloads/maize.zip $D
  cp $D/downloads/maize.xml $D/maize/
  python prepare_full.py maize
fi
ex maize_full swin raw; ex maize_full convnext raw
[ -f $F/colour_maize_full_raw_mom.npy ] || { step "colour maize"; python colour.py maize_full raw; }
# 4. E1, E2, E5: grouped and random splits, three seeds, five gates each
for sp in rice maize; do
  o=$([ $sp = rice ] && echo maize || echo rice)
  for arch in swin hybrid convnext; do run --species $sp --other $o --arch $arch --split split; done
  for arch in swin hybrid; do run --species $sp --other $o --arch $arch --split rsplit; done
done
python revision_summary.py > $R/summary_after_E1.txt 2>&1
# 5. E4: background-masked and colour-normalised controls at full scale (Swin-T)
for sp in rice maize; do [ -f $D/subset_${sp}_full.npy ] || python make_subset.py $sp; done
for m in masked greyworld; do for sp in rice maize; do ex ${sp}_full swin $m _sub $D/subset_${sp}_full.npy; done; done
for sp in rice maize; do
  o=$([ $sp = rice ] && echo maize || echo rice)
  for m in raw masked greyworld; do run --species $sp --other $o --arch swin --mode $m --train-subset $D/subset_${sp}_full.npy; done
done
# 6. E6: last-stage fine-tuning on GrainSet-tiny
for bb in resnet swin; do
  [ -f $F/tiny_${bb}_stage3.npy.done ] || { step "cache stage3 $bb"; python finetune.py cache $bb | tail -1; }
  for arm in frozen ft; do step "finetune $bb $arm"; python finetune.py train $bb $arm | grep -E "Macro|Error|Traceback"; done
done
# 7. E4 on GrainSet-tiny (four species)
ex tiny swin raw; ex tiny swin masked; ex tiny swin greyworld
for c in greyworld masked; do [ -f $F/colour_tiny_${c}_mom.npy ] || python colour.py tiny $c; done
for m in raw masked greyworld; do
  for sp in wheat maize sorghum rice; do
    others=$(echo wheat maize sorghum rice | tr ' ' '\n' | grep -v "^$sp$" | tr '\n' ' ')
    run --dataset tiny --species $sp --other $others --arch swin --mode $m --epochs 20 --warmup 2
  done
done
python revision_summary.py > $R/summary_final.txt 2>&1
step QUEUE_DONE
