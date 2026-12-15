#!/bin/bash
cd "$(dirname "$0")"
F=../features; D=../data
ex() { [ -f $F/$1_$2_$3$4.done ] || python extract.py $1 $2 $3 ${5:+--subset $5}; }
until [ -f $F/rice_full_convnext_raw.done ]; do sleep 30; done
until [ "$(stat -c %s $D/downloads/maize.zip)" -ge 6042360954 ]; do sleep 30; done
if [ ! -f $D/manifest_maize_full.csv ]; then
  python -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $D/downloads/maize.zip $D
  cp $D/downloads/maize.xml $D/maize/
  python prepare_full.py maize
fi
ex maize_full swin raw; ex maize_full convnext raw
echo MAIZE_RAW_DONE
for sp in rice maize; do [ -f $D/subset_${sp}_full.npy ] || python make_subset.py $sp; done
for m in masked greyworld; do for sp in rice maize; do ex ${sp}_full swin $m _sub $D/subset_${sp}_full.npy; done; done
echo CONTROL_FULL_DONE
[ -f $F/tiny_resnet_stage3.npy.done ] || python finetune.py cache resnet
[ -f $F/tiny_swin_stage3.npy.done ] || python finetune.py cache swin
echo FT_CACHE_DONE
ex tiny swin raw; ex tiny swin masked; ex tiny swin greyworld
echo QUEUE_DONE
