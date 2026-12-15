#!/bin/bash
cd "$(dirname "$0")"
until [ -f ../features/rice_full_convnext_raw.done ]; do sleep 30; done
for job in "tiny swin raw" "tiny convnext raw" "tiny swin masked" "tiny swin greyworld"; do
  set -- $job
  [ -f ../features/${1}_${2}_${3}.done ] || python extract.py $1 $2 $3
done
