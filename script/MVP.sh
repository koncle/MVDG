#!/bin/bash

python main.py \
  --data-root='/data/DataSets/' \
  --dataset='PACS' \
  --save-path='output/mvrml_PACS_res18' \
  --do-train=False \
  --gpu=0 \
  \
  --MVP \
  --MVP-bs 32 \
  --batch-size=32 \
  --model='erm' \
  \
  --eval='camvp' \
  --exp-num -2 \
  --start-time=0 \
  --times=3
