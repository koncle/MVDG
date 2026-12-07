#!/bin/bash

python main.py \
  --data-root='/data/DataSets/' \
  --dataset='PACS' \
  --save-path='output/mvrml_PACS_res18' \
  --gpu=0 \
  --do-train=True \
  \
  --model='erm' \
  --backbone='resnet18' \
  --batch-size=64 \
  --workers=8 \
  --lr=0.05 \
  --momentum=0 \
  --nesterov=False \
  --num-epoch=30 \
  \
  --trajectory=3 \
  --length=3 \
  \
  --exp-num -2 \
  --start-time=0 \
  --times=5 \
  --train='mvrml_content' \
  --eval='mvrml_content' \
  --loader='meta'

