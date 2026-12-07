#!/bin/bash


CUDA_VISIBLE_DEVICES=0,2,3 python main.py \
  --data-root='/data/DataSets/' \
  --dataset='PACS' \
  --save-path='MVRML_Final/baseline_PACS_progressive_[0.13-0.06]' \
  --gpu=0 \
  --do-train=True \
  --length=3 \
  \
  --model='erm' \
  --batch-size=64 \
  --workers=5 \
  --lr=1e-3 \
  --backbone='resnet50' \
  --meta-lr=0.05 \
  \
  --exp-num -2 \
  --start-time=0 \
  --times=3 \
  --train='mvrml_dist_metatest' \
  --eval='deepall' \
  --loader='meta' \
  --distributed

