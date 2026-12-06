#!/bin/bash

set -e
set -x

seeds=(10235 31451 45935 10935 17057)

for i in {0..4}; do
    CUDA_VISIBLE_DEVICES=0 python train_open.py \
        --dataset_name 'ads' \
        --data 'Data/ADS-B_IQ_4800.mat' \
        --batch_size 128 \
        --grad_from_block 11 \
        --epochs 200 \
        --num_workers 8 \
        --sup_weight 0.35 \
        --weight_decay 5e-5 \
        --transform 'signal' \
        --lr 0.03 \
        --eval_funcs 'v2' \
        --warmup_teacher_temp 0.07 \
        --teacher_temp 0.04 \
        --warmup_teacher_temp_epochs 30 \
        --memax_weight 1.5 \
        --prop_train_labels 0.5 \
        --exp_name "ads_20_50_${i}" \
        --seed "${seeds[$i]}" \
        --multi_domain_h5_path 'Data/know/know_ADS-B_IQ_4800.mat'
done
