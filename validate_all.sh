#!/bin/bash

CFG_PATH="/SSD1/yoosung/HAI/runs/PE_L_STEP1_20260115_235722/config.yaml"
VAL_DIR="/SSD1/yoosung/HAI/vals"
BATCH_SIZE=512
NUM_WORKERS=8

CKPTS=(
  "/SSD1/yoosung/HAI/runs/PE_L_STEP1_20260115_235722/PE_L_STEP1_epoch_10.pt"
  "/SSD1/yoosung/HAI/runs/PE_L_STEP1_20260115_235722/PE_L_STEP1_epoch_20.pt"
  "/SSD1/yoosung/HAI/runs/PE_L_STEP1_20260115_235722/PE_L_STEP1_epoch_30.pt"
  "/SSD1/yoosung/HAI/runs/PE_L_STEP1_20260115_235722/PE_L_STEP1_epoch_40.pt"
)

GPUS=(0 1 2 3)

for i in ${!CKPTS[@]}; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} \
  python src/pipelines/validate.py \
    --batch-size $BATCH_SIZE \
    --cfg-save-path $CFG_PATH \
    --pt-save-path ${CKPTS[$i]} \
    --val-save-dir $VAL_DIR \
    --num-workers $NUM_WORKERS \
    --device cuda:0 \
    > $VAL_DIR/val_epoch_$((i+1)).log 2>&1 &
done

wait
echo "All validations finished."
