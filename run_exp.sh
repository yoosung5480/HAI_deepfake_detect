#!/bin/bash
set -e

# ----------------------------------------
# 공통 환경 설정
# ----------------------------------------
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TORCH_DISTRIBUTED_DEBUG=DETAIL

LOG_DIR=logs
mkdir -p ${LOG_DIR}

# ----------------------------------------
# 실험 1: step1_case1_linear
# ----------------------------------------
echo "[RUN] step1_case1_linear"
torchrun --nproc_per_node=4 train.py --exp step1_case1_linear \
    > ${LOG_DIR}/step1_case1_linear.log 2>&1 &

PID1=$!

# ----------------------------------------
# 실험 2: step1_case2_linear2
# ----------------------------------------
echo "[RUN] step1_case2_linear2"
torchrun --nproc_per_node=4 train.py --exp step1_case2_linear2 \
    > ${LOG_DIR}/step1_case2_linear2.log 2>&1 &

PID2=$!

# ----------------------------------------
# 종료 대기
# ----------------------------------------
echo "[INFO] Waiting for experiments to finish..."
wait ${PID1}
wait ${PID2}

echo "[DONE] All experiments finished."
