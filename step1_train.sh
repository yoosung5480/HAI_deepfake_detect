sudo docker run --rm --gpus '"device=0,1,2,3"' \
  --shm-size=16g \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  hai_submission \
  bash -lc "torchrun --nproc_per_node=4 train.py --exp step1_G_linear2"