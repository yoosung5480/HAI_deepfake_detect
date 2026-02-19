sudo docker run --rm --gpus '"device=0"' \
  -e CUDA_VISIBLE_DEVICES=0 \
  -v "$(pwd)/submissions:/app/submissions" \
  hai_submission \
  python inference.py models/best/checkpoints/best.pt