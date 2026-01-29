#!/bin/bash

# 사용법 체크
if [ $# -ne 2 ]; then
    echo "Usage: $0 <image_dir> <output_txt>"
    exit 1
fi

IMAGE_DIR="$1"
OUTPUT_TXT="$2"

# image_dir 존재 확인
if [ ! -d "$IMAGE_DIR" ]; then
    echo "Error: directory does not exist -> $IMAGE_DIR"
    exit 1
fi

# 출력 디렉토리 생성
mkdir -p "$(dirname "$OUTPUT_TXT")"

# png 절대경로 수집
find "$IMAGE_DIR" -type f -name "*.png" -print0 \
  | xargs -0 realpath \
  | sort \
  > "$OUTPUT_TXT"

echo "Saved $(wc -l < "$OUTPUT_TXT") image paths to $OUTPUT_TXT"

# bash create_config.sh /SSD4/home/yoosung/HAI/datasets/DF40/e4s /SSD4/home/yoosung/HAI/config/datasets/DF40/test/e4s.txt