# downsample_ff_youtube.py
import os
from pathlib import Path

BASE_DIR = Path("/SSD4/home/yoosung/HAI/config/datasets/FF_youtube")
SPLITS = ["train", "val", "test"]
TYPES = ["DF", "F2F", "FaceSwap", "FaceShifter", "NT"]

RATIO = 0.5  # 절반만 사용

for split in SPLITS:
    for t in TYPES:
        src = BASE_DIR / split / f"{t}.txt"
        dst = BASE_DIR / split / f"{t}_half.txt"

        if not src.exists():
            print(f"Skip: {src}")
            continue

        lines = src.read_text().splitlines()
        n = len(lines)
        k = int(n * RATIO)

        # 인덱스 균등 샘플링
        stride = n / k
        selected = [lines[int(i * stride)] for i in range(k)]

        dst.write_text("\n".join(selected) + "\n")
        print(f"[{split}/{t}] {n} -> {k}")
