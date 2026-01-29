import os
import torch
import pandas as pd

from pathlib import Path
from PIL import Image
from typing import List
from tqdm import tqdm
from datetime import datetime

from GenD.src.hf.modeling_gend import GenD as GD


# =========================
# 설정
# =========================
# MODEL_ID = "yermandy/GenD_CLIP_L_14"
# MODEL_ID = "yermandy/GenD_DINOv3_L"
# MODEL_ID = "yermandy/GenD_PE_L"
MODEL_ID = "yermandy/GenD_PE_L"
LOCAL_MODEL_DIR = "./models/GenD_PE_L"

TEST_CONFIG_PATH = Path("/SSD3/yoosung/HAI/test_data/config/test_config.txt")
SUBMISSION_NAME_PATH = Path("/SSD3/yoosung/HAI/GenD/config/datasets/HAI/submisson_name.txt")

OUTPUT_DIR = Path("/SSD3/yoosung/HAI/submissions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")


# =========================
# 모델 로드
# =========================
if LOCAL_MODEL_DIR and os.path.exists(LOCAL_MODEL_DIR):
    print(f"[INFO] Loading model from local path: {LOCAL_MODEL_DIR}")
    model = GD.from_pretrained(LOCAL_MODEL_DIR)
else:
    print(f"[INFO] Downloading model: {MODEL_ID}")
    model = GD.from_pretrained(MODEL_ID, cache_dir="./models")

model.to(DEVICE)
model.eval()


# =========================
# 입력 파일 로드
# =========================
with open(TEST_CONFIG_PATH, "r") as f:
    test_image_paths = [line.strip() for line in f if line.strip()]

with open(SUBMISSION_NAME_PATH, "r") as f:
    submission_filenames = [line.strip() for line in f if line.strip()]

assert len(test_image_paths) == len(submission_filenames), \
    "test.txt 와 submisson_name.txt 의 길이가 다릅니다 (index 불일치)"

print(f"[INFO] #Test samples: {len(test_image_paths)}")


# =========================
# 배치 추론 함수
# =========================
def infer_batch(images: List[Image.Image]) -> List[float]:
    """
    PIL Image 리스트 → fake probability 리스트
    """
    with torch.inference_mode():
        batch = torch.stack([
            model.feature_extractor.preprocess(img)
            for img in images
        ])  # (B, 3, H, W) CPU

        batch = batch.to(DEVICE, non_blocking=True)

        logits = model(batch)                  # (B, 2)
        probs = torch.softmax(logits, dim=-1)  # (B, 2)

        fake_probs = probs[:, 1]               # 0 = Fake, 1
        return fake_probs.cpu().tolist()


# =========================
# 전체 추론 (index 기반)
# =========================
probs_all: List[float] = []

batch_images: List[Image.Image] = []

for img_path in tqdm(test_image_paths, desc="Inference"):
    try:
        img = Image.open(img_path).convert("RGB")
    except Exception:
        # 이미지 로드 실패 → fake 확률 0
        probs_all.append(0.0)
        continue

    batch_images.append(img)

    if len(batch_images) == BATCH_SIZE:
        probs = infer_batch(batch_images)
        probs_all.extend(probs)
        batch_images.clear()

# 잔여 배치
if batch_images:
    probs = infer_batch(batch_images)
    probs_all.extend(probs)

assert len(probs_all) == len(test_image_paths), \
    "추론 결과 개수와 test 이미지 개수가 다릅니다"


# =========================
# submission.csv 생성 (완전 신규)
# =========================
submission_df = pd.DataFrame({
    "filename": submission_filenames,
    "prob": probs_all
})

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out_csv = OUTPUT_DIR / f"submission_{timestamp}.csv"

submission_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
print(f"[DONE] Saved submission file: {out_csv}")


# CUDA_VISIBLE_DEVICES=2,3 python HAI_inference.py


# CUDA_VISIBLE_DEVICES=2 python HAI_inference.py
# MODEL_ID = "yermandy/GenD_CLIP_L_14"
# MODEL_ID = "yermandy/GenD_DINOv3_L"

'''
filename,prob
TEST_000.mp4,0
TEST_001.jpg,0
TEST_002.mp4,0
TEST_003.mp4,0
TEST_004.jpg,0
TEST_005.mp4,0
TEST_006.mp4,0
TEST_007.jpg,0
'''