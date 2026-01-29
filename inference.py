'''
------------------------------------------------------
## 전체 프로젝트 개요
src/   
    - __init__.py
    - inference_preprocessor/
        - __init__.py
        - inference_preprocess.py   # 데이터셋 점검 및 전처리모듈 <-image_preprocessor, video_preprocessor 의존성 갖는다.
        - image_preprocessor.py
        - video_preprocessor.py    
    - utils/ 
        - __init__.py
        - my_paths.py
        - utlils.py                 
    - instances/
        - __init__.py
        - preprocessed.py


- test_data/
    - config/
        - test_config.txt
        - submisson_info.txt
    - datasets/
        test/
            preprocessed_test/
                - TEST_001.png
                ....
            raw_test/
                - TEST_000.mp4
                - TEST_001.jpg
                - TEST_002.mp4
                - TEST_003.mp4
                - TEST_004.jpg
                - TEST_005.mp4
                - TEST_006.mp4
                - TEST_007.jpg
                ...

------------------------------------------------------

------------------------------------------------------
## 그 외 디스크에 저장될 데이터
- 훈련시 반드시 필요한 파일들이다. 
- 아래는 데이터 형태에 대햇 설명

### test_config.txt
    설명 : preprocessed_test의 추론용 정제된 데이터셋 위치를 들고있는 파일, 모든 프레임의 정보를 들고있어야한다. 실질적인 딥러닝 모델을 위한 데이터셋 경로 모음집이다.
    PREPROCESSED_DIR/TEST_000/frame0.png
    PREPROCESSED_DIR/TEST_000/frame1.png
    PREPROCESSED_DIR/TEST_000/frame2.png
    PREPROCESSED_DIR/TEST_000/frame3.png
    PREPROCESSED_DIR/TEST_000/frame4.png
    PREPROCESSED_DIR/TEST_001.png
    PREPROCESSED_DIR/TEST_002/
    PREPROCESSED_DIR/TEST_000/frame0.png
    PREPROCESSED_DIR/TEST_000/frame1.png
    PREPROCESSED_DIR/TEST_000/frame2.png
    PREPROCESSED_DIR/TEST_000/frame3.png
    PREPROCESSED_DIR/TEST_000/frame4.png
    PREPROCESSED_DIR/TEST_003/
    PREPROCESSED_DIR/TEST_000/frame0.png
    PREPROCESSED_DIR/TEST_000/frame1.png
    PREPROCESSED_DIR/TEST_000/frame2.png
    PREPROCESSED_DIR/TEST_000/frame3.png
    PREPROCESSED_DIR/TEST_000/frame4.png
    PREPROCESSED_DIR/TEST_004.png
    PREPROCESSED_DIR/TEST_005/
    PREPROCESSED_DIR/TEST_000/frame0.png
    PREPROCESSED_DIR/TEST_000/frame1.png
    PREPROCESSED_DIR/TEST_000/frame2.png
    PREPROCESSED_DIR/TEST_000/frame3.png
    PREPROCESSED_DIR/TEST_000/frame4.png
    PREPROCESSED_DIR/TEST_006
    PREPROCESSED_DIR/TEST_000/frame0.png
    PREPROCESSED_DIR/TEST_000/frame1.png
    PREPROCESSED_DIR/TEST_000/frame2.png
    PREPROCESSED_DIR/TEST_000/frame3.png
    PREPROCESSED_DIR/TEST_000/frame4.png
    PREPROCESSED_DIR/TEST_007.png

### submisson_info.csv
설명 : 전처리된 데이터셋 별 얼굴 유무 및 가짜일 확률 저장, submisson.csv를 만들때 필요한 파일 -> 원래 확장자는 전처리하면서 소실됨으로, 이 데이터를 이용해서 submission.csv를 만들어야한다.
- 참고 : 모델의 출력값 real_p:0:진짜일 확률, fake_p:1:가짜일 확률
    filename,face, real_p, fake_p 
    PREPROCESSED_DIR/TEST_000/frame0.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame1.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame2.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame3.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame4.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_001.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_002/, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame0.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame1.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame2.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame3.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame4.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_003/, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame0.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame1.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame2.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame3.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame4.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_004.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_005/, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame0.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame1.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame2.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame3.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame4.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_006, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame0.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame1.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame2.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame3.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_000/frame4.png, 0, 0.892, 0.729
    PREPROCESSED_DIR/TEST_007.png, 0, 0.892, 0.729

### preprocessed_test
설명 : 전처리되서 얼굴만 뽑아놓고 회전도 돌려놓은 이미지 데이터셋. 실제 추론시 사용해야함
    - TEST_000/
        - frame0.png
        - frame1.png
        - frame2.png
        - frame3.png
        - frame4.png
    - TEST_001.png
    - TEST_002/
        - frame0.png
        - frame1.png
        - frame2.png
        - frame3.png
        - frame4.png
    - TEST_003/
        - frame0.png
        - frame1.png
        - frame2.png
        - frame3.png
        - frame4.png
    - TEST_004.png
    - TEST_005/
        - frame0.png
        - frame1.png
        - frame2.png
        - frame3.png
        - frame4.png
    - TEST_006
        - frame0.png
        - frame1.png
        - frame2.png
        - frame3.png
        - frame4.png
    - TEST_007.png

### raw_test
설명 : 전처리 안된, 대회에서 제공된 영상,이미지가 혼재한 데이터셋. 
    - TEST_000.mp4
    - TEST_001.jpg
    - TEST_002.mp4
    - TEST_003.mp4
    - TEST_004.jpg
    - TEST_005.mp4
    - TEST_006.mp4
    - TEST_007.jpg
------------------------------------------------------
# 추론 파이프라인

## submisson.csv 만들기

# inference_preprocess.py 모듈 파이프라인
# 전처리 데이터셋 및 config 파일 관리 
    답지 정보 :  RAW_TEST_DIR, PREPROCESSED_DIR
    RAW_TEST_DIR 내부에 있는 파일들은 다양한 확장자의 영상과, 이미지이다.
    PREPROCESSED_DIR 내부에 있는 파일들은 이미지와 디렉토리이다. 

    디렉토리 내부 이미지는 무시하고, PREPROCESSED_DIR의 1단계 직계 자식 파일들의 확장자를 제외한 이름들만 모은다.
    - 예시 : TEST_000, TEST_001 ... (원래는 TEST_000/, TEST_000.png...)

    RAW_TEST_DIR 내부에 있는 1단계 직계 자식 파일들의 확장자를 제외한 이름들과 원래 파일 경로 2개를 각각 저장한다.
    - raw_test_paths = 파일 경로 모음 예시 : RAW_TEST_DIR/TEST_000.mp4, ...
    - raw_test_names = 확장자 제외 이름 예시 : TEST_000, TEST_001 ... (원래는 TEST_000.mp4, TEST_000.jpg...)

    ## 로직
    두 디렉토리 내부에 있는 파일명들을 모두다 1:1대조한다.
    만약 raw_test_paths를 기준으로 파일명이 대조 안되는게 있다면? :
        1. PREPROCESSED_DIR, test_config.txt, submisson_info.csv 초기화
            - test_config.txt, submisson_info.csv 는 파일을 제거해버린다.
            - PREPROCESSED_DIR는 내부에 있는 파일을 모두다 제거해버린다.
        2. 원본 데이터셋 전처리 및 디스크 저장
            raw_test_paths에서 확장자가 이미지면 -> image_preprocess를 하고, PREPROCESSED_DIR에 raw_test_paths과 대응되는 raw_test_names 이름으로 이미지를 저장한다. 그리고 config_test.txt 업데이트
            raw_test_paths에서 확장자가 동영상이면 -> video_preprocess를 하고, PREPROCESSED_DIR에 대응되는 raw_test_paths과 raw_test_names이름으로 디렉토리 안에, 프레임 데이터들을 저장한다. 그리고 각각 프레임의 주소 config_test.txt 업데이트
    else:
        그냥 아무런 작동없이 통과 (이미 전처리 돼있다고 프린트문이라도 출력해주자.)



# inference.py 모듈 파이프라인
    1. 전처리 모듈 시작.
    2. 모든 이미지에 대해서 1차 inference 시작
    3. submisson_info.csv의 결과를 기반으로, 최종 inference 

## 데이터 로더
    입력 : test_config.txt 경로
    출력 : 데이터 로더

## 1차 inference
    입력 : 데이터 로더의 배치크기에 맞는 이미지 텐서들 (batch_size, w, h, c)
    출력 : 배치 크기에 맞는 각각의 [(real_p, fake_p), ... ] # len은 batch_size
    기능 : 프레임에 분류결과 적용후 submisson_info.csv 생성해서 저장

## 2차 infernce
    입력 : submisson_info.csv 경로
    출력 : submisson.csv
    기능 : 
        이미지 같은 경우는 그대로 raw_test에 똑같은 파일명으로 저장된 "확장자"로 변경해서 저장. 예를들어, TEST_001.png -> TEST_001.jpg (raw_test 확장자로), 그리고 fake_p를 그대로 prob 열에 대입
        비디오 같은 경우는 디렉토리로 나누서 프레임 정보를 모두다 가져온다.
            1.비디오는 내부적인 통계적인 처리를 해서 결과를 반환해야한다. 
                k개의 프레임중 real_p > fake_p 확률이 더 높은게 다수라면, fake_p의 lowest_k* 개를 평균내서 출력한다. 
                k개의 프레임중 real_p <= fake_p 확률이 더 높은게 다수라면, fake_p의 top_k* 개를 평균내서 출력한다. 
            2. 아래 형식으로 submisson 파일을 완성한다. 파일명은 {yyyymmss} 형태의 생성시간이다.
                    #### sample_submission.csv [제출양식]
                        filename: 평가 샘플 파일명
                        prob: 해당 파일이 fake일 확률(0~1)
                            값이 1에 가까울수록 fake, 0에 가까울수록 real (모델 출력의 두번째 값이다.)
                    TEST_000.mp4,0.8
                    TEST_001.jpg,0.8
                    TEST_002.mp4,0.8
                    TEST_003.mp4,0.8
                    TEST_004.jpg,0.8
                    TEST_005.mp4,0.8
                    TEST_006.mp4,0.8
                    TEST_007.jpg,0.8

    from GenD.src.retinaface import prepare_model



''' 
import os
import csv
import math
import torch
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from typing import List, Tuple, Dict, Iterator
from tqdm import tqdm
from datetime import datetime

from src.GenD.retinaface import prepare_model
from src.GenD.hf.modeling_gend import GenD as GD
from src.models.HAImodel import (
    load_hai_run_config,
    parse_hai_configs_from_yaml,
    build_hai_model_from_config,
)
from src.inference_preprocessor.inferecne_preprocess import run_inference_preprocess
from src.utils.my_paths import (
    RAW_TEST_DIR,
    PREPROCESSED_DIR,
    TEST_CONFIG_PATH,
    SUBMISSION_INFO_PATH,
)
from torchvision import transforms
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

HAI_TRANSFORM = transforms.Compose([
    transforms.Resize(
        (448, 448),
        interpolation=transforms.InterpolationMode.BICUBIC,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
    ),
])

# =========================
# Config
# =========================
# MODEL_ID = "yermandy/GenD_PE_L"
# LOCAL_MODEL_DIR = "./models/GenD_PE_L"
SUBMISSION_DIR = Path("./submissions")
BATCH_SIZE = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# video aggregation 정책용 (k* 비율)
K_STAR_RATIO = 0.4  # 0.3~0.5 사이 추천. 0.4로 둠.

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

hai_model_ckpt_path = "/SSD4/home/yoosung/HAI/runs/PE_G_NO_DFD_STEP2_linear2_20260129_014014/checkpoints/epoch_5.pt"  
cfg_save_path = "/SSD4/home/yoosung/HAI/runs/PE_G_NO_DFD_STEP2_linear2_20260129_014014/"


# case1. 코사인분류기 2층 mlp -> 0.868
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear2_20260120_202543/checkpoints/epoch_4.pt  
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear2_20260120_202543/

# case2. 코사인분류기 3층 mlp -> 0.840
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear3_20260120_202658/checkpoints/epoch_2.pt
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear3_20260120_202658/

# case3. 코사인분류기 3층 mlp 
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear3_20260120_202658/checkpoints/epoch_22.pt
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear2_20260120_202543/

# case4. 코사인분류기 2층 mlp
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear2_20260120_202543/checkpoints/epoch_12.pt  
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear2_20260120_202543/

# case5. 코사인분류기 2층 mlp
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear2_20260120_202543/checkpoints/epoch_16.pt  
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear2_20260120_202543/

# case6. 임베딩 + mlp1층
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_embed_mlp3_linear1_20260123_005133/checkpoints/epoch_20.pt -> 62%
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_embed_mlp3_linear1_20260123_005133/

# case7. 임베딩 + mlp2층
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_embed_mlp3_linear2_20260123_004834/checkpoints/epoch_20.pt  -> 60%
# /SSD4/home/yoosung/HAI/runs/PE_L_STEP1_embed_mlp3_linear2_20260123_004834/

# case8. G모델 step1 25에포크
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446/checkpoints/epoch_25.pt -> 0.8631350267
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446

# case9. G모델 step1 20에포크 (이미지크기 336으로 실수함, 448로 다시.)
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446/checkpoints/epoch_20.pt -> 0.922979798
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446/checkpoints/epoch_20.pt -> 0.8622623292
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446

# case10. G모델 step1 15에포크
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446/checkpoints/epoch_15.pt -> 0.8725675876	
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446

# case11. G모델 step1 10에포크
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446/checkpoints/epoch_10.pt -> 0.8718991384	
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446

# case12. G모델 step1 5에포크
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446/checkpoints/epoch_5.pt -> 0.8589757873
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP1_linear2_260123_20260125_142446


# case13. G모델 step2 3에포크 (이미지크기 336으로 실수함, 448로 다시.)
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/checkpoints/epoch_3.pt -> 0.8969102793 (336, 336)
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/checkpoints/epoch_3.pt -> 0.921865716 (448, 448)
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/

# case14. G모델 step2 2에포크
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/checkpoints/epoch_2.pt -> 0.9381870172 
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/


# case15. G모델 step2 5에포크
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/checkpoints/epoch_5.pt -> 0.910724896
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/

# case16. G모델 step2 2에포크 (pretrained 15epochs)
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260128_135515/checkpoints/epoch_2.pt -> 0.9385398099
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260128_135515/

# case17. G모델 step2 5에포크 (pretrained 15epochs)
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/checkpoints/epoch_4.pt -> 0.9130644682
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/

# case17. G모델 step2 5에포크 (pretrained 15epochs)
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/checkpoints/epoch_1.pt -> 0.9442401961
# /SSD4/home/yoosung/HAI/runs/PE_G_STEP2_linear2_20260127_205100/

# case19. G모델 step2 2에포크, DFD 데이터셋 제거
# /SSD4/home/yoosung/HAI/runs/PE_G_NO_DFD_STEP2_linear2_20260129_014014/checkpoints/epoch_2.pt
# /SSD4/home/yoosung/HAI/runs/PE_G_NO_DFD_STEP2_linear2_20260129_014014/

# case19. G모델 step2 2에포크, DFD 데이터셋 제거
# /SSD4/home/yoosung/HAI/runs/PE_G_NO_DFD_STEP2_linear2_20260129_014014/checkpoints/epoch_2.pt
# /SSD4/home/yoosung/HAI/runs/PE_G_NO_DFD_STEP2_linear2_20260129_014014/

# CUDA_VISIBLE_DEVICES=0 python inference.py
# =========================
# Utils: batch generator
# =========================
def iter_image_batches_from_config(
    config_path: str,
    batch_size: int,
) -> Iterator[Tuple[List[str], List[np.ndarray]]]:
    """
    test_config.txt 기반 배치 generator
    yield:
        batch_paths: List[str]
        batch_imgs : List[np.ndarray] (각각 HWC BGR)
    """
    with open(config_path, "r") as f:
        all_paths = [line.strip() for line in f if line.strip()]

    batch_paths: List[str] = []
    batch_imgs: List[np.ndarray] = []

    for p in all_paths:
        img = cv2.imread(p)
        if img is None:
            # 읽기 실패는 스킵 (파이프라인 중단 금지)
            continue

        batch_paths.append(p)
        batch_imgs.append(img)

        if len(batch_imgs) == batch_size:
            yield batch_paths, batch_imgs
            batch_paths, batch_imgs = [], []

    if batch_imgs:
        yield batch_paths, batch_imgs


def bgr_list_to_pil(images_bgr: List[np.ndarray]) -> List[Image.Image]:
    out = []
    for img in images_bgr:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        out.append(Image.fromarray(rgb))
    return out


# =========================
# Model inference (batch)
# =========================
# @torch.inference_mode()
# def infer_batch(model: GD, images_pil: List[Image.Image]) -> Tuple[List[float], List[float]]:
#     """
#     return:
#         real_ps: List[float]
#         fake_ps: List[float]
#     """
#     # (B, 3, H, W) CPU 텐서
#     batch = torch.stack([model.backbone.preprocess(img) for img in images_pil])

#     # GPU로 이동
#     batch = batch.to(DEVICE, non_blocking=True)

#     # forward
#     logits = model(batch)  # (B, 2)
#     probs = torch.softmax(logits, dim=-1)  # (B, 2)

#     real_ps = probs[:, 0].detach().cpu().tolist()
#     fake_ps = probs[:, 1].detach().cpu().tolist()
#     return real_ps, fake_ps

@torch.inference_mode()
def infer_batch(model, images_pil: List[Image.Image]) -> Tuple[List[float], List[float]]:
    batch = torch.stack([HAI_TRANSFORM(img) for img in images_pil])
    batch = batch.to(DEVICE, non_blocking=True)

    outputs = model(batch)
    logits = outputs.logits_labels
    probs = torch.softmax(logits, dim=-1)

    real_ps = probs[:, 0].detach().cpu().tolist()
    fake_ps = probs[:, 1].detach().cpu().tolist()
    return real_ps, fake_ps

# =========================
# submission_info.csv I/O
# =========================
def load_face_flags_from_existing_submission_info(submission_info_path: str) -> Dict[str, int]:
    """
    전처리 모듈이 먼저 작성한 submission_info.csv(혹은 txt)를 읽어서
    preprocessed_path -> face_flag(0/1) 매핑을 만든다.
    - 없거나 형식이 다르면 빈 dict 반환
    """
    p = Path(submission_info_path)
    if not p.exists():
        return {}

    # csv로 읽기 시도
    try:
        df = pd.read_csv(p)
        # 기대 컬럼: filename, face
        if "filename" in df.columns and "face" in df.columns:
            d = {}
            for _, row in df.iterrows():
                d[str(row["filename"])] = int(row["face"])
            return d
    except Exception:
        pass

    # 혹시 txt/다른 포맷이면 그냥 포기
    return {}


def write_submission_info_with_probs(
    submission_info_path: str,
    rows: List[Dict],
) -> None:
    """
    rows: [{"filename": <preprocessed_path>, "face": 0/1, "real_p": float, "fake_p": float}, ...]
    """
    df = pd.DataFrame(rows, columns=["filename", "face", "real_p", "fake_p"])
    df.to_csv(submission_info_path, index=False)


# =========================
# Grouping helpers
# =========================
def stem_from_preprocessed_path(pre_path: str) -> str:
    """
    PREPROCESSED_DIR/TEST_000/frame0.png  -> TEST_000
    PREPROCESSED_DIR/TEST_001.png        -> TEST_001
    """
    p = Path(pre_path)
    if p.parent.name.startswith("TEST_") and p.name.startswith("frame"):
        return p.parent.name
    return p.stem


def build_raw_name_map(raw_test_dir: str) -> Dict[str, str]:
    """
    RAW_TEST_DIR의 직계 파일들 기준으로:
        stem(TEST_000) -> 원본파일명(TEST_000.mp4 / TEST_001.jpg ...)
    """
    raw_dir = Path(raw_test_dir)
    m: Dict[str, str] = {}
    for f in raw_dir.iterdir():
        if not f.is_file():
            continue
        m[f.stem] = f.name
    return m


def is_video_filename(name: str) -> bool:
    return Path(name).suffix.lower() in VIDEO_EXTS


# =========================
# Video aggregation
# =========================
def aggregate_video_prob(fake_ps: List[float], real_ps: List[float], k_star_ratio: float = K_STAR_RATIO) -> float:
    """
    너가 정의한 정책 그대로:
    - real_p > fake_p 인 프레임이 다수면 -> fake_p의 low k* 평균
    - 아니면 -> fake_p의 top k* 평균
    """
    k = len(fake_ps)
    if k == 0:
        return 0.5

    # majority 판단
    real_win = sum(1 for rp, fp in zip(real_ps, fake_ps) if rp > fp)
    fake_win = k - real_win

    k_star = max(1, int(round(k * k_star_ratio)))           # 절대 0은 안생김 
    fake_sorted = sorted(fake_ps)

    if real_win > fake_win:
        # low k*
        return float(np.mean(fake_sorted[:k_star]))
    else:
        # top k*
        return float(np.mean(fake_sorted[-k_star:]))


# =========================
# Main pipeline
# =========================
def main():
    print("RAW_TEST_DIR:", RAW_TEST_DIR)
    print("PREPROCESSED_DIR:", PREPROCESSED_DIR)
    print("TEST_CONFIG_PATH:", TEST_CONFIG_PATH)
    print("SUBMISSION_INFO_PATH:", SUBMISSION_INFO_PATH)

    # GPU 최적화 약간
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # -------------------------
    # 1) 전처리
    # -------------------------
    retinaface_detector = prepare_model(det_thres=0.4)
    print("RetinaFace loaded")

    run_inference_preprocess(
        face_detector=retinaface_detector,
        face_classifier=None,
        num_frames=32,     # 제출 때 16으로 바꿔도 됨
        top_k=5,           # 너가 정책 바꿨으면 여기랑 preprocess 모듈 맞춰
        submission_info_path=SUBMISSION_INFO_PATH,
    )

    # 전처리 단계에서 작성된 face flag 로드 (없어도 됨)
    face_flag_map = load_face_flags_from_existing_submission_info(SUBMISSION_INFO_PATH)

    # -------------------------
    # 2) 모델 로드
    # -------------------------
    # if LOCAL_MODEL_DIR and os.path.exists(LOCAL_MODEL_DIR):
    #     print(f"[INFO] Loading model from local path: {LOCAL_MODEL_DIR}")
    #     model = GD.from_pretrained(LOCAL_MODEL_DIR)
    # else:
    #     print(f"[INFO] Downloading model: {MODEL_ID}")
    #     model = GD.from_pretrained(MODEL_ID, cache_dir="./models")
    # =========================
    # 2) 모델 로드 (HAI)
    # =========================
    ckpt_path = Path(hai_model_ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"HAI checkpoint not found: {ckpt_path}")

    # run_dir = .../runs/XXX/
    run_dir = ckpt_path.parent.parent
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not found: {cfg_path}")

    print(f"[INFO] Loading HAI model")
    print(f"  run_dir : {run_dir}")
    print(f"  ckpt    : {ckpt_path}")

    # 1) config.yaml 로드
    raw_cfg = load_hai_run_config(run_dir)
    model_cfg, train_policy, lora_cfg = parse_hai_configs_from_yaml(raw_cfg)
    model_cfg.hai_model_ckpt_path = None

    # (선택) inference에서는 LoRA / policy override 안 해도 됨
    # → 학습 당시 상태 그대로 쓰는 게 일반적으로 맞음

    # 2) 모델 구조 생성
    model = build_hai_model_from_config(
        model_cfg,
        train_policy=train_policy,
        lora_config=lora_cfg,
    )

    model.load(str(ckpt_path), strict=True)

    # 4) device / eval
    model.to(DEVICE)
    model.eval()

    model.to(DEVICE)
    model.eval()

    # -------------------------
    # 3) 1차 inference: test_config 기반 프레임 단위 확률 산출
    #    -> SUBMISSION_INFO_PATH를 (filename, face, real_p, fake_p)로 "완성"
    # -------------------------
    inference_rows: List[Dict] = []

    # 전체 개수 대충 tqdm용으로 계산
    with open(TEST_CONFIG_PATH, "r") as f:
        total_paths = sum(1 for line in f if line.strip())

    pbar = tqdm(total=total_paths, desc="1st inference (frames)")

    for batch_paths, batch_imgs_bgr in iter_image_batches_from_config(TEST_CONFIG_PATH, BATCH_SIZE):
        images_pil = bgr_list_to_pil(batch_imgs_bgr)

        real_ps, fake_ps = infer_batch(model, images_pil)

        for p, rp, fp in zip(batch_paths, real_ps, fake_ps):
            face = int(face_flag_map.get(p, 0))  # 없으면 0으로
            inference_rows.append(
                {
                    "filename": p,   # preprocessed path
                    "face": face,
                    "real_p": float(rp),
                    "fake_p": float(fp),
                }
            )

        pbar.update(len(batch_paths))

    pbar.close()

    write_submission_info_with_probs(SUBMISSION_INFO_PATH, inference_rows)
    print(f"[INFO] Wrote submission info with probs: {SUBMISSION_INFO_PATH}")

    # -------------------------
    # 4) 2차 inference: submission_info.csv 기반으로 원본 단위(mp4/jpg)로 집계
    # -------------------------
    df = pd.read_csv(SUBMISSION_INFO_PATH)
    # grouping key = TEST_XXX
    df["stem"] = df["filename"].apply(stem_from_preprocessed_path)

    raw_name_map = build_raw_name_map(RAW_TEST_DIR)

    submission_rows = []
    for stem, g in df.groupby("stem"):
        raw_name = raw_name_map.get(stem, None)
        if raw_name is None:
            # 원본에 없는 stem이면 스킵 (정합성 깨진 케이스)
            continue

        fake_ps = g["fake_p"].astype(float).tolist()
        real_ps = g["real_p"].astype(float).tolist()

        if is_video_filename(raw_name):
            prob = aggregate_video_prob(fake_ps, real_ps, k_star_ratio=K_STAR_RATIO)
        else:
            # 이미지: 보통 1개. 혹시 여러개면 평균
            prob = float(np.mean(fake_ps)) if len(fake_ps) else 0.5

        submission_rows.append({"filename": raw_name, "prob": prob})

    # 정렬 (파일명 기준)
    submission_df = pd.DataFrame(submission_rows).sort_values("filename").reset_index(drop=True)

    ts = datetime.now().strftime("%Y%m%d%H%M%S")
    out_name = f"{ts}.csv"
    out_path = SUBMISSION_DIR / out_name  # 대충 test_data 상위로
    # 위 라인이 애매하면 그냥 현재 디렉토리에 저장하게 바꿔도 됨.
    # out_path = Path(out_name)

    submission_df.to_csv(out_path, index=False)
    print(f"[INFO] Saved submission: {out_path}")
    print(submission_df.head(10))


if __name__ == "__main__":
    main()


