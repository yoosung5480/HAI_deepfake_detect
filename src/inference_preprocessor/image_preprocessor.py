'''
------------------------------------------------------
Paths
    test_data/config/test_config.txt
    test_data/config/submisson_info.txt
    test_data/datasets/test/preprocessed_test     
------------------------------------------------------

image_preprocessor는 아래 3가지만 책임진다.

파일 경로를 받아 이미지를 연다

모델을 써서 얼굴 전처리를 수행한다

모든 정보를 담은 PreprocessedFrameData를 반환한다


## image_preprocessor.py
원본이미지를 입력받아서, 전처리를 한다.
1. 키포인트 감지해서 core key point 뽑아낸다.
2. 얼굴을 정렬하고, crop한다. box크기 대비 1.3배로 crop하고, 256x256 크기로 crop한다.
3. 분류 모델을 활용해서 얼굴인지 아닌지 판단한다! 
    얼굴 맞을때 : 전처리된 이미지 그대로 반환 (0)
    얼굴 없을때 : 원본이미지 그대로 반환 (1)
    -> [얼굴유무 분류결과, core key point, 파일이름] 반환 (PreprocessedFrameData 리스트 객체)
4. 해당 파일 이름은 원본 파일 그대로, test_data/config/submisson_info.txt 저장, 0 or 1 반환 결과 저장, test_data/config/submisson_info.txt 에는 "{파일이름}.png"로 이미지는 test_data/datasets/test/preprocessed_test 디렉토리에 저장, 파일 경로는 test_data/datasets/test/preprocessed_test/{파일이름}.png 에 저장

'''
import os
import csv
from dataclasses import dataclass
from typing import Optional, Tuple, List

import cv2
import numpy as np
import imageio.v3 as iio

from src.instances.preprocessed import PreprocessedFrameData
from src.utils.my_utils import _append_submission_info, _append_test_config


def align_face(
    img: np.ndarray,
    landmarks: np.ndarray,
    target_size: Tuple[int, int] = (256, 256),
    scale: float = 1.3,
) -> np.ndarray:
    """
    Aligns a face based on 5-point facial landmarks (eyes, nose, mouth corners).

    Args:
        img: Input image containing the face
        landmarks: 5-point facial landmarks array with shape (5, 2)
        target_size: Desired output size as (width, height) tuple
        scale: Scaling factor to control how much context around the face to include
        stabilize_features: Whether to use standard reference points for consistent alignment
        return_transform: Whether to return the transformation matrix
        mask: Resize mask the same way as img

    Returns:
        Aligned face image with specified target_size
        Optionally returns the transformation matrix if return_transform=True
    """
    dst = np.array(
        [
            [0.34, 0.46],
            [0.66, 0.46],
            [0.50, 0.64],
            [0.37, 0.82],
            [0.63, 0.82],
        ],
        dtype=np.float32,
    )

    dst[:, 0] *= target_size[0]
    dst[:, 1] *= target_size[1]

    margin_rate = scale - 1.0
    x_margin = target_size[0] * margin_rate / 2
    y_margin = target_size[1] * margin_rate / 2

    dst[:, 0] += x_margin
    dst[:, 1] += y_margin

    dst[:, 0] *= target_size[0] / (target_size[0] + 2 * x_margin)
    dst[:, 1] *= target_size[1] / (target_size[1] + 2 * y_margin)

    src = landmarks.astype(np.float32)

    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    aligned = cv2.warpAffine(img, M, target_size, flags=cv2.INTER_LINEAR)

    return aligned


# ============================================================
# Core Preprocessing Function
# ============================================================
def preprocess_image(
    image: np.ndarray,
    filename: str,
    filepath: str,
    face_detector,
    face_classifier=None,
    target_size: Tuple[int, int] = (256, 256),
    scale: float = 1.3,
) -> PreprocessedFrameData:
    """
    image: BGR np.ndarray (HWC)
    filename: 원본 파일명
    filepath: 원본 경로
    """

    # --------------------------------------------------------
    # 1. Face Detection (원본 이미지 기준)
    # --------------------------------------------------------
    try:
        boxes, landmarks = face_detector.detect(image)
    except Exception:
        boxes, landmarks = [], []

    if len(boxes) == 0:
        # 얼굴 검출 실패 → resize fallback
        resized = cv2.resize(image, target_size)
        return PreprocessedFrameData(
            filename=filename,
            filepath=filepath,
            has_face=1,
            area=0.0,
            image=resized,
        )

    # --------------------------------------------------------
    # 2. Largest Face Selection
    # --------------------------------------------------------
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    idx = int(np.argmax(areas))
    selected_area = float(areas[idx])
    selected_landmarks = landmarks[idx]

    # --------------------------------------------------------
    # 3. Align & Crop (핵심 전처리 결과)
    # --------------------------------------------------------
    try:
        processed = align_face(
            image,
            selected_landmarks,
            target_size=target_size,
            scale=scale,
        )
    except Exception:
        # align 실패 → fallback
        processed = cv2.resize(image, target_size)
        return PreprocessedFrameData(
            filename=filename,
            filepath=filepath,
            has_face=1,
            area=0.0,
            image=processed,
        )

    # --------------------------------------------------------
    # 4. Face Classification (전처리 결과 기준)
    # --------------------------------------------------------
    has_face = 0
    if face_classifier is not None:
        try:
            has_face = 0 if face_classifier(processed) else 1
        except Exception:
            has_face = 0  # 보수적으로 얼굴로 간주

    # --------------------------------------------------------
    # 5. 얼굴 아님 판정 시 area 무효화
    # --------------------------------------------------------
    if has_face == 1:
        selected_area = 0.0

    return PreprocessedFrameData(
        filename=filename,
        filepath=filepath,
        has_face=has_face,
        area=selected_area,
        image=processed,
    )
