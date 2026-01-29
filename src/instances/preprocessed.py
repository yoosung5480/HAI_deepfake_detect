# src/instances/preprocessed.py
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class PreprocessedFrameData:
    filename: str                    # 원본 파일명 (TEST_029.jpg / TEST_029.mp4)
    filepath: str                    # 원본 경로
    has_face: int                    # 0: 얼굴 있음, 1: 얼굴 없음
    area: float                      # bounding box의 면적
    image: np.ndarray                # 전처리된 이미지 (HWC, BGR)


@dataclass
class PreprocessedVideoData:
    filename: str                   # 원본 파일명 (TEST_029.mp4)
    filepath : str                  # 현재파일 경로
    frames : list[PreprocessedFrameData]    


