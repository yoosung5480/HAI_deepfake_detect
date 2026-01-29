"""
1. 프레임을 32개 단위로 분할한다. (파라미터화 해서 조정)
2. 분할된 이미지에 대해 각각 image_preprocessor 모듈 적용 결과를 반환한다.
3. image_preprocessor.3 메서드를 이용해서 단일 이미지 전처리 결과를 반환받는다.
4. 분할된 이미지 중에서, 사람얼굴이 맞는 프레임중, 가장 크기가 큰 이미지를 선택한다. 1개도 없다면 그냥 마지막 인덱스 결과 그대로 반환한다. 그 후 image_preprocessor.4 메서드 이용해서 저장.

"""
# src/inference_preprocessor/video_preprocessor.py
import os
from typing import List
import cv2
import numpy as np

from src.instances.preprocessed import (
    PreprocessedFrameData,
    PreprocessedVideoData,
)
from src.inference_preprocessor.image_preprocessor import preprocess_image


# ============================================================
# Frame Sampling
# ============================================================

def sample_frame_indices(total_frames: int, num_frames: int) -> List[int]:
    '''
    전체 프레임 수 total_frames 중에서
num_frames개를 “시간적으로 고르게” 뽑기
    '''
    if total_frames <= num_frames:
        return list(range(total_frames))
    return np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()


# ============================================================
# Video Loader (OpenCV only)
# ============================================================

def load_video_frames(video_path: str) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    return frames


# ============================================================
# Video Preprocessor
# ============================================================

def preprocess_video(
    video_path: str,
    face_detector,
    face_classifier=None,
    num_frames: int = 32,
    top_k: int = 5,
) -> PreprocessedVideoData:
    """
    video_path: 원본 mp4 경로

    반환:
        PreprocessedVideoData
        - 내부에 top-k PreprocessedFrameData 리스트 포함
    """

    filename = os.path.basename(video_path)

    # --------------------------------------------------------
    # Load Video
    # --------------------------------------------------------
    frames = load_video_frames(video_path)

    # 비디오 로드 실패 → 더미 1프레임 fallback
    if len(frames) == 0:
        dummy = np.zeros((256, 256, 3), dtype=np.uint8)
        frame_data = PreprocessedFrameData(
            filename=filename,
            filepath=video_path,
            has_face=1,
            area=0.0,
            image=dummy,
        )
        return PreprocessedVideoData(
            filename=filename,
            filepath=video_path,
            frames=[frame_data],
        )

    # --------------------------------------------------------
    # Frame Sampling
    # --------------------------------------------------------
    indices = sample_frame_indices(len(frames), num_frames)

    processed_frames: List[PreprocessedFrameData] = []

    # --------------------------------------------------------
    # Frame-level preprocessing
    # --------------------------------------------------------
    for idx in indices:
        frame = frames[idx]

        frame_data = preprocess_image(
            image=frame,                 # ⭐ 핵심
            filename=filename,
            filepath=video_path,
            face_detector=face_detector,
            face_classifier=face_classifier,
            target_size=(256, 256),
            scale=1.3,
        )

        processed_frames.append(frame_data)

    # --------------------------------------------------------
    # Face Area 기반 Top-K 선택
    # --------------------------------------------------------
    face_frames = [
        (i, f) for i, f in enumerate(processed_frames)
        if f.has_face == 0 and f.area > 0
    ]
    # 가장 큰 얼굴 프레임
    anchor_idx, anchor_frame = max(face_frames, key=lambda x: x[1].area)
    selected = [anchor_frame]
    selected_indices = [anchor_idx]

    # 원하는 최대 개수 (top_k를 "상한"으로만 사용)
    MAX_KEEP = top_k

    candidates = [
        (i, f) for i, f in face_frames
        if i != anchor_idx
    ]

    while candidates and len(selected) < MAX_KEEP:
        # 이미 선택된 프레임들과 가장 멀리 떨어진 후보 선택
        def min_dist_to_selected(idx):
            return min(abs(idx - sidx) for sidx in selected_indices)

        best_i, best_f = max(
            candidates,
            key=lambda x: min_dist_to_selected(x[0])
        )

        selected.append(best_f)
        selected_indices.append(best_i)

        candidates = [(i, f) for i, f in candidates if i != best_i]



    if not face_frames:
        # 얼굴 하나도 없을 때 → 마지막 프레임 fallback
        selected = [processed_frames[-1]]
        


    return PreprocessedVideoData(
        filename=filename,
        filepath=video_path,
        frames=selected,
    )