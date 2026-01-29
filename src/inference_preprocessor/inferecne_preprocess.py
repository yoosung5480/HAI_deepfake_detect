'''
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
'''


# src/inference_preprocessor/inference_preprocess.py

from __future__ import annotations

from tqdm import tqdm
import os
import shutil
from pathlib import Path
from typing import List, Tuple, Dict

import cv2
import numpy as np

from src.inference_preprocessor.image_preprocessor import preprocess_image
from src.inference_preprocessor.video_preprocessor import preprocess_video
from src.instances.preprocessed import PreprocessedFrameData, PreprocessedVideoData
from src.utils.my_paths import PREPROCESSED_DIR, TEST_CONFIG_PATH, RAW_TEST_DIR, BASE_TEST_DIR


# ============================================================
# Helpers: filesystem
# ============================================================

def _as_path(p) -> Path:
    return p if isinstance(p, Path) else Path(p)


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass


def _clear_dir(dir_path: Path) -> None:
    """
    디렉토리 내부를 싹 비움 (dir 자체는 유지)
    """
    dir_path.mkdir(parents=True, exist_ok=True)
    for child in dir_path.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except Exception:
                pass


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# Helpers: dataset scanning 정책
# ============================================================

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".bmp", ".webp"}
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}  # 필요하면 추가


def scan_raw_test(raw_dir: Path) -> Tuple[List[Path], List[str], Dict[str, str]]:
    """
    RAW_TEST_DIR 1단계 직계 자식만 스캔.

    반환:
      - raw_paths: [RAW_TEST_DIR/TEST_000.mp4, ...]
      - raw_names: ["TEST_000", ...]  (확장자 제거 stem)
      - name2ext: {"TEST_000": ".mp4", ...}  (2차 inference에서 확장자 복원용)
    """
    raw_paths: List[Path] = []
    raw_names: List[str] = []
    name2ext: Dict[str, str] = {}

    if not raw_dir.exists():
        raise FileNotFoundError(f"RAW_TEST_DIR not found: {raw_dir}")

    for p in sorted(raw_dir.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in _IMAGE_EXTS and ext not in _VIDEO_EXTS:
            continue

        stem = p.stem  # TEST_000
        raw_paths.append(p)
        raw_names.append(stem)
        name2ext[stem] = ext

    return raw_paths, raw_names, name2ext


def scan_preprocessed_roots(preprocessed_dir: Path) -> List[str]:
    """
    PREPROCESSED_DIR 1단계 직계 자식만 보고,
    파일이면 stem, 디렉토리면 name을 모은다.

    - TEST_001.png -> "TEST_001"
    - TEST_000/    -> "TEST_000"
    """
    if not preprocessed_dir.exists():
        return []

    names: List[str] = []
    for p in sorted(preprocessed_dir.iterdir()):
        if p.is_dir():
            names.append(p.name)
        elif p.is_file():
            # 확장자 있는 파일
            names.append(p.stem)

    return names


def is_preprocess_consistent(raw_names: List[str], preprocessed_names: List[str]) -> bool:
    """
    정책: raw를 기준으로 1:1 대조.
    - raw_names의 원소가 preprocessed_names에 모두 존재해야 한다.
    - (선택) preprocessed 쪽에 불필요한 이름이 있으면 그것도 불일치로 처리
    """
    raw_set = set(raw_names)
    pre_set = set(preprocessed_names)
    if raw_set != pre_set:
        return False
    return True


# ============================================================
# Helpers: test_config.txt 작성
# ============================================================

def init_test_config(test_config_path: Path) -> None:
    _ensure_parent(test_config_path)
    # 새로 덮어쓰기(초기화)
    test_config_path.write_text("", encoding="utf-8")


def append_test_config(test_config_path: Path, saved_path: Path) -> None:
    """
    test_config.txt에는 '실제 파일 경로'가 한 줄씩 들어가야 함.
    """
    with test_config_path.open("a", encoding="utf-8") as f:
        f.write(str(saved_path) + "\n")


# ============================================================
# Save policy: preprocessed_test 저장 규칙
# ============================================================

def save_preprocessed_image(
    out_dir: Path,
    stem: str,
    frame: PreprocessedFrameData,
    test_config_path: Path,
) -> Path:
    """
    이미지: PREPROCESSED_DIR/TEST_001.png
    """
    out_path = out_dir / f"{stem}.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame.image)
    append_test_config(test_config_path, out_path)
    return out_path


def save_preprocessed_video_frames(
    out_dir: Path,
    stem: str,
    video: PreprocessedVideoData,
    test_config_path: Path,
) -> List[Path]:
    """
    비디오: PREPROCESSED_DIR/TEST_000/frame0.png ... frame{k-1}.png
    """
    video_dir = out_dir / stem
    video_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: List[Path] = []
    for i, frame in enumerate(video.frames):
        out_path = video_dir / f"frame{i}.png"
        cv2.imwrite(str(out_path), frame.image)
        append_test_config(test_config_path, out_path)
        saved_paths.append(out_path)

    return saved_paths


# ============================================================
# Main pipeline: inference_preprocess
# ============================================================

def reset_preprocess_artifacts(
    preprocessed_dir: Path,
    test_config_path: Path,
    submission_info_path: Path | None = None,
) -> None:
    """
    정책:
      - test_config.txt 삭제(혹은 초기화)
      - submisson_info.csv 삭제(있으면)
      - PREPROCESSED_DIR 내부 전부 삭제
    """
    _clear_dir(preprocessed_dir)
    _safe_unlink(test_config_path)
    if submission_info_path is not None:
        _safe_unlink(submission_info_path)


def preprocess_all_raw(
    raw_paths: List[Path],
    face_detector,
    face_classifier=None,
    num_frames: int = 32,
    top_k: int = 5,
    target_size=(256, 256),
    scale: float = 1.3,
    preprocessed_dir: Path | None = None,
    test_config_path: Path | None = None,
) -> None:
    """
    raw_test 전체를 전처리하여 PREPROCESSED_DIR에 저장하고 test_config.txt를 작성한다.
    """
    pre_dir = _as_path(preprocessed_dir) if preprocessed_dir is not None else _as_path(PREPROCESSED_DIR)
    cfg_path = _as_path(test_config_path) if test_config_path is not None else _as_path(TEST_CONFIG_PATH)

    pre_dir.mkdir(parents=True, exist_ok=True)
    init_test_config(cfg_path)

    for raw_path in tqdm(raw_paths, desc="Preprocessing raw_test", unit="file"):
        stem = raw_path.stem
        ext = raw_path.suffix.lower()

        if ext in _IMAGE_EXTS:
            img = cv2.imread(str(raw_path))
            if img is None:
                # 읽기 실패면 더미로라도 기록 (파이프라인이 멈추면 안 됨)
                img = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)

            frame_data: PreprocessedFrameData = preprocess_image(
                image=img,
                filename=raw_path.name,
                filepath=str(raw_path),
                face_detector=face_detector,
                face_classifier=face_classifier,
                target_size=target_size,
                scale=scale,
            )
            save_preprocessed_image(pre_dir, stem, frame_data, cfg_path)
            print(f"[IMG] {raw_path.name} -> {stem}.png (has_face={frame_data.has_face}, area={frame_data.area:.1f})")

        elif ext in _VIDEO_EXTS:
            video_data: PreprocessedVideoData = preprocess_video(
                video_path=str(raw_path),
                face_detector=face_detector,
                face_classifier=face_classifier,
                num_frames=num_frames,
                top_k=top_k,
            )
            saved = save_preprocessed_video_frames(pre_dir, stem, video_data, cfg_path)
            print(f"[VID] {raw_path.name} -> {stem}/frame*.png  (saved={len(saved)})")

        else:
            # 무시
            continue


def run_inference_preprocess(
    face_detector,
    face_classifier=None,
    num_frames: int = 32,
    top_k: int = 5,
    target_size=(256, 256),
    scale: float = 1.3,
    raw_dir: Path | None = None,
    preprocessed_dir: Path | None = None,
    test_config_path: Path | None = None,
    submission_info_path: Path | None = None,
) -> None:
    """
    inference_preprocess.py의 엔트리포인트.

    로직:
      1) raw_test 스캔
      2) preprocessed_test 스캔
      3) 이름 매칭 확인
         - 불일치: 초기화 후 전처리 전체 재생성
         - 일치: "이미 전처리 돼있음" 출력 후 종료
    """
    raw_dir = _as_path(raw_dir) if raw_dir is not None else _as_path(RAW_TEST_DIR)
    pre_dir = _as_path(preprocessed_dir) if preprocessed_dir is not None else _as_path(PREPROCESSED_DIR)
    cfg_path = _as_path(test_config_path) if test_config_path is not None else _as_path(TEST_CONFIG_PATH)

    raw_paths, raw_names, _ = scan_raw_test(raw_dir)
    pre_names = scan_preprocessed_roots(pre_dir)

    consistent = is_preprocess_consistent(raw_names, pre_names)

    if consistent and cfg_path.exists() and cfg_path.stat().st_size > 0:
        print("[OK] Preprocessed dataset already exists and matches raw_test. Skipping preprocessing.")
        print(f" - RAW_TEST_DIR       : {raw_dir}")
        print(f" - PREPROCESSED_DIR   : {pre_dir}")
        print(f" - TEST_CONFIG_PATH   : {cfg_path}")
        return

    print("[RUN] Preprocess required. Resetting artifacts and rebuilding...")
    reset_preprocess_artifacts(
        preprocessed_dir=pre_dir,
        test_config_path=cfg_path,
        submission_info_path=_as_path(submission_info_path) if submission_info_path is not None else None,
    )

    preprocess_all_raw(
        raw_paths=raw_paths,
        face_detector=face_detector,
        face_classifier=face_classifier,
        num_frames=num_frames,
        top_k=top_k,
        target_size=target_size,
        scale=scale,
        preprocessed_dir=pre_dir,
        test_config_path=cfg_path,
    )

    print("[DONE] Preprocessing finished.")
    print(f" - TEST_CONFIG_PATH written: {cfg_path}")
