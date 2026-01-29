import os
from pathlib import Path
import csv

# ============================================================
# File I/O Utilities
# ============================================================
from src.utils.my_paths import BASE_TEST_DIR, TEST_CONFIG_PATH, SUBMISSION_INFO_PATH, PREPROCESSED_DIR
# ============================================================
# Path Configuration (독립 선언)
# ============================================================
os.makedirs(os.path.dirname(TEST_CONFIG_PATH), exist_ok=True)
os.makedirs(os.path.dirname(SUBMISSION_INFO_PATH), exist_ok=True)
os.makedirs(PREPROCESSED_DIR, exist_ok=True)


def _init_submission_info():
    if not os.path.exists(SUBMISSION_INFO_PATH):
        with open(SUBMISSION_INFO_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "face"])

def _append_submission_info(filename: str, has_face: int):
    _init_submission_info()
    with open(SUBMISSION_INFO_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([filename, has_face])


# 정책 바뀜. saved_path 대신, saved_name 들어와서 이제, 여기서 조립해야함
def _append_test_config(saved_name: str):
    saved_path = PREPROCESSED_DIR / saved_name  # 추가
    with open(TEST_CONFIG_PATH, "a") as f:
        f.write(saved_path + "\n")

from pathlib import Path
from dataclasses import asdict
import yaml
import json
from typing import Optional


def _to_yamlable(x):
    # 1) dataclass
    if hasattr(x, "__dataclass_fields__"):
        return {k: _to_yamlable(v) for k, v in asdict(x).items()}

    # 2) pydantic v2
    if hasattr(x, "model_dump") and callable(getattr(x, "model_dump")):
        return _to_yamlable(x.model_dump())

    # 3) mapping
    if isinstance(x, dict):
        return {str(k): _to_yamlable(v) for k, v in x.items()}

    # 4) sequences
    if isinstance(x, (list, tuple)):
        return [_to_yamlable(v) for v in x]

    # 5) torch dtype/device 같은 것들
    try:
        import torch
        if isinstance(x, torch.dtype):
            return str(x)
        if isinstance(x, torch.device):
            return str(x)
    except Exception:
        pass

    # 6) 일반 객체: __dict__
    if hasattr(x, "__dict__"):
        # vars(x)는 보통 json/yaml로 안되는 값이 섞일 수 있으니 재귀로 처리
        return _to_yamlable(vars(x))

    # 7) 기본 스칼라
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x

    # 8) fallback
    return str(x)


def save_run_config(
    run_dir: Path,
    *,
    run_id: str,
    world_size: int,
    train_cfg: dict,
):
    run_dir.mkdir(parents=True, exist_ok=True)

    serializable = {
        "run_id": run_id,
        "world_size": world_size,
    }

    for k, v in train_cfg.items():
        serializable[k] = _to_yamlable(v)

    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(serializable, f, sort_keys=False)

    with open(run_dir / "meta.json", "w") as f:
        json.dump({"run_id": run_id, "epochs": train_cfg.get("epochs")}, f, indent=2)

