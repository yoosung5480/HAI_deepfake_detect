import os
from pathlib import Path
import csv
import pandas as pd
import matplotlib.pyplot as plt
import torch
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



# =========================================================
# Save Utils
# =========================================================
def save_training_plots(csv_path: Path, save_dir: Path):


    save_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    # ---- loss curve ----
    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_total_loss"], label="train_total")
    plt.plot(df["epoch"], df["val_total_loss"], label="val_total")
    plt.plot(df["epoch"], df["train_ce"], "--", label="train_ce")
    plt.plot(df["epoch"], df["val_ce"], "--", label="val_ce")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Train vs Validation Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_dir / "loss_curve.png", dpi=150)
    plt.close()

    # ---- AUC curve ----
    plt.figure(figsize=(6, 4))
    plt.plot(df["epoch"], df["val_auc"], marker="o")
    plt.xlabel("epoch")
    plt.ylabel("AUC")
    plt.title("Validation AUC")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_dir / "auc_curve.png", dpi=150)
    plt.close()




# =========================================================
# Checkpoint
# =========================================================
def save_checkpoint(
    *,
    run_dir: Path,
    model,
    epoch: int,
    val_metrics: dict | None = None,
):
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    target_model = model.module if hasattr(model, "module") else model

    # 단일 모델 요건: 대회 제출은 별도 inference/model.pt로 만들겠지만,
    # 학습 중에는 backbone/head를 분리 저장해도 됨(너 기존 방식 유지).
    ckpt = {
        "epoch": epoch,
        "backbone": target_model.backbone.state_dict(),
        "head": target_model.head.state_dict(),
    }
    if val_metrics is not None:
        ckpt["val_metrics"] = val_metrics

    ckpt_path = ckpt_dir / f"epoch_{epoch}.pt"
    torch.save(ckpt, ckpt_path)
    return ckpt_path

