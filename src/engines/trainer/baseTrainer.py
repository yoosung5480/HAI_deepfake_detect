# src/engines/trainer/baseTrainer.py

import os
from typing import Tuple
from abc import ABC, abstractmethod

import torch
import torch.distributed as dist

from src.experiments.exp_configs import ExperimentConfig
from src.models.HAImodel import build_hai_model_from_config


# =========================================================
# DDP Utils (SINGLE SOURCE OF TRUTH)
# =========================================================
def ddp_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def ddp_rank() -> int:
    return dist.get_rank() if ddp_is_initialized() else 0


def ddp_world_size() -> int:
    return dist.get_world_size() if ddp_is_initialized() else 1


def is_rank0() -> bool:
    return ddp_rank() == 0


def ddp_barrier():
    if ddp_is_initialized():
        dist.barrier()


def setup_ddp() -> Tuple[int, int, int]:
    """
    torchrun 실행 가정
    """
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if world_size > 1 and not ddp_is_initialized():
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    return local_rank, rank, world_size


def cleanup_ddp():
    if ddp_is_initialized():
        dist.destroy_process_group()


# =========================================================
# Build model (공통 유틸)
# =========================================================
def build_model_from_exp(
    exp: ExperimentConfig,
    device: torch.device,
) -> torch.nn.Module:
    """
    - 기존 aux_train.py 흐름 그대로 유지
    - backbone / hai ckpt 로딩 정책 변경 없음
    """
    model = build_hai_model_from_config(
        exp.CFG_STEP,
        train_policy=exp.TRAIN_POLICY_STEP,
        lora_config=exp.LORA_CFG_STEP,
    )

    backbone_ckpt = exp.CFG_STEP.encoder_ckpt_path
    if backbone_ckpt is not None:
        state = torch.load(backbone_ckpt, map_location="cpu")
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.backbone.load_state_dict(state, strict=True)

    elif exp.CFG_STEP.hai_model_ckpt_path is not None:
        model.load(exp.CFG_STEP.hai_model_ckpt_path, strict=True)

    model.to(device)
    model.train()
    return model


# =========================================================
# Base Trainer
# =========================================================
class Trainer(ABC):
    """
    - Trainer의 유일한 공통 베이스
    - DDP lifecycle + exp 보유
    - train()만 강제
    """

    def __init__(self, exp: ExperimentConfig):
        self.exp = exp

        self.local_rank: int = 0
        self.rank: int = 0
        self.world_size: int = 1
        self.device: torch.device | None = None

    def setup(self):
        self.local_rank, self.rank, self.world_size = setup_ddp()
        self.device = torch.device(
            f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu"
        )

        if is_rank0():
            print(f"[DDP] world_size={self.world_size}")

    def cleanup(self):
        cleanup_ddp()

    @abstractmethod
    def train(self):
        """
        반드시 구현
        """
        raise NotImplementedError
