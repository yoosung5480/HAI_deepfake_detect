"""
train.py
- 목적: HAI 딥페이크 감지 모델 학습 (DDP + Warmup + Cosine-Cyclic LR + LoRA/TrainPolicy + CE+Align loss)
- 주의: 리팩토링은 최소화하고, magic number 없이 상단 Config로만 제어
"""

import os
import time
import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from tqdm import tqdm

from src.dataset.build_trainloader import build_trainloader
from src.config import HAIModelConfig, HAITrainPolicy, HAILoRAConfig
import src.config as C
from src.losses import loss as L
from src.utils.my_utils import save_run_config
from src.utils.files import VAL  # noqa: E402
from src.models.HAImodel import (
    build_hai_model_from_config,
    load_hai_model_from_run,
    load_hai_run_config, 
    parse_hai_configs_from_yaml
)
from src.experiments.exp_configs import ExperimentConfig, get_experiment
import csv

def append_val_log(run_dir: Path, epoch: int, val_metrics: dict):
    log_path = run_dir / "val_metrics.csv"
    is_new = not log_path.exists()

    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["epoch", *val_metrics.keys()])
        writer.writerow([epoch, *val_metrics.values()])

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--exp",
        type=str,
        required=True,
        help="experiment name (e.g. base_step1_linear1)",
    )
    return p.parse_args()



# =========================================================
# Validation (train-time)
# =========================================================
from sklearn.metrics import roc_auc_score

@torch.no_grad()
def validate_one_epoch(
    *,
    model: torch.nn.Module,
    valloader,
    device: torch.device,
):
    model.eval()

    all_probs = []
    all_labels = []

    for batch in valloader:
        images, labels = get_images_labels(batch)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        probs = torch.softmax(outputs.logits_labels, dim=1)[:, 1]

        all_probs.append(probs.detach().cpu())
        all_labels.append(labels.detach().cpu())

    all_probs = torch.cat(all_probs).numpy()
    all_labels = torch.cat(all_labels).numpy()

    auc = roc_auc_score(all_labels, all_probs)

    model.train()
    return {
        "auc": float(auc),
    }


# =========================================================
# Utils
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

def get_images_labels(batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    if "image" in batch:
        images = batch["image"]
    elif "images" in batch:
        images = batch["images"]
    else:
        raise KeyError("batch에서 image/images 키를 찾지 못함")

    if "label" in batch:
        labels = batch["label"]
    elif "labels" in batch:
        labels = batch["labels"]
    else:
        raise KeyError("batch에서 label/labels 키를 찾지 못함")

    return images, labels

# =========================================================
# ddp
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
    torchrun으로 실행하는 것을 가정.
    예) torchrun --nproc_per_node=4 train.py
    """
    # torchrun이 넣어주는 env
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
# LR Scheduler (Cosine Cyclic + 1 epoch warmup)
# - 논문 방식:
#   cycle_len = 10 epochs
#   warmup = 1 epoch: lr from warmup_start_lr -> base_lr
#   cosine decay = remaining 9 epochs: lr from base_lr -> warmup_start_lr
# =========================================================
class CosineCyclicWarmup:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        steps_per_epoch: int,
        epochs_per_cycle: int,
        warmup_epochs: float,
        base_lr: float,
        min_lr: float,
    ):
        if steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be > 0")
        if epochs_per_cycle <= 0:
            raise ValueError("epochs_per_cycle must be > 0")
        if warmup_epochs < 0:
            raise ValueError("warmup_epochs must be >= 0")

        self.optimizer = optimizer
        self.steps_per_epoch = steps_per_epoch
        self.epochs_per_cycle = epochs_per_cycle
        self.warmup_epochs = warmup_epochs

        self.base_lr = base_lr
        self.min_lr = min_lr

        self.cycle_steps = int(round(self.epochs_per_cycle * self.steps_per_epoch))
        self.warmup_steps = int(round(self.warmup_epochs * self.steps_per_epoch))
        self.decay_steps = max(1, self.cycle_steps - self.warmup_steps)

        self.global_step = 0

    def _set_lr(self, lr: float):
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    @staticmethod
    def _cosine_decay(step: int, total_steps: int, start: float, end: float) -> float:
        # cosine from start -> end
        # step in [0, total_steps]
        import math

        step = max(0, min(step, total_steps))
        if total_steps <= 0:
            return end
        cos = (1.0 + math.cos(math.pi * step / total_steps)) * 0.5
        return end + (start - end) * cos

    def step(self):
        # cycle-local step
        cycle_step = self.global_step % self.cycle_steps

        # warmup
        if self.warmup_steps > 0 and cycle_step < self.warmup_steps:
            # linear warmup: min_lr -> base_lr
            t = cycle_step / max(1, self.warmup_steps)
            lr = self.min_lr + (self.base_lr - self.min_lr) * t
        else:
            # cosine decay: base_lr -> min_lr
            decay_step = cycle_step - self.warmup_steps
            lr = self._cosine_decay(decay_step, self.decay_steps, self.base_lr, self.min_lr)

        self._set_lr(lr)
        self.global_step += 1

    def get_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])


# =========================================================
# 모델 load
# =========================================================
def prepare_model_for_training(
    *,
    exp: ExperimentConfig,
) -> torch.nn.Module:
    """
    실험 config를 기반으로 학습용 HAI 모델을 준비한다.
    Step1 / Step2 여부는 여기서만 판단.
    """

    cfg = exp.CFG_STEP

    # --------------------------------------------------
    # Case 1: scratch or encoder-only (Step1)
    # --------------------------------------------------
    if cfg.hai_model_ckpt_path is None:
        model = build_hai_model_from_config(
            cfg,
            train_policy=exp.TRAIN_POLICY_STEP,
            lora_config=exp.LORA_CFG_STEP,
        )
        return model

    # --------------------------------------------------
    # Case 2: full HAI model finetune (Step2)
    # 중요한건, 
    # --------------------------------------------------
    # cfg.hai_model_ckpt_path == *.pt (checkpoint)
    ckpt_path = Path(cfg.hai_model_ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Step2 checkpoint not found: {ckpt_path}")

    # run_dir = .../runs/XXX/
    run_dir = ckpt_path.parent.parent
    if not (run_dir / "config.yaml").exists():
        raise FileNotFoundError(
            f"config.yaml not found in inferred run_dir: {run_dir}"
        )

    # --------------------------------------------------
    # 1. 이전 run의 config.yaml 로드
    # --------------------------------------------------
    raw_cfg = load_hai_run_config(run_dir)
    model_cfg, train_policy, lora_cfg = parse_hai_configs_from_yaml(raw_cfg)
    model_cfg.hai_model_ckpt_path = None    # 추가

    # --------------------------------------------------
    # 2. 실험(exp)에서 override (중요)
    # --------------------------------------------------
    if exp.LORA_CFG_STEP is not None:
        lora_cfg = exp.LORA_CFG_STEP

    if exp.TRAIN_POLICY_STEP is not None:
        train_policy = exp.TRAIN_POLICY_STEP

    # --------------------------------------------------
    # 3. 모델 생성 
    # --------------------------------------------------
    model = build_hai_model_from_config(
        model_cfg,
        train_policy=train_policy,   # ❗ 아직 적용하지 않음
        lora_config=lora_cfg,
    )
    # --------------------------------------------------
    # 4. Step1 checkpoint 로드 (가장 중요)
    # --------------------------------------------------
    model.load(str(ckpt_path), strict=True)
    return model


# =========================================================
# Validate Config (NO MAGIC NUMBERS)
# =========================================================
# # ---- dataset ----
BATCH_SIZE = 64
NUM_WORKER = 12
IMAGE_SIZE = (336, 336)
# dataloader (val) - augmentation off
VAL_FILES = VAL.val
VAL_DATALOADER_CFG = C.DataloaderConfig(
    train_files=VAL_FILES,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKER,
    image_size=IMAGE_SIZE,
    augmentations=None,
)

valloader = build_trainloader(VAL_DATALOADER_CFG)

# =========================================================
# Config Loader (훈련로직과 완전 분리)
# =========================================================
ARGS = parse_args()
EXP = get_experiment(ARGS.exp)
if is_rank0():
    print(f"[EXP] using experiment: {ARGS.exp}")
# ---- runtime ----
SAVE_DIR = EXP.SAVE_DIR
SAVE_EVERY_EPOCHS = EXP.SAVE_EVERY_EPOCHS
PRECISION_BF16 = EXP.PRECISION_BF16

# ---- optimization ----
BASE_LR = EXP.BASE_LR
MIN_LR = EXP.MIN_LR
WEIGHT_DECAY = EXP.WEIGHT_DECAY
BETAS = EXP.BETAS

EPOCHS = EXP.EPOCHS
EPOCHS_PER_CYCLE = EXP.EPOCHS_PER_CYCLE
WARMUP_EPOCHS = EXP.WARMUP_EPOCHS

# ---- dataset ----
BATCH_SIZE = EXP.BATCH_SIZE
NUM_WORKER = EXP.NUM_WORKER
IMAGE_SIZE = EXP.IMAGE_SIZE
DATALOADER_CFG = EXP.DATALOADER_CFG

# ---- model ----
CFG_STEP = EXP.CFG_STEP
LORA_CFG_STEP = EXP.LORA_CFG_STEP
TRAIN_POLICY_STEP = EXP.TRAIN_POLICY_STEP
LOSS_CFG = EXP.LOSS_CFG
# =========================================================
# Train
# =========================================================
def train():
    local_rank, rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # run dir
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = SAVE_DIR / f"{CFG_STEP.hai_model_name}_{run_id}"

    if is_rank0():
        save_run_config(
            run_dir,
            run_id=run_id,
            world_size=world_size,
            train_cfg={
                "model_cfg": CFG_STEP,
                "train_policy": TRAIN_POLICY_STEP,
                "lora_cfg": LORA_CFG_STEP,
                "loss_cfg": LOSS_CFG,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "image_size": IMAGE_SIZE,
                "base_lr": BASE_LR,
                "min_lr": MIN_LR,
            },
        )
    ddp_barrier()

    # dataloader
    trainloader = build_trainloader(DATALOADER_CFG)
    steps_per_epoch = len(trainloader)
    if steps_per_epoch <= 0:
        raise RuntimeError("trainloader가 비어있음 (steps_per_epoch == 0)")

    # model
    model = prepare_model_for_training(exp=EXP)
    model.to(device)
    model.train()

    # DDP wrap
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # loss
    criterion = L.Loss(LOSS_CFG).to(device)

    # optimizer (AdamW)
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=BASE_LR,
        betas=BETAS,
        weight_decay=WEIGHT_DECAY,
    )

    # scheduler (per-step)
    scheduler = CosineCyclicWarmup(
        optimizer,
        steps_per_epoch=steps_per_epoch,
        epochs_per_cycle=EPOCHS_PER_CYCLE,
        warmup_epochs=WARMUP_EPOCHS,
        base_lr=BASE_LR,
        min_lr=MIN_LR,
    )

    # bf16 autocast
    use_autocast = (device.type == "cuda") and PRECISION_BF16

    # training loop
    for epoch in range(1, EPOCHS + 1):
        # sampler epoch sync (가능하면)
        sampler = getattr(trainloader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

        running = 0.0
        nsteps = 0

        data_iter = trainloader
        if is_rank0():
            data_iter = tqdm(trainloader, desc=f"[train] epoch {epoch}/{EPOCHS}", leave=False)

        t0 = time.time()

        for step, batch in enumerate(data_iter, start=1):
            images, labels = get_images_labels(batch)
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast):
                outputs = model(images)
                loss_inputs = L.LossInputs(
                    logits_labels=outputs.logits_labels,
                    labels=labels,
                    l2_embeddings=outputs.l2_embeddings,
                    head_embeddings=outputs.head_embeddings,
                )
                loss_out = criterion(loss_inputs)
                total_loss = loss_out.total

            total_loss.backward()
            optimizer.step()
            scheduler.step()

            running += float(total_loss.detach())
            nsteps += 1

            if is_rank0():
                data_iter.set_postfix(
                    loss=running / max(1, nsteps),
                    lr=scheduler.get_lr(),
                )


        avg_loss = running / max(1, nsteps)
        avg_loss_t = torch.tensor(avg_loss, device=device)

        if ddp_is_initialized():
            dist.all_reduce(avg_loss_t, op=dist.ReduceOp.SUM)
            avg_loss_t /= world_size

        if is_rank0():
            dt = time.time() - t0
            print(f"[train] epoch {epoch} done | avg_loss={float(avg_loss_t):.6f} | lr={scheduler.get_lr():.6e} | time={dt:.1f}s")

        # ✅ (추가) epoch가 끝났다는 지점에서 전 rank 동기화
        ddp_barrier()

        # save checkpoint (rank0만 실행)
        if (epoch % SAVE_EVERY_EPOCHS == 0) or (epoch == EPOCHS):
            if is_rank0():
                torch.cuda.synchronize()

                # val_model = model.module if hasattr(model, "module") else model

                # val_metrics = validate_one_epoch(
                #     model=val_model,
                #     valloader=valloader,
                #     device=device,
                # )

                # append_val_log(run_dir, epoch, val_metrics)

                save_checkpoint(
                    run_dir=run_dir,
                    model=model,
                    epoch=epoch,
                    val_metrics=None,
                )

        # ✅ (유지) 저장까지 끝났다는 지점에서 전 rank 동기화
        ddp_barrier()


    cleanup_ddp()


if __name__ == "__main__":
    train()

# 사용 명령어 시간순으로 기록
# CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 train.py --exp cosine_step2_linear2
# CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 train.py --exp step1_embedding_linear2
# CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29501 train.py --exp step1_embedding_linear
# CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train.py --exp step1_G_linear2
'''
CUDA_VISIBLE_DEVICES=0 \
torchrun \
  --nproc_per_node=1 \
  --master_port=29501 \
  train.py --exp base_step2_linear1


'''