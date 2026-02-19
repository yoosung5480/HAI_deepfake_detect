# src/experiments/exp_configs.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import src.config as C
from src.config import HAIModelConfig, HAITrainPolicy, HAILoRAConfig
from src.utils.files import FF_youtube, FF_actor, DIFF, STEP1, STEP2_inpaint10k, STEP2_all, VAL  # 필요하면 추가


# ---------------------------------------------------------
# 공통 베이스 타입 (train.py가 의존하는 필드만)
# ---------------------------------------------------------
@dataclass(frozen=True)
class ExperimentConfig:
    # ---- runtime ----
    SAVE_DIR: Path
    SAVE_EVERY_EPOCHS: int
    PRECISION_BF16: bool

    # ---- optimization ----
    BASE_LR: float
    MIN_LR: float
    WEIGHT_DECAY: float
    BETAS: Tuple[float, float]

    EPOCHS: int
    EPOCHS_PER_CYCLE: int
    WARMUP_EPOCHS: float

    # ---- dataset ----
    BATCH_SIZE: int
    NUM_WORKER: int
    IMAGE_SIZE: Tuple[int, int]
    DATALOADER_CFG: C.DataloaderConfig

    # ---- model / policy / lora / loss ----
    CFG_STEP: HAIModelConfig
    TRAIN_POLICY_STEP: HAITrainPolicy | None
    LORA_CFG_STEP: HAILoRAConfig | None
    LOSS_CFG: C.Loss


# ---------------------------------------------------------
# 실험 정의들
# ---------------------------------------------------------
def step1_G_linear2() -> ExperimentConfig:
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization (기존 step1 그대로) ----
    BASE_LR = 1e-4
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 30
    EPOCHS_PER_CYCLE = 10
    WARMUP_EPOCHS = 1.0

    # ---- dataset ----
    BATCH_SIZE = 10
    NUM_WORKER = 4
    IMAGE_SIZE = (448, 448)

    TRAIN_FILES = STEP1.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[60, 100],
        jpeg_prob=0.3,
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-G14-448",
        head_type="linear2",   # ✅ Case1
        num_classes=2,
        hai_model_name="PE_G_STEP1_linear2_260123",
        hai_model_ckpt_path=None,
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.05,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.1,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )


def step2_G_linear2() -> ExperimentConfig:
    
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 1e-5
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 10
    EPOCHS_PER_CYCLE = 10
    WARMUP_EPOCHS = 0.2

    # ---- dataset ----
    BATCH_SIZE = 10
    NUM_WORKER = 4
    IMAGE_SIZE = (448, 448)

    TRAIN_FILES = STEP2_inpaint10k.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50,95], 
        jpeg_prob=0.3,                  
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-G14-448",
        head_type="linear2",
        num_classes=2,
        hai_model_name="PE_G_15_inpaint10k_STEP2_inpaint10k_linear2",
        hai_model_ckpt_path=(
            "runs/PE_G_STEP1_linear2_260123_20260125_142446/checkpoints/epoch_10.pt"        
        ),
    )
    cfg_save_path = Path(
        "/runs/PE_G_STEP1_linear2_260123_20260125_142446/"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.05,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )



def step3_G_linear2() -> ExperimentConfig:
    
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 1e-5
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 5
    EPOCHS_PER_CYCLE = 10
    WARMUP_EPOCHS = 0.2

    # ---- dataset ----
    BATCH_SIZE = 12
    NUM_WORKER = 4
    IMAGE_SIZE = (448, 448)

    TRAIN_FILES = DIFF.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.2,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[35,95], 
        jpeg_prob=0.7,                  
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-G14-448",
        head_type="linear2",
        num_classes=2,
        hai_model_name="PE_G_NO_DFD_STEP2_inpaint10k_linear2",
        hai_model_ckpt_path=(
            "/SSD4/home/yoosung/HAI/runs/PE_G_NO_DFD_STEP2_inpaint10k_linear2_20260129_142350/checkpoints/epoch_5.pt"        
        ),
    )
    cfg_save_path = Path(
        "/SSD4/home/yoosung/HAI/runs/PE_G_NO_DFD_STEP2_inpaint10k_linear2_20260129_142350/"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.01,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )


def step1_case1_linear() -> ExperimentConfig:
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 2
    PRECISION_BF16 = True

    # ---- optimization (기존 step1 그대로) ----
    BASE_LR = 3e-4
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 30
    EPOCHS_PER_CYCLE = 10
    WARMUP_EPOCHS = 1.0

    # ---- dataset ----
    BATCH_SIZE = 64
    NUM_WORKER = 4
    IMAGE_SIZE = (336, 336)

    TRAIN_FILES = STEP1.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[60, 100],
        jpeg_prob=0.3,
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-L14-336",
        head_type="linear",   # ✅ Case1
        num_classes=2,
        hai_model_name="PE_L_STEP1_case1_linear",
        hai_model_ckpt_path=None,
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.05,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.1,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )



def step1_case2_linear2() -> ExperimentConfig:
    cfg = step1_case1_linear()  # 👉 대부분 동일

    # head만 교체
    cfg = ExperimentConfig(
        **{
            **cfg.__dict__,
            "CFG_STEP": HAIModelConfig(
                encoder_name="PE-Core-L14-336",
                head_type="linear2",   # ✅ Case2
                num_classes=2,
                hai_model_name="PE_L_STEP1_case2_linear2",
                hai_model_ckpt_path=None,
            ),
        }
    )
    return cfg


def step1_case2_linear3() -> ExperimentConfig:
    cfg = step1_case1_linear()  # 👉 대부분 동일

    # head만 교체
    cfg = ExperimentConfig(
        **{
            **cfg.__dict__,
            "CFG_STEP": HAIModelConfig(
                encoder_name="PE-Core-L14-336",
                head_type="linear3",   # ✅ Case3
                num_classes=2,
                hai_model_name="PE_L_STEP1_case2_linear3",
                hai_model_ckpt_path=None,
            ),
        }
    )
    return cfg


def step1_cosine_linear2() -> ExperimentConfig:
    cfg = step1_case1_linear()  # 👉 대부분 동일

    # head만 교체
    cfg = ExperimentConfig(
        **{
            **cfg.__dict__,
            "CFG_STEP": HAIModelConfig(
                encoder_name="PE-Core-L14-336",
                head_type="cosine_linear2",   
                num_classes=2,
                hai_model_name="PE_L_STEP1_cosine_linear2",
                hai_model_ckpt_path=None,
            ),
        }
    )
    return cfg


def step1_cosine_linear3() -> ExperimentConfig:
    cfg = step1_case1_linear()  # 👉 대부분 동일

    # head만 교체
    cfg = ExperimentConfig(
        **{
            **cfg.__dict__,
            "CFG_STEP": HAIModelConfig(
                encoder_name="PE-Core-L14-336",
                head_type="cosine_linear3",   
                num_classes=2,
                hai_model_name="PE_L_STEP1_cosine_linear3",
                hai_model_ckpt_path=None,
            ),
        }
    )
    return cfg

def step1_embedding_linear1() -> ExperimentConfig:
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 2
    PRECISION_BF16 = True

    # ---- optimization (기존 step1 그대로) ----
    BASE_LR = 3e-4
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 20
    EPOCHS_PER_CYCLE = 10
    WARMUP_EPOCHS = 1.0

    # ---- dataset ----
    BATCH_SIZE = 64
    NUM_WORKER = 4
    IMAGE_SIZE = (336, 336)

    TRAIN_FILES = STEP1.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[60, 100],
        jpeg_prob=0.3,
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-L14-336",
        head_type="embed_mlp3_linear",   # ✅ Case1
        num_classes=2,
        hai_model_name="PE_L_STEP1_embed_cosine_linear",
        hai_model_ckpt_path=None,
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.05,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.1,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
        supcon_labels=0.5,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )



def step1_embedding_linear2() -> ExperimentConfig:
    cfg = step1_embedding_linear1()  # 👉 대부분 동일

    # head만 교체
    cfg = ExperimentConfig(
        **{
            **cfg.__dict__,
            "CFG_STEP": HAIModelConfig(
                encoder_name="PE-Core-L14-336",
                head_type="embed_mlp3_linear2",   
                num_classes=2,
                hai_model_name="PE_L_STEP1_embed_mlp3_linear2",
                hai_model_ckpt_path=None,
            ),
        }
    )
    return cfg



def base_step2_linear1() -> ExperimentConfig:
    '''
    MODEL_PATH="/SSD1/yoosung/HAI/runs/PE_L_STEP1_20260115_235722/PE_L_STEP1_epoch_20.pt"
    CFG_PATH="/SSD1/yoosung/HAI/runs/PE_L_STEP1_20260115_235722/config.yaml"
    위 사전학습된 전 step모델을 load해서 재활용실험을 해야한다.
    '''
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 2
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 5e-5
    MIN_LR = 5e-6
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 20
    EPOCHS_PER_CYCLE = 20
    WARMUP_EPOCHS = 0.5

    # ---- dataset ----
    BATCH_SIZE = 64
    NUM_WORKER = 4
    IMAGE_SIZE = (336, 336)

    TRAIN_FILES = DIFF.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50,95], 
        jpeg_prob=0.3,               
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-L14-336",
        head_type="linear",
        num_classes=2,
        hai_model_name="PE_L_STEP2_inpaint10k_linear",
        hai_model_ckpt_path=(
            "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_case1_linear_20260117_054249/checkpoints/epoch_22.pt"          # 기존의 코드 그대로 들고옴.
        ),
    )
    # 모델의 config 저장경로 실제 config.yaml위치는 "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_case1_linear_20260117_054249/config.yaml" 에 존재한다. api호출방식이 디렉토리를 읽는 방식이라 타협함.
    cfg_save_path = Path(
        "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_case1_linear_20260117_054249/"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.1,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )



def base_step2_linear2() -> ExperimentConfig:
    
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 1e-5
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 10
    EPOCHS_PER_CYCLE = 20
    WARMUP_EPOCHS = 0.5

    # ---- dataset ----
    BATCH_SIZE = 64
    NUM_WORKER = 4
    IMAGE_SIZE = (336, 336)

    TRAIN_FILES = STEP2_inpaint10k.train       # 재현시엔 STEP2_inpaint10k

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50,95], 
        jpeg_prob=0.3,                  
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-L14-336",
        head_type="linear2",
        num_classes=2,
        hai_model_name="PE_L_STEP2_inpaint10k_linear2",
        hai_model_ckpt_path=(
            "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_case2_linear2_20260117_174407/checkpoints/epoch_16.pt"          # 기존의 코드 그대로 들고옴.
        ),
    )
    cfg_save_path = Path(
        "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_case2_linear2_20260117_174407"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.05,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
        aux_lambda=0.0,
        aux_lambda2=0.0,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )

def cosine_step2_linear2() -> ExperimentConfig:
    
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 1e-5
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 5
    EPOCHS_PER_CYCLE = 20
    WARMUP_EPOCHS = 0.5

    # ---- dataset ----
    BATCH_SIZE = 64
    NUM_WORKER = 4
    IMAGE_SIZE = (336, 336)

    TRAIN_FILES = STEP2_inpaint10k.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50,95], 
        jpeg_prob=0.3,                  
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-L14-336",
        head_type="cosine_linear2",
        num_classes=2,
        hai_model_name="PE_L_STEP2_inpaint10k_linear2",
        hai_model_ckpt_path=(
            "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear2_20260120_202543/checkpoints/epoch_16.pt"          # 기존의 코드 그대로 들고옴.
        ),
    )
    cfg_save_path = Path(
        "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear2_20260120_202543"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.05,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )

def cosine_step2_linear3() -> ExperimentConfig:
    
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 1e-5
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 5
    EPOCHS_PER_CYCLE = 20
    WARMUP_EPOCHS = 0.5

    # ---- dataset ----
    BATCH_SIZE = 64
    NUM_WORKER = 4
    IMAGE_SIZE = (336, 336)

    TRAIN_FILES = STEP2_inpaint10k.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50,95], 
        jpeg_prob=0.3,                  
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-L14-336",
        head_type="cosine_linear3",
        num_classes=2,
        hai_model_name="PE_L_STEP2_inpaint10k_linear2",
        hai_model_ckpt_path=(
            "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear3_20260120_202658/checkpoints/epoch_20.pt"          # 기존의 코드 그대로 들고옴.
        ),
    )
    cfg_save_path = Path(
        "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear3_20260120_202658/"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.05,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )


def multi_head_PE_L_STEP2_inpaint10k() -> ExperimentConfig:
    
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 1e-5
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 10
    EPOCHS_PER_CYCLE = 20
    WARMUP_EPOCHS = 0.5

    # ---- dataset ----
    BATCH_SIZE = 96
    NUM_WORKER = 4
    IMAGE_SIZE = (336, 336)

    TRAIN_FILES = STEP2_inpaint10k.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50,95], 
        jpeg_prob=0.3,                  
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-L14-336",
        head_type="multi_head_linear2",
        num_classes=2,
        hai_model_name="PE_L_multi_head_linear2",
        encoder_ckpt_path="/SSD4/home/yoosung/HAI/models/PE_L_step2_16_3_backbone/PE_L_best.pt"
    )
    cfg_save_path = Path(
        "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear3_20260120_202658/"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.05,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
        aux_lambda=0.1,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )


def multi_head_PE_L_STEP1() -> ExperimentConfig:
    
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 1e-5
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 10
    EPOCHS_PER_CYCLE = 20
    WARMUP_EPOCHS = 0.5

    # ---- dataset ----
    BATCH_SIZE = 96
    NUM_WORKER = 4
    IMAGE_SIZE = (336, 336)

    TRAIN_FILES = STEP2_inpaint10k.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50,95], 
        jpeg_prob=0.3,                  
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-L14-336",
        head_type="multi_head_linear2",
        num_classes=2,
        hai_model_name="PE_L_step1_16_multi_head_linear2",
        encoder_ckpt_path="/SSD4/home/yoosung/HAI/models/PE_L_step1_16_backbone/PE_L_step1_16epochs.pt"
    )
    cfg_save_path = Path(
        "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear3_20260120_202658/"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.05,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
        aux_lambda=0.1,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )



def multi_head3_PE_L_STEP1() -> ExperimentConfig:
    
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 1e-5
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 10
    EPOCHS_PER_CYCLE = 20
    WARMUP_EPOCHS = 0.5

    # ---- dataset ----
    BATCH_SIZE = 96
    NUM_WORKER = 4
    IMAGE_SIZE = (336, 336)

    TRAIN_FILES = STEP2_inpaint10k.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50,95], 
        jpeg_prob=0.3,                  
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-L14-336",
        head_type="multi_3_head_linear2",
        num_classes=2,
        hai_model_name="PE_L_step1_16_multi_head_linear2",
        encoder_ckpt_path="/SSD4/home/yoosung/HAI/models/PE_L_step1_16_backbone/PE_L_step1_16epochs.pt"
    )
    cfg_save_path = Path(
        "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear3_20260120_202658/"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.05,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
        aux_lambda=0.1,
        aux_lambda2=0.1,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )




def PE_L_transformer_head() -> ExperimentConfig:
    
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 1e-5
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 10
    EPOCHS_PER_CYCLE = 20
    WARMUP_EPOCHS = 0.5

    # ---- dataset ----
    BATCH_SIZE = 64
    NUM_WORKER = 4
    IMAGE_SIZE = (336, 336)

    TRAIN_FILES = STEP2_all.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50,95], 
        jpeg_prob=0.3,                  
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-L14-336",
        head_type="transformerlike_head",
        num_classes=2,
        hai_model_name="PE_L_step1_16_transformer_head",
        encoder_ckpt_path="/SSD4/home/yoosung/HAI/models/PE_L_step1_16_backbone/PE_L_step1_16epochs.pt"
    )
    cfg_save_path = Path(
        "/SSD4/home/yoosung/HAI/runs/PE_L_STEP1_cosine_linear3_20260120_202658/"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.05,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
        aux_lambda=0.0,
        aux_lambda2=0.0,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )



def PE_G_transformer_head() -> ExperimentConfig:
    
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True

    # ---- optimization ----
    BASE_LR = 1e-5
    MIN_LR = 1e-5
    WEIGHT_DECAY = 0.0
    BETAS = (0.9, 0.999)

    EPOCHS = 10
    EPOCHS_PER_CYCLE = 20
    WARMUP_EPOCHS = 0.5

    # ---- dataset ----
    BATCH_SIZE = 8
    NUM_WORKER = 4
    IMAGE_SIZE = (448, 448)

    TRAIN_FILES = STEP2_all.train

    AUG_CFG = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=10,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.1,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50,95], 
        jpeg_prob=0.3,                  
    )

    DATALOADER_CFG = C.DataloaderConfig(
        train_files=TRAIN_FILES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKER,
        augmentations=AUG_CFG,
        image_size=IMAGE_SIZE,
    )

    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-G14-448",
        head_type="transformerlike_head",
        num_classes=2,
        hai_model_name="PE_L_step1_16_transformer_head",
        encoder_ckpt_path="/SSD4/home/yoosung/HAI/models/PE_G_step1_15_backbone/PE_G_step1_15epochs.pt"
    )
    cfg_save_path = Path(
        "/SSD4/home/yoosung/HAI/models/PE_G_step1_15_backbone"
    )

    LORA_CFG_STEP = HAILoRAConfig(
        target_modules=["attn.out_proj", "mlp.c_proj"],
        rank=8,
        alpha=16,
        dropout=0.1,
        bias="none",
        use_rslora=False,
        use_dora=False,
    )

    TRAIN_POLICY_STEP = HAITrainPolicy(
        freeze_backbone=True,
        unfreeze_layers=["ln_pre", "ln_post", "ln_1", "ln_2"],
    )

    LOSS_CFG = C.Loss(
        ce_labels=1.0,
        label_smoothing=0.05,
        uniformity=0.0,
        real_alignment_labels=0.0,
        fake_alignment_labels=0.0,
        aux_lambda=0.0,
        aux_lambda2=0.0,
    )

    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )


# ---------------------------------------------------------
# Registry: 이름 -> 생성함수
# ---------------------------------------------------------
EXPERIMENTS: Dict[str, callable] = {
    "step1_case1_linear": step1_case1_linear,
    "step1_case2_linear2": step1_case2_linear2,
    "step1_case2_linear3": step1_case2_linear3,
    "base_step2_linear1" : base_step2_linear1,
    "base_step2_linear2" : base_step2_linear2,
    "step1_cosine_linear3" : step1_cosine_linear3,
    "step1_cosine_linear2" : step1_cosine_linear2,
    "step1_G_linear2" : step1_G_linear2,
    "step2_G_linear2" : step2_G_linear2,
    "step3_G_linear2" : step3_G_linear2,
    "step1_embedding_linear1" :step1_embedding_linear1,
    "step1_embedding_linear2" : step1_embedding_linear2,
    "cosine_step2_linear2" : cosine_step2_linear2,
    "cosine_step2_linear3" : cosine_step2_linear3,
    "multi_head_PE_L_STEP2_inpaint10k" : multi_head_PE_L_STEP2_inpaint10k,
    "multi_head_PE_L_STEP1" : multi_head_PE_L_STEP1,
    "multi_head3_PE_L_STEP1" :multi_head3_PE_L_STEP1,
    "PE_L_transformer_head" : PE_L_transformer_head,
    "PE_G_transformer_head" : PE_G_transformer_head,
}


def get_experiment(name: str) -> ExperimentConfig:
    if name not in EXPERIMENTS:
        available = ", ".join(sorted(EXPERIMENTS.keys()))
        raise KeyError(f"Unknown experiment: {name}. Available: {available}")
    return EXPERIMENTS[name]()



