from .. import config as C
from ..config import Config
from src.utils import files, logger

experiments = {
    "gend_ffyt_ffact_val": [
        Config(
            # Backbone (GenD 핵심)
            backbone=C.Backbone.PerceptionEncoder_L_p14_336,
            freeze_feature_extractor=True,
            backbone_args=C.BackboneArgs(img_size=336),
            # checkpoint="/home/jeongyuseong/바탕화면/forgery/HAI/models/models--yermandy--GenD_PE_L",
            # 🔥 GenD 논문 핵심: LayerNorm만 학습
            unfreeze_layers=[
                "pre_layrnorm",
                "layer_norm1",
                "layer_norm2",
                "post_layernorm",
            ],

            # 🔥 Head 명시 (Linear Probe)
            head=C.Head.Linear2,
            num_classes=2,
            num_sources=6,   # 추가 

            # 🔥 최소한의 분류 loss는 반드시 필요
            loss=C.Loss(
                ce_labels=1.0,
            ),
            augmentations = C.Augmentations(
                random_horizontal_flip=0.5,
                random_affine_degrees=0,          # 제거
                random_affine_translate=None,
                random_affine_scale=None,
                gaussian_blur_prob=0.05,          # 줄이기
                gaussian_blur_kernel_size=7,
                gaussian_blur_sigma=[0.1, 1.0],   # 상한 낮추기
                color_jitter_brightness=0.0,      # 제거
                color_jitter_contrast=0.0,        # 제거
                jpeg_quality=[50, 100],           # 하한 올리기
                resize=None,
            ),

            # Dataset split (의도 유지)
            trn_files=files.DIFF.train,
            val_files=files.FF_actor.val,
            tst_files=[],  # test는 run_exp에서 override

            # Optimization
            batch_size=2,
            mini_batch_size=2,
            lr=3e-4,
            lr_scheduler="cosine",
            warmup_epochs=1,
            max_epochs=51,

            # Run / logging
            run_dir="runs/rebuttal",
            wandb=True,
            wandb_tags=["rebuttal", "diff", "ff_actor_val"],
        )
    ],
    "example-training": [
        Config(
            backbone=C.Backbone.CLIP_L_14,
            head=C.Head.Linear,
            unfreeze_layers=["pre_layrnorm", "layer_norm1", "layer_norm2", "post_layernorm"],
            loss=C.Loss(ce_labels=1.0),
            run_dir="runs/example",
            trn_files=[
                "config/datasets/FF/test/DF.txt",
                "config/datasets/FF/test/F2F.txt",
                "config/datasets/FF/test/FS.txt",
                "config/datasets/FF/test/NT.txt",
                "config/datasets/FF/test/real.txt",
            ],
            val_files=[
                "config/datasets/FF/test/DF.txt",
                "config/datasets/FF/test/F2F.txt",
                "config/datasets/FF/test/FS.txt",
                "config/datasets/FF/test/NT.txt",
                "config/datasets/FF/test/real.txt",
            ],
            tst_files=[
                "config/datasets/CDFv2/test/Celeb-real.txt",
                "config/datasets/CDFv2/test/Celeb-synthesis.txt",
                "config/datasets/CDFv2/test/YouTube-real.txt",
            ],
            batch_size=2,
            mini_batch_size=2,
            max_epochs=1,
            wandb=False,
            devices=[0],
        )
    ],
    "example-test": [
        Config(
            run_dir="runs/test",
            tst_files=[
                "config/datasets/CDFv2/test/Celeb-real.txt",
                "config/datasets/CDFv2/test/Celeb-synthesis.txt",
                "config/datasets/CDFv2/test/YouTube-real.txt",
            ],
            batch_size=128,
            mini_batch_size=128,
            wandb=False,
            devices=[0],
        )
    ],
    "GenD_CLIP--CDFv2-example": [
        Config(
            run_dir="runs/test",
            tst_files=[
                "config/datasets/CDFv2/test/Celeb-real.txt",
                "config/datasets/CDFv2/test/Celeb-synthesis.txt",
                "config/datasets/CDFv2/test/YouTube-real.txt",
            ],
            checkpoint="yermandy/GenD_CLIP_L_14",
            max_epochs=1,
            wandb=False,
            devices=[0],
        )
    ],
    "GenD_PE--CDFv2-example": [
        Config(
            run_dir="runs/test",
            tst_files=[
                "config/datasets/CDFv2/test/Celeb-real.txt",
                "config/datasets/CDFv2/test/Celeb-synthesis.txt",
                "config/datasets/CDFv2/test/YouTube-real.txt",
            ],
            checkpoint="yermandy/GenD_PE_L",
            max_epochs=1,
            wandb=False,
            devices=[0],
        )
    ],
    "GenD_DINO--CDFv2-example": [
        Config(
            run_dir="runs/test",
            tst_files=[
                "config/datasets/CDFv2/test/Celeb-real.txt",
                "config/datasets/CDFv2/test/Celeb-synthesis.txt",
                "config/datasets/CDFv2/test/YouTube-real.txt",
            ],
            checkpoint="yermandy/GenD_DINOv3_L",
            max_epochs=1,
            wandb=False,
            devices=[0],
        )
    ],
}
