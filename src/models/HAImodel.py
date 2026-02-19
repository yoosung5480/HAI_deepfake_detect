# src/models/HAImodel.py

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Sequence

import os
import torch
import torch.nn as nn

from src.heads.head import HeadOutput
from src.config import HAITrainPolicy, HAILoRAConfig
import src.config as C

from src.encoders import pe
import src.heads.head  as H
import yaml
from pathlib import Path


def load_hai_run_config(run_dir: str | Path) -> dict:
    """
    run_dir/config.yaml을 읽어서 raw dict 반환
    """
    run_dir = Path(run_dir)
    cfg_path = run_dir / "config.yaml"

    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not found in {run_dir}")

    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    return cfg

def parse_hai_configs_from_yaml(cfg: dict):
    """
    yaml dict → HAIModelConfig / HAITrainPolicy / HAILoRAConfig
    """
    model_cfg = C.HAIModelConfig(**cfg["model_cfg"])

    train_policy = None
    if "train_policy" in cfg and cfg["train_policy"] is not None:
        train_policy = HAITrainPolicy(**cfg["train_policy"])

    lora_cfg = None
    if "lora_cfg" in cfg and cfg["lora_cfg"] is not None:
        lora_cfg = HAILoRAConfig(**cfg["lora_cfg"])

    return model_cfg, train_policy, lora_cfg

# ============================================================
# HAI Model
# ============================================================

class HAI(nn.Module):
    """
    HAI Deepfake Detection Model (encoder + head)

    image
      → backbone (PE / CLIP / DINO / etc.)
      → feature vector (B, D)
      → head
      → HeadOutput(logits_labels, l2_embeddings)
    """

    def __init__(
        self,
        backbone: nn.Module,
        head: nn.Module,
        train_policy: Optional[HAITrainPolicy] = None,
        lora: Optional[HAILoRAConfig] = None,
    ):
        super().__init__()

        self.backbone = backbone
        self.head = head

        self.train_policy = train_policy or HAITrainPolicy()
        self.lora_cfg = lora

        # 1. Freeze / unfreeze
        # self._apply_train_policy()

        # 2. Optional LoRA
        # if self.lora_cfg is not None:
        #     self._apply_lora()
    '''
    아직 checkpoint를 로드하지 않았고
    backbone은 순수 PE 모델
    그런데 _apply_lora()가 실행되면서
    backbone → PeftModel로 래핑됨
    module name / state_dict 구조 변경
    그럼으로, 여기서는 _apply_lora() 메서드 실행 x
    
    '''
    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------
    def forward(self, x: torch.Tensor) -> HeadOutput:
        feats = self.backbone(x)   # (B, D) — PE-Core 기준
        return self.head(feats)

    # --------------------------------------------------------
    # Trainable parameters control
    # --------------------------------------------------------
    def _apply_train_policy(self):
        """
        backbone / head의 requires_grad 설정
        """
        # Head는 항상 학습
        self.head.requires_grad_(True)

       # 1. backbone 전체 freeze
        if self.train_policy.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # 2. 지정한 layer만 unfreeze (module 기준)
        for module_name, module in self.backbone.named_modules():
            if any(key in module_name for key in self.train_policy.unfreeze_layers):
                for p in module.parameters(recurse=False):
                    p.requires_grad = True

    def trainable_parameters(self) -> List[str]:
        return [n for n, p in self.named_parameters() if p.requires_grad]

    # --------------------------------------------------------
    # LoRA
    # --------------------------------------------------------
    def _apply_lora(self):
        try:
            from peft import get_peft_model, LoraConfig
        except ImportError as e:
            raise RuntimeError(
                "LoRA를 사용하려면 peft가 설치되어 있어야 합니다."
            ) from e

        # 기존 trainable 파라미터 보존
        prev_trainable = {
            n for n, p in self.backbone.named_parameters() if p.requires_grad
        }

        cfg = self.lora_cfg
        peft_cfg = LoraConfig(
            target_modules=list(cfg.target_modules),
            r=cfg.rank,
            lora_alpha=cfg.alpha,
            lora_dropout=cfg.dropout,
            bias=cfg.bias,
            use_rslora=cfg.use_rslora,
            use_dora=cfg.use_dora,
        )

        self.backbone = get_peft_model(self.backbone, peft_cfg)

        # 기존 trainable 유지
        for n, p in self.backbone.named_parameters():
            if n in prev_trainable:
                p.requires_grad = True

        # --------------------------------------------------------
    # Checkpoint helpers (YOLO-style, path-based)
    # --------------------------------------------------------
    def save(self, save_path: str) -> None:
        """
        모델 가중치를 지정된 경로에 저장한다.

        저장 포맷:
        {
            "backbone": backbone.state_dict(),
            "head": head.state_dict(),
        }

        Args:
            save_path (str): *.pt 파일 경로
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        state = {
            "backbone": self.backbone.state_dict(),
            "head": self.head.state_dict(),
        }

        torch.save(state, save_path)

    def load(self, model_path: str, strict: bool = True) -> None:
        """
        지정된 경로의 체크포인트를 로드한다.

        지원 포맷:
        1) { "backbone": ..., "head": ... }
        2) { "model": { "backbone": ..., "head": ... } }
        3) legacy: 전체 state_dict (가능한 범위 내에서)

        Args:
            model_path (str): *.pt 파일 경로
            strict (bool): state_dict strict 옵션
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Checkpoint not found: {model_path}")

        state = torch.load(model_path, map_location="cpu")

        # YOLO / ultralytics 스타일
        if isinstance(state, dict) and "model" in state:
            state = state["model"]

        # 정상 포맷
        if isinstance(state, dict) and "backbone" in state and "head" in state:
            self.backbone.load_state_dict(state["backbone"], strict=strict)
            self.head.load_state_dict(state["head"], strict=strict)
            return

        # fallback: legacy 전체 state_dict
        missing, unexpected = self.load_state_dict(state, strict=False)

        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Strict loading failed.\n"
                f"Missing keys: {missing}\n"
                f"Unexpected keys: {unexpected}"
            )

def build_hai_model_from_config(
    cfg: C.HAIModelConfig,
    train_policy=None,
    lora_config=None,
) -> HAI:
    """
    HAI 모델 빌더 (확장형)
    아키텍쳐만 config에서 읽어와서 반환한다.
    incremental 훈련을 위해서는 다시 model.load() 과정이 필요하다.
    load 책임은 이 api에 있지 않다.
    -> load_hai_model_from_run 에 load책임이 있다.

    """

    # --------------------------------------------------------
    # 0. Backbone 생성 (항상 필요)
    # --------------------------------------------------------
    backbone = pe.VisionTransformer.from_config(
        name=cfg.encoder_name,
        pretrained=True,        #  False->True로바꿈.
    )

    feat_dim = backbone.output_dim  # e.g. 1280

    # --------------------------------------------------------
    # 1. Head 생성 (항상 구조는 필요)
    # --------------------------------------------------------
    if cfg.head_type == "linear":
        head = H.LinearProbe(
            input_dim=feat_dim,
            num_classes=cfg.num_classes,
            normalize_inputs=True,
            detach_classifier_inputs=False
        )
    elif cfg.head_type == "linear2":
        head = H.LinearProbe2(
            input_dim=feat_dim,
            num_classes=cfg.num_classes,
            normalize_inputs=True,
            detach_classifier_inputs=False
        )
    elif cfg.head_type == "linear3":
        head = H.LinearProbe3(
            input_dim=feat_dim,
            num_classes=cfg.num_classes,
            normalize_inputs=True,
            detach_classifier_inputs=False
        )
    elif cfg.head_type == "cosine_linear2":
        head = H.CosineLinearProbe2(
            input_dim=feat_dim,
            num_classes=cfg.num_classes,
            normalize_inputs=True,
            detach_classifier_inputs=False
        )
    elif cfg.head_type == "cosine_linear3":
        head = H.CosineLinearProbe3(
            input_dim=feat_dim,
            num_classes=cfg.num_classes,
            normalize_inputs=True,
            detach_classifier_inputs=False
        )
    elif cfg.head_type == "embed_mlp3_linear":
        head = H.EmbedMLP3_Linear(
            input_dim=feat_dim,
            num_classes=cfg.num_classes,
            normalize_inputs=True,
            detach_classifier_inputs=False,
        )
    elif cfg.head_type == "embed_mlp3_linear2":
        head = H.EmbedMLP3_Linear2(
            input_dim=feat_dim,
            num_classes=cfg.num_classes,
            normalize_inputs=True,
            detach_classifier_inputs=False,
        )
    elif cfg.head_type == "multi_head_linear2":
        head = H.MultiHeadLinear2(
            input_dim=feat_dim,
            num_classes=cfg.num_classes,
            normalize_inputs=True,
            detach_classifier_inputs=False,
        )        
    elif cfg.head_type == "multi_3_head_linear2":
        head = H.Multi3HeadLinear2(
            input_dim=feat_dim,
            num_classes=cfg.num_classes,
            normalize_inputs=True,
            detach_classifier_inputs=False,
        )
    elif cfg.head_type == "transformerlike_head":
        head = H.TransformerHead(
            input_dim=feat_dim,
            num_classes=cfg.num_classes,
            normalize_inputs=True,
            detach_classifier_inputs=False,
        )
    else:
        raise ValueError(f"Unknown head_type: {cfg.head_type}")

    # --------------------------------------------------------
    # 2. HAI 모델 인스턴스 생성
    #    (❗ 여기서는 train_policy / LoRA 적용하지 않음)
    # --------------------------------------------------------
    model = HAI(
        backbone=backbone,
        head=head,
        train_policy=None,
        lora=None,
    )

    # --------------------------------------------------------
    # 7. LoRA 적용 (ckpt 유무와 무관, 항상 마지막)
    # --------------------------------------------------------
    if lora_config is not None:
        model.lora_cfg = lora_config
        print("from : ", lora_config, " lora_config alplied")
        model._apply_lora()
    
    # --------------------------------------------------------
    # 6. Train policy 적용 (freeze / unfreeze)
    # --------------------------------------------------------
    if train_policy is not None:
        model.train_policy = train_policy
        print("from : ", train_policy, " train_policy alplied")
        model._apply_train_policy()

    # --------------------------------------------------------
    # 3. [최우선] HAI 전체 모델 ckpt 로드
    # --------------------------------------------------------
    # if cfg.hai_model_ckpt_path is not None:
    #     if not os.path.exists(cfg.hai_model_ckpt_path):
    #         raise FileNotFoundError(
    #             f"HAI model checkpoint not found: {cfg.hai_model_ckpt_path}"
    #         )
    #     print("from : ", cfg.hai_model_ckpt_path, " weight uploaded")
    #     model.load(cfg.hai_model_ckpt_path, strict=True)

    # # # --------------------------------------------------------
    # # # 4. Encoder ckpt만 있는 경우
    # # # --------------------------------------------------------
    # elif cfg.encoder_ckpt_path is not None:
    #     if not os.path.exists(cfg.encoder_ckpt_path):
    #         raise FileNotFoundError(
    #             f"Encoder checkpoint not found: {cfg.encoder_ckpt_path}"
    #         )
    #     print("from : ", cfg.encoder_ckpt_path, " encoder (only) weight uploaded")
    #     state = torch.load(cfg.encoder_ckpt_path, map_location="cpu")

    #     # YOLO / ultralytics / PE 스타일 대응
    #     if isinstance(state, dict) and "model" in state:
    #         state = state["model"]

    #     # encoder-only checkpoint 대응
    #     model.backbone.load_state_dict(state, strict=True)

    # # --------------------------------------------------------
    # # 5. Head ckpt (선택적, 있으면 로드)
    # # --------------------------------------------------------
    # if cfg.head_model_ckpt_path is not None:
    #     if not os.path.exists(cfg.head_model_ckpt_path):
    #         raise FileNotFoundError(
    #             f"Head checkpoint not found: {cfg.head_model_ckpt_path}"
    #         )

    #     head_state = torch.load(cfg.head_model_ckpt_path, map_location="cpu")
    #     model.head.load_state_dict(head_state, strict=True)
    return model


def load_hai_model_from_run(
    run_dir: str | Path,
    *,
    ckpt_path: str | Path = None,
    strict: bool = True,
) -> HAI:
    """
    runs/xxx/ 디렉토리 하나로부터 HAI 모델을 완전히 복원한다.

    Args:
        run_dir: runs/PE_L_STEP1_xxx
        ckpt_path: None이면 cfg에 명시된 ckpt 사용,
                   있으면 run_dir 기준 상대경로 or 절대경로
        device: "cpu" | "cuda"
        strict: checkpoint strict load 여부
    """
    run_dir = Path(run_dir)

    # 1. config.yaml 로드
    raw_cfg = load_hai_run_config(run_dir)

    # 2. typed config 복원
    model_cfg, train_policy, lora_cfg = parse_hai_configs_from_yaml(raw_cfg)

    # 3. 모델 빌드 (ckpt_path는 아직 적용 X)
    model = build_hai_model_from_config(
        model_cfg,
        train_policy=train_policy,
        lora_config=lora_cfg,
    )

    # 4. checkpoint 로드 (선택)
    if ckpt_path is not None:
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.is_absolute():
            ckpt_path = run_dir / ckpt_path
        print("from : ", ckpt_path, " weight uploaded")
        model.load(str(ckpt_path), strict=strict)
    return model
