from dataclasses import dataclass
from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Outputs
# =========================================================
@dataclass
class HeadOutput:
    # === 기존 ===
    logits_labels: torch.Tensor | None = None   # main / aux 공통
    l2_embeddings: torch.Tensor | None = None
    head_embeddings: torch.Tensor | None = None

    # === 추가 (모두 optional) ===
    aux_logits: torch.Tensor | None = None
    aux_embeddings: torch.Tensor | None = None
    aux_loss_terms: dict | None = None

    # === 추가 (모두 optional) ===
    aux_logits2: torch.Tensor | None = None
    aux_embeddings2: torch.Tensor | None = None
    aux_loss_terms2: dict | None = None


# =========================================================
# Gradient / Detach Policy
# =========================================================
@dataclass
class HeadGradientPolicy:
    """
    각 head는 고유의 gradient policy를 가질 수 있다.

    - classifierPolicy: classifier 경로에서 어떤 모듈을 학습 대상으로 둘지 명시
        예) ["classifier"]            -> classifier만 학습 (backbone detach)
        예) ["backbone", "classifier"]-> backbone + classifier 학습 (detach 안 함)

    - embedPolicy: embed(임베딩) 경로에서 어떤 모듈을 학습 대상으로 둘지 명시
        예) ["embed"]                -> embed만 학습 (backbone detach)
        예) ["backbone", "embed"]    -> backbone + embed 학습 (detach 안 함)

    NOTE:
    - 이 Policy는 "어디를 detach할지"를 head.py 내부에서 일관되게 결정하기 위한 장치다.
    - 외부 호출부 API 혼동을 막기 위해, head 내부에서 default policy를 자체 생성한다.
    """
    classifierPolicy: Optional[List[str]] = None
    embedPolicy: Optional[List[str]] = None


def _detach_if_needed(x: torch.Tensor, policy: Optional[List[str]]) -> torch.Tensor:
    """
    policy에 'backbone'이 포함되지 않으면, backbone으로의 gradient를 끊기 위해 detach한다.
    - policy가 None이면: 해당 경로 자체가 없거나(policy 미사용), 기본적으로 detach하지 않음.
    """
    if policy is None:
        return x
    return x if ("backbone" in policy) else x.detach()


def _default_policy_from_flags(
    detach_classifier_inputs: bool,
    detach_for_embedding: bool | None,
    has_embed_path: bool,
) -> HeadGradientPolicy:
    """
    기존 flag 기반 동작을 그대로 보존하기 위한 기본 policy 생성기.
    """
    classifier_policy = ["classifier","backbone", "embed"] if detach_classifier_inputs else ["backbone", "classifier"]

    embed_policy = None
    if has_embed_path:
        # detach_for_embedding=True  -> backbone detach (embed만 학습)
        # detach_for_embedding=False -> backbone + embed 학습
        if detach_for_embedding is None:
            detach_for_embedding = True  # embed path가 있을 때 기본값(네 기존 의도)
        embed_policy = ["embed"] if detach_for_embedding else ["backbone", "embed"]

    return HeadGradientPolicy(
        classifierPolicy=classifier_policy,
        embedPolicy=embed_policy,
    )


# =========================================================
# Heads
# =========================================================
class LinearProbe(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes,
        normalize_inputs: bool = False,
        detach_classifier_inputs: bool = False,  # 원래 기본 유지
        detach_policy: Optional[HeadGradientPolicy] = None,  # ✅ 추가 (옵션, fan-in 최소)
    ):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        self.normalize_inputs = normalize_inputs
        self.detach_classifier_inputs = detach_classifier_inputs  # 기존 API 유지

        # ✅ policy 통일 (embed path 없음)
        self.grad_policy = detach_policy or _default_policy_from_flags(
            detach_classifier_inputs=detach_classifier_inputs,
            detach_for_embedding=None,
            has_embed_path=False,
        )

    def forward(self, x: torch.Tensor, **kwargs) -> HeadOutput:
        l2_embeddings = F.normalize(x, p=2, dim=1)

        if self.normalize_inputs:
            x = l2_embeddings

        # classifier 경로 detach 정책 적용
        x_cls = _detach_if_needed(x, self.grad_policy.classifierPolicy)
        logits = self.linear(x_cls)

        return HeadOutput(logits_labels=logits, l2_embeddings=l2_embeddings)


class LinearProbe2(nn.Module):
    """
    2-layer linear probe head
    """
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int | None = None,
        normalize_inputs: bool = False,
        detach_classifier_inputs: bool = False,  # ✅ 기존 API 유지 (원래 코드에 있던 변수 참조 오류 수정)
        detach_policy: Optional[HeadGradientPolicy] = None,      # ✅ 옵션 추가
    ):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = input_dim // 2

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

        self.normalize_inputs = normalize_inputs
        self.detach_classifier_inputs = detach_classifier_inputs

        self.grad_policy = detach_policy or _default_policy_from_flags(
            detach_classifier_inputs=detach_classifier_inputs,
            detach_for_embedding=None,
            has_embed_path=False,
        )

    def forward(self, x: torch.Tensor, **kwargs) -> HeadOutput:
        l2_embeddings = F.normalize(x, p=2, dim=1)

        if self.normalize_inputs:
            x = l2_embeddings

        x_cls = _detach_if_needed(x, self.grad_policy.classifierPolicy)

        h = self.fc1(x_cls)
        h = self.act(h)
        logits = self.fc2(h)

        return HeadOutput(logits_labels=logits, l2_embeddings=l2_embeddings)


class LinearProbe3(nn.Module):
    """
    3-layer linear probe head
    """
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int | None = None,
        normalize_inputs: bool = False,
        detach_classifier_inputs: bool = False,
        detach_policy: Optional[HeadGradientPolicy] = None,
    ):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = input_dim // 2

        self.linear = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

        self.normalize_inputs = normalize_inputs
        self.detach_classifier_inputs = detach_classifier_inputs

        self.grad_policy = detach_policy or _default_policy_from_flags(
            detach_classifier_inputs=detach_classifier_inputs,
            detach_for_embedding=None,
            has_embed_path=False,
        )

    def forward(self, x: torch.Tensor, **kwargs) -> HeadOutput:
        l2_embeddings = F.normalize(x, p=2, dim=1)

        if self.normalize_inputs:
            x = l2_embeddings

        x_cls = _detach_if_needed(x, self.grad_policy.classifierPolicy)
        logits = self.linear(x_cls)

        return HeadOutput(logits_labels=logits, l2_embeddings=l2_embeddings)


class CosineLinearProbe2(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int | None = None,
        normalize_inputs: bool = False,
        detach_classifier_inputs: bool = False,
        scale: float = 30.0,
        detach_policy: Optional[HeadGradientPolicy] = None,
    ):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = input_dim // 2

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, num_classes, bias=False)

        self.normalize_inputs = normalize_inputs
        self.detach_classifier_inputs = detach_classifier_inputs
        self.scale = scale

        self.grad_policy = detach_policy or _default_policy_from_flags(
            detach_classifier_inputs=detach_classifier_inputs,
            detach_for_embedding=None,
            has_embed_path=False,
        )

    def forward(self, x: torch.Tensor, **kwargs) -> HeadOutput:
        l2_embeddings = F.normalize(x, p=2, dim=1)

        if self.normalize_inputs:
            x = l2_embeddings

        x_cls = _detach_if_needed(x, self.grad_policy.classifierPolicy)

        h = self.fc1(x_cls)
        h = self.act(h)

        h = F.normalize(h, dim=1)
        w = F.normalize(self.fc2.weight, dim=1)
        logits = self.scale * (h @ w.t())

        return HeadOutput(logits_labels=logits, l2_embeddings=l2_embeddings)


class CosineLinearProbe3(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int | None = None,
        normalize_inputs: bool = False,
        detach_classifier_inputs: bool = False,
        scale: float = 30.0,
        detach_policy: Optional[HeadGradientPolicy] = None,
    ):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = input_dim // 2

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act1 = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act2 = nn.GELU()
        self.fc3 = nn.Linear(hidden_dim, num_classes, bias=False)

        self.normalize_inputs = normalize_inputs
        self.detach_classifier_inputs = detach_classifier_inputs
        self.scale = scale

        self.grad_policy = detach_policy or _default_policy_from_flags(
            detach_classifier_inputs=detach_classifier_inputs,
            detach_for_embedding=None,
            has_embed_path=False,
        )

    def forward(self, x: torch.Tensor, **kwargs) -> HeadOutput:
        l2_embeddings = F.normalize(x, p=2, dim=1)

        if self.normalize_inputs:
            x = l2_embeddings

        x_cls = _detach_if_needed(x, self.grad_policy.classifierPolicy)

        h = self.fc1(x_cls)
        h = self.act1(h)
        h = self.fc2(h)
        h = self.act2(h)

        h = F.normalize(h, dim=1)
        w = F.normalize(self.fc3.weight, dim=1)
        logits = self.scale * (h @ w.t())

        return HeadOutput(logits_labels=logits, l2_embeddings=l2_embeddings)


class EmbedMLP3_Linear(nn.Module):
    """
    Embedding + classifier head (single head abstraction)
    embedding:
        (B, 1024) -> (B, 512) -> (B, 256) -> (B, 128)
    classifier:
        (B, 128) -> (B, C)   (cosine)
    """
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        normalize_inputs: bool = False,
        detach_classifier_inputs: bool = False,  # 기존 API 유지
        detach_for_embedding: bool = True,       # 기존 기본값 유지
        scale: float = 30.0,
        detach_policy: Optional[HeadGradientPolicy] = None,  # ✅ 옵션 추가
    ):
        super().__init__()
        self.scale = scale

        self.embed = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Linear(input_dim // 2, input_dim // 4),
            nn.GELU(),
            nn.Linear(input_dim // 4, input_dim // 8),
        )

        self.fc1 = nn.Linear(input_dim // 8, num_classes)

        self.normalize_inputs = normalize_inputs
        self.detach_classifier_inputs = detach_classifier_inputs
        self.detach_for_embedding = detach_for_embedding

        # ✅ policy 통일 (embed path 있음)
        self.grad_policy = detach_policy or _default_policy_from_flags(
            detach_classifier_inputs=detach_classifier_inputs,
            detach_for_embedding=detach_for_embedding,
            has_embed_path=True,
        )
    
    #### after 
    def forward(self, x: torch.Tensor, **kwargs) -> HeadOutput:
        l2_embeddings = F.normalize(x, p=2, dim=1)

        if self.normalize_inputs:
            x = l2_embeddings
        # embed 경로: 기존 detach_for_embedding 의미를 policy로 흡수
        x_emb = _detach_if_needed(x, self.grad_policy.embedPolicy)
        z = self.embed(x_emb)
        z_norm = F.normalize(z, p=2, dim=1)

        # cosine classifier uses h (표현은 유지)
        h = z_norm
        h = _detach_if_needed(h, self.grad_policy.classifierPolicy)
        # w = F.normalize(self.fc1.weight, dim=1)
        # logits = self.scale * (h @ w.t())
        logits = self.fc1(h)

        return HeadOutput(
            logits_labels=logits,
            l2_embeddings=l2_embeddings,
            head_embeddings=z_norm,
        )
    
class EmbedMLP3_Linear2(nn.Module):
    """
    Embedding + 2-layer classifier head
    """
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
        normalize_inputs: bool = False,
        detach_classifier_inputs: bool = False,  # 기존 API 유지
        detach_for_embedding: bool = True,       # 기존 기본값 유지
        scale: float = 30.0,
        detach_policy: Optional[HeadGradientPolicy] = None,  # ✅ 옵션 추가
    ):
        super().__init__()
        self.scale = scale

        self.embed = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Linear(input_dim // 2, input_dim // 4),
            nn.GELU(),
            nn.Linear(input_dim // 4, input_dim // 8),
        )

        self.fc1 = nn.Linear(input_dim // 8, hidden_dim)  # (주의) 기존 코드 유지
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, num_classes, bias=False)

        self.normalize_inputs = normalize_inputs
        self.detach_classifier_inputs = detach_classifier_inputs
        self.detach_for_embedding = detach_for_embedding

        self.grad_policy = detach_policy or _default_policy_from_flags(
            detach_classifier_inputs=detach_classifier_inputs,
            detach_for_embedding=detach_for_embedding,
            has_embed_path=True,
        )

    def forward(self, x: torch.Tensor, **kwargs) -> HeadOutput:
        l2_embeddings = F.normalize(x, p=2, dim=1)

        if self.normalize_inputs:
            x = l2_embeddings

        x_emb = _detach_if_needed(x, self.grad_policy.embedPolicy)

        z = self.embed(x_emb)
        z_norm = F.normalize(z, p=2, dim=1)

        # classifier MLP (기존 구조 유지)
        h = z_norm
        h = _detach_if_needed(h, self.grad_policy.classifierPolicy)
        h = self.fc1(z_norm)
        h = self.act(h)
        logits = self.fc2(h)
        # w = F.normalize(self.fc2.weight, dim=1)
        # h = F.normalize(h, dim=1)
        # logits = self.scale * (h @ w.t())

        return HeadOutput(
            logits_labels=logits,
            l2_embeddings=l2_embeddings,
            head_embeddings=z_norm,
        )

class MultiHeadLinear2(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        aux_out_dim: int = 1,
        normalize_inputs: bool = False,
        detach_classifier_inputs: bool = False,
        main_detach_policy: HeadGradientPolicy | None = None,
        aux_detach_policy: HeadGradientPolicy | None = None,
    ):
        super().__init__()

        self.main_head = LinearProbe2(
            input_dim=input_dim,
            num_classes=num_classes,
            detach_policy=main_detach_policy,
            normalize_inputs=normalize_inputs,
            detach_classifier_inputs=detach_classifier_inputs
        )

        self.aux_head = LinearProbe2(
            input_dim=input_dim,
            num_classes=aux_out_dim,
            detach_policy=aux_detach_policy,
            normalize_inputs=normalize_inputs,
            detach_classifier_inputs=detach_classifier_inputs
        )

    def forward(self, x: torch.Tensor, **kwargs) -> HeadOutput:
        out_main = self.main_head(x)
        out_aux  = self.aux_head(x)

        return HeadOutput(
            logits_labels=out_main.logits_labels,
            l2_embeddings=out_main.l2_embeddings,
            aux_logits=out_aux.logits_labels,
        )




class Multi3HeadLinear2(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        aux_out_dim: int = 1,
        normalize_inputs: bool = False,
        detach_classifier_inputs: bool = False,
        main_detach_policy: HeadGradientPolicy | None = None,
        aux_detach_policy: HeadGradientPolicy | None = None,
    ):
        super().__init__()

        self.main_head = LinearProbe2(
            input_dim=input_dim,
            num_classes=num_classes,
            detach_policy=main_detach_policy,
            normalize_inputs=normalize_inputs,
            detach_classifier_inputs=detach_classifier_inputs
        )

        self.aux_head1 = LinearProbe2(
            input_dim=input_dim,
            num_classes=aux_out_dim,
            detach_policy=aux_detach_policy,
            normalize_inputs=normalize_inputs,
            detach_classifier_inputs=detach_classifier_inputs
        )

        self.aux_head2 = LinearProbe2(
            input_dim=input_dim,
            num_classes=aux_out_dim,
            detach_policy=aux_detach_policy,
            normalize_inputs=normalize_inputs,
            detach_classifier_inputs=detach_classifier_inputs
        )
        
    def forward(self, x: torch.Tensor, **kwargs) -> HeadOutput:
        out_main = self.main_head(x)
        out_aux1  = self.aux_head1(x)
        out_aux2 = self.aux_head2(x)

        return HeadOutput(
            logits_labels=out_main.logits_labels,
            l2_embeddings=out_main.l2_embeddings,
            aux_logits=out_aux1.logits_labels,
            aux_logits2=out_aux2.logits_labels,
        )




class SwiGLUMixerBlock(nn.Module):
    """
    Lightweight mixer block (tokenization 없이 벡터 그대로)
    - input:  (B, d)
    - output: (B, d)

    y = W_out( SiLU(W_g(x)) * W_v(x) )
    """
    def __init__(self, dim: int, expansion: int = 4):
        super().__init__()
        hidden = dim * expansion
        self.gate = nn.Linear(dim, hidden)
        self.value = nn.Linear(dim, hidden)
        self.out = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = F.silu(self.gate(x))
        v = self.value(x)
        return self.out(g * v)


class TransformerHead(nn.Module):
    """
    ✅ 최종 합의 아키텍처로 재구현 (Single-head, CE-only 용도)

    x ∈ R^1280
    h = LN(x)

    b = Linear(1280 → 512) + GELU
    b = Linear(512 → 128)              # baseline (B, 128)

    y = Mixer(b)                       # lightweight, 1-block only (SwiGLU)

    out = b + y
    logits = Linear(128 → C)

    ----
    요구사항:
    - LinearProbe와 동일한 입력/출력 패턴 유지 (HeadOutput)
    - 기존 파라미터(num_heads, dropout, normalize_inputs 등)는 "안쓰여도" 유지
    - detach policy 체계 유지
    """
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_heads: int = 4,              # (유지) 현재 구현에서는 사용하지 않음
        dropout: float = 0.0,            # (유지) 현재 구현에서는 사용하지 않음
        normalize_inputs: bool = False,
        detach_classifier_inputs: bool = False,     # LinearProbe 계열과 통일
        detach_policy: Optional[HeadGradientPolicy] = None,  # 통일
        # 아래는 확장 여지(기본값으로 고정 운용)
        proj_dim1: int = 512,
        proj_dim2: int = 128,
        mixer_expansion: int = 4,
    ):
        super().__init__()

        # --- API 유지용 멤버 (경고/unused 방지) ---
        self.num_heads = num_heads
        self.dropout = dropout

        self.normalize_inputs = normalize_inputs
        self.detach_classifier_inputs = detach_classifier_inputs

        # ✅ policy 통일 (embed path 없음)
        self.grad_policy = detach_policy or _default_policy_from_flags(
            detach_classifier_inputs=detach_classifier_inputs,
            detach_for_embedding=None,
            has_embed_path=False,
        )

        # --- architecture ---
        self.ln = nn.LayerNorm(input_dim)

        self.proj = nn.Sequential(
            nn.Linear(input_dim, proj_dim1),
            nn.GELU(),
            nn.Linear(proj_dim1, proj_dim2),
        )

        # Mixer는 "delta"만 만들도록 1-block
        self.mixer = SwiGLUMixerBlock(dim=proj_dim2, expansion=mixer_expansion)

        self.cls = nn.Linear(proj_dim2, num_classes)

    def forward(self, x: torch.Tensor, **kwargs) -> HeadOutput:
        """
        x: (B, input_dim)
        """
        # (기존 헤드들과 동일) l2_embeddings는 원본 x 기반으로 산출
        l2_embeddings = F.normalize(x, p=2, dim=1)

        if self.normalize_inputs:
            x = l2_embeddings

        # classifier 경로 detach 정책 적용
        x_cls = _detach_if_needed(x, self.grad_policy.classifierPolicy)

        # h = LN(x)
        h = self.ln(x_cls)

        # baseline projection b: (B, 128)
        b = self.proj(h)

        # delta y: (B, 128)
        y = self.mixer(b)

        # residual in same space
        out = b + y

        logits = self.cls(out)

        return HeadOutput(
            logits_labels=logits,
            l2_embeddings=l2_embeddings,
            head_embeddings=out,
        )
