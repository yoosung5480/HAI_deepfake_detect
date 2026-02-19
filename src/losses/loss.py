from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import Loss as LossConfig
from src.losses.unifalign import alignment
from src.losses.supcon import supconloss






@dataclass
class LossInputs:
    logits_labels: None | torch.Tensor = None
    labels: None | torch.Tensor = None
    l2_embeddings: None | torch.Tensor = None
    head_embeddings: None | torch.Tensor = None 
    # === multi-head (optional) ===
    is_diff: None | torch.Tensor = None        # (B,) 0/1
    aux_logits: None | torch.Tensor = None     # (B, 1) or (B,)


    # === multi-head (optional) === (추가부분)
    is_reenact: None | torch.Tensor = None        # (B,) 0/1
    aux_logits2: None | torch.Tensor = None     # (B, 1) or (B,)
 

@dataclass
class LossOutputs:
    ce_labels: None | float = None
    alignment_real: None | float = None
    alignment_fake: None | float = None
    alignment_total: None | float = None
    supcon: None | float = None
    # === multi-head ===
    aux_loss: None | float = None

    # === multi-head ===
    aux2_loss: None | float = None


    total: torch.Tensor | int = 0




# def alignment(
#     embeddings: torch.Tensor,
#     labels: torch.Tensor | None = None,
#     alpha: float = 2,
# ):
#     """
#     O(N) label-aware alignment loss.
#     - Each sample participates in at least one pair
#     - No duplicate / symmetric pairs
#     - Memory complexity: O(N)

#     embeddings: [N, D], unit-normalized
#     labels: unused (kept for interface compatibility)
#     """

#     n = embeddings.size(0)
#     if n < 2:
#         return embeddings.sum() * 0  # zero loss, valid grad

#     # 1. random permutation
#     perm = torch.randperm(n, device=embeddings.device)

#     # 2. if odd, drop last (still O(N), and safe)
#     if n % 2 == 1:
#         perm = perm[:-1]

#     # 3. build unique undirected pairs
#     x = embeddings[perm[0::2]]
#     y = embeddings[perm[1::2]]

#     # 4. alignment loss
#     return (x - y).norm(p=2, dim=1).pow(alpha).mean()



class Loss(nn.Module):
    def __init__(self, config: LossConfig):
        super().__init__()
        self.config = config

    """ 
    input : LossInputs
    output : LossOutputs

    # 요구사항
    데이터 정합성 검사
        - logits_labels, labels, l2_embeddings 개수가 같은지 점검

    라벨분리
        - labels==0, labels==1 인 클래쓰끼리 분리
        fake = fake_labels, fake_l2_embeddings
        real = real_labels, real_l2_embeddings

    각각의 loss구하기.
        - fake_align_loss = align_loss(fake)
        - real_align_loss = align_loss(real)
        - cross_entropy_loss = cross_entropy_loss(logits_labels, labels)
    
    재정의된 LossOutputs로 결과 반환.
    """
    def forward(self, inputs: LossInputs) -> LossOutputs:
        out = LossOutputs()

        logits = inputs.logits_labels
        labels = inputs.labels
        embeds = inputs.l2_embeddings
        head_embeds = inputs.head_embeddings
        # === aux inputs ===
        is_diff = inputs.is_diff
        aux_logits = inputs.aux_logits

        # ==== aux2 추가 수정부분 ==== 
        is_reenact = inputs.is_reenact
        aux_logits2 = inputs.aux_logits2

        if logits is None or labels is None:
            raise ValueError("logits_labels and labels must be provided")

        if embeds is not None:
            assert logits.size(0) == labels.size(0) == embeds.size(0), "Batch size mismatch"

        # ---- CE (항상 동일하게 존재)
        if self.config.ce_labels > 0:
            weight = torch.tensor([1.5, 1.0], device=logits.device)
            ce = F.cross_entropy(
                logits,
                labels,
                weight=weight,
                label_smoothing=self.config.label_smoothing,
            )
            out.ce_labels = float(ce.detach())
            out.total = out.total + self.config.ce_labels * ce


        # ---- SupCon (head embedding에만 적용)
        # 기본값 0이면 아예 영향 없음
        if self.config.supcon_labels > 0:
            # 그래프 연결된 0을 만들기 위해 기준 텐서를 선택
            # head_embeds가 없으면 logits로 zero 만들기
            base = head_embeds if head_embeds is not None else logits
            zero = base.sum() * 0.0

            supcon = zero
            if (
                head_embeds is not None
                and labels.unique().numel() >= 2
            ):
                z = head_embeds
                supcon = supconloss(z, labels, temperature=self.config.supcon_temperature)
            else:   # 임베딩 없는 head용
                supcon = zero
            out.total = out.total + self.config.supcon_labels * supcon
            out.supcon = float(supcon.detach())
        if embeds is not None:
            zero = embeds.sum() * 0.0  # 그래프 연결된 0

            real_mask = labels == 0
            fake_mask = labels == 1

            # 기본값은 그래프 연결된 0
            align_real = zero
            align_fake = zero

            # 가능할 때만 계산하지만, 불가능해도 zero 유지 (그래프 구조는 동일)
            if self.config.real_alignment_labels > 0 and real_mask.sum() >= 2:
                align_real = alignment(embeds[real_mask], labels[real_mask])

            if self.config.fake_alignment_labels > 0 and fake_mask.sum() >= 2:
                align_fake = alignment(embeds[fake_mask], labels[fake_mask])

            # 항상 total에 더한다 (불가능하면 zero가 더해짐)
            out.total = out.total + self.config.real_alignment_labels * align_real
            out.total = out.total + self.config.fake_alignment_labels * align_fake

            out.alignment_real = float(align_real.detach())
            out.alignment_fake = float(align_fake.detach())
            out.alignment_total = float((align_real + align_fake).detach())

        # --------------------------------------------------
        # Aux loss1 (diffusion inpaint risk signal)
        # --------------------------------------------------
        if (
            self.config.aux_lambda > 0
            and aux_logits is not None
            and is_diff is not None
        ):
            lam = self.config.aux_lambda

            aux_logits_ = aux_logits.view(-1)
            is_diff_ = is_diff.float().view(-1)

            zero = aux_logits_.sum() * 0.0
            aux_loss = zero

            # ✅ positive가 있을 때만 계산 (힌트용)
            if is_diff_.sum() > 0:
                aux_loss = F.binary_cross_entropy_with_logits(aux_logits_, is_diff_)

            out.aux_loss = float(aux_loss.detach())
            out.total = out.total + lam * aux_loss


        # --------------------------------------------------
        # Aux loss2 (reenactment risk signal)
        # --------------------------------------------------
        if (
            self.config.aux_lambda2 > 0
            and aux_logits2 is not None
            and is_reenact is not None
        ):
            lam2 = self.config.aux_lambda2

            aux_logits2_ = aux_logits2.view(-1)
            is_reenact_ = is_reenact.float().view(-1)

            zero = aux_logits2_.sum() * 0.0
            aux2_loss = zero

            # ✅ positive가 있을 때만 계산 (힌트용)
            if is_reenact_.sum() > 0:
                aux2_loss = F.binary_cross_entropy_with_logits(aux_logits2_, is_reenact_)

            out.aux2_loss = float(aux2_loss.detach())
            out.total = out.total + lam2 * aux2_loss


        if isinstance(out.total, torch.Tensor) and torch.isnan(out.total):
            print("[yellow]NaN loss detected, returning zero loss")
            out.total = out.total + (embeds.sum() * 0.0)

        return out


    def __call__(self, inputs: LossInputs) -> LossOutputs:
        return super().__call__(inputs)


