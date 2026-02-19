# src/engine/val.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import torch
from sklearn.metrics import roc_auc_score

from src.losses import loss as L


@dataclass
class LocalValOutput:
    val_total_loss: float
    val_ce: float
    val_aux: float
    val_aux2: float
    probs: torch.Tensor   # [N] cpu
    labels: torch.Tensor  # [N] cpu
    n: int


@torch.no_grad()
def _validate_one_epoch_local_raw(
    *,
    model: torch.nn.Module,
    valloader,
    device: torch.device,
    criterion: torch.nn.Module,
) -> LocalValOutput:
    model.eval()

    loss_sum = 0.0
    ce_sum = 0.0
    aux_sum = 0.0
    aux2_sum = 0.0
    nsteps = 0

    probs_list = []
    labels_list = []

    for batch in valloader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        is_diff = batch.get("is_diff", None)
        is_reenact = batch.get("is_reenact", None)
        if is_diff is not None:
            is_diff = is_diff.to(device, non_blocking=True)
        if is_reenact is not None:
            is_reenact = is_reenact.to(device, non_blocking=True)

        outputs = model(images)

        loss_inputs = L.LossInputs(
            logits_labels=outputs.logits_labels,
            labels=labels,
            l2_embeddings=outputs.l2_embeddings,
            head_embeddings=outputs.head_embeddings,
            is_diff=is_diff,
            aux_logits=getattr(outputs, "aux_logits", None),
            is_reenact=is_reenact,
            aux_logits2=getattr(outputs, "aux_logits2", None),
        )
        loss_out = criterion(loss_inputs)

        loss_sum += float(loss_out.total)
        ce_sum += float(loss_out.ce_labels or 0.0)
        aux_sum += float(loss_out.aux_loss or 0.0)
        aux2_sum += float(loss_out.aux2_loss or 0.0)
        nsteps += 1

        probs = torch.softmax(outputs.logits_labels, dim=1)[:, 1]
        probs_list.append(probs.detach().cpu())
        labels_list.append(labels.detach().cpu())

    denom = max(1, nsteps)
    probs_all = torch.cat(probs_list, dim=0) if probs_list else torch.empty(0, dtype=torch.float32)
    labels_all = torch.cat(labels_list, dim=0) if labels_list else torch.empty(0, dtype=torch.float32)

    model.train()

    return LocalValOutput(
        val_total_loss=loss_sum / denom,
        val_ce=ce_sum / denom,
        val_aux=aux_sum / denom,
        val_aux2=aux2_sum / denom,
        probs=probs_all,
        labels=labels_all,
        n=int(probs_all.numel()),
    )


def validate_one_epoch_local(
    *,
    model: torch.nn.Module,
    valloader,
    device: torch.device,
    criterion: torch.nn.Module,
) -> Dict[str, Any]:
    """
    ✅ 기존 aux_train.py가 기대하는 "dict API" 유지 버전.
    - DDP fan-in은 trainer/aux_train에서 처리
    - local에서는 auc를 계산하지 않고 NaN으로 둔다 (혹은 local-only면 계산해도 됨)
    """
    out = _validate_one_epoch_local_raw(
        model=model,
        valloader=valloader,
        device=device,
        criterion=criterion,
    )

    # local-only single process라면 auc를 계산해도 되고,
    # DDP라면 rank0에서 gather 이후 계산하는 게 정석.
    auc = float("nan")
    if out.n > 0:
        # "local-only"일 때만 의미 있음
        try:
            auc = float(roc_auc_score(out.labels.numpy(), out.probs.numpy()))
        except Exception:
            auc = float("nan")

    return {
        "val_total_loss": float(out.val_total_loss),
        "val_ce": float(out.val_ce),
        "val_aux": float(out.val_aux),
        "val_aux2": float(out.val_aux2),
        "val_auc": auc,
        "n": int(out.n),
        "probs": out.probs,
        "labels": out.labels,
    }
