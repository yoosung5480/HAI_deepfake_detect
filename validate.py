# src/pipelines/validate.py (또는 validate.py)

from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import csv
import numpy as np
import matplotlib.pyplot as plt
import argparse

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
)
import src.config as C
from src.dataset.build_trainloader import build_trainloader
from src.models.HAImodel import load_hai_model_from_run
from src.utils.files import FF_actor, FF_youtube, DIFF

@torch.no_grad()
def run_validation(
    *,
    cfg_save_path: str | Path,
    pt_save_path: str | Path,
    dataloader_cfg: C.DataloaderConfig,
    device: torch.device,
) -> dict:
    """
    HAI 모델 validation 파이프라인

    Returns:
        {
            "fake_probs": List[float],
            "labels": List[int],
        }
    """

    # -------------------------------------------------
    # 0. path 정리
    # -------------------------------------------------
    cfg_save_path = Path(cfg_save_path)
    pt_save_path = Path(pt_save_path)
    run_dir = cfg_save_path.parent
    batch_size = dataloader_cfg.batch_size
    num_workers = dataloader_cfg.num_workers
    # -------------------------------------------------
    # 1. model load (device 이동은 여기서!)
    # -------------------------------------------------
    model = load_hai_model_from_run(
        run_dir=run_dir,
        ckpt_path=pt_save_path,
        strict=True,
    )
    model.to(device)
    model.eval()

    # -------------------------------------------------
    # 2. dataloader 생성
    # -------------------------------------------------
    # batch_size / num_workers는 외부에서 override 가능
    dataloader_cfg = C.DataloaderConfig(
        train_files=dataloader_cfg.train_files,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=dataloader_cfg.image_size,
        augmentations=None,  # ❗ validation에서는 augmentation off
    )

    valloader = build_trainloader(dataloader_cfg)

    # -------------------------------------------------
    # 3. inference loop
    # -------------------------------------------------
    all_fake_probs = []
    all_labels = []
    total_steps = len(valloader)

    for step, batch in enumerate(
        tqdm(valloader, desc="[validate]", leave=False),
        start=1,
    ):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"]

        outputs = model(images)

        fake_probs = torch.softmax(
            outputs.logits_labels, dim=1
        )[:, 1]

        all_fake_probs.extend(fake_probs.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

        # -------------------------------------------------
        # 🔥 진행 로그 (tqdm 안 보여도 이건 반드시 찍힘)
        # -------------------------------------------------
        if step % 50 == 0 or step == total_steps:
            pct = 100.0 * step / total_steps
            print(
                f"[VAL][{pt_save_path.name}] "
                f"{step}/{total_steps} ({pct:.1f}%)"
            )

    return {
        "fake_probs": all_fake_probs,
        "labels": all_labels,
    }


def result_analysis(
    all_fake_probs: list,
    all_labels: list,
    save_path: str | Path,
):
    """
    - AUROC, mAP(AP) 계산
    - csv 저장
    - ROC curve 시각화
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    probs = np.array(all_fake_probs)
    labels = np.array(all_labels)

    # -----------------------------
    # 1. Metrics
    # -----------------------------
    auc = roc_auc_score(labels, probs)
    ap  = average_precision_score(labels, probs)

    print(f"[VAL] AUROC = {auc:.4f}")
    print(f"[VAL] mAP   = {ap:.4f}")

    # -----------------------------
    # 2. CSV 저장
    # -----------------------------
    csv_path = save_path.with_suffix(".csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "label", "fake_prob"])
        for i, (y, p) in enumerate(zip(labels, probs)):
            writer.writerow([i, int(y), float(p)])

    print(f"[SAVE] csv -> {csv_path}")

    # -----------------------------
    # 3. ROC Curve 시각화
    # -----------------------------
    fpr, tpr, _ = roc_curve(labels, probs)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)

    fig_path = save_path.with_suffix(".png")
    plt.savefig(fig_path)
    plt.close()

    print(f"[SAVE] roc curve -> {fig_path}")

    return {
        "auc": auc,
        "map": ap,
        "csv_path": csv_path,
        "roc_path": fig_path,
    }



def parse_args():
    parser = argparse.ArgumentParser("HAI validation pipeline")

    parser.add_argument(
        "--batch-size",
        type=int,
        required=True,
        help="validation batch size",
    )
    parser.add_argument(
        "--cfg-save-path",
        type=str,
        required=True,
        help="path to config.yaml",
    )
    parser.add_argument(
        "--pt-save-path",
        type=str,
        required=True,
        help="path to checkpoint .pt",
    )
    parser.add_argument(
        "--val-save-dir",
        type=str,
        required=True,
        help="directory to save validation results",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="num dataloader workers",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="device string (e.g. cuda:0)",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device(args.device)
    val_files = FF_actor.train   # ← 필요하면 arg로도 뺄 수 있음
    dataloader_cfg = C.DataloaderConfig(
        train_files=val_files,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=(336, 336),
    )

    results = run_validation(
        cfg_save_path=args.cfg_save_path,
        pt_save_path=args.pt_save_path,
        dataloader_cfg=dataloader_cfg,
        device=device,
    )

    save_dir = Path(args.val_save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / Path(args.pt_save_path).stem

    fake_probs = results["fake_probs"]
    labels = results["labels"]

    result_analysis(fake_probs, labels, save_path)


if __name__ == "__main__":
    main()


main()