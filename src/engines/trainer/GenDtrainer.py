import time
from datetime import datetime

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from tqdm import tqdm

import src.config as C
from src.dataset.build_trainloader import build_trainloader
from src.utils.my_utils import save_run_config, save_training_plots, save_checkpoint
from src.utils.files import STEP2_all
from src.utils.logger import EpochLogger
from src.losses import loss as L
from src.models.HAImodel import build_hai_model_from_config
from src.instances.cosineCycle import CosineCyclicWarmup
from src.engines.val import validate_one_epoch_local
from src.engines.trainer.baseTrainer import (
    Trainer,
    ddp_barrier,
    is_rank0,
    ddp_world_size,
    ddp_is_initialized,
    build_model_from_exp,
)
class GenDTrainer(Trainer):
    """
    aux_train.py의 Step2 훈련 로직을 그대로 옮긴 Trainer
    """

    def train(self):
        self.setup()
        exp = self.exp
        device = self.device

        # =================================================
        # run dir
        # =================================================
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = exp.SAVE_DIR / f"{exp.CFG_STEP.hai_model_name}_{run_id}"

        if is_rank0():
            save_run_config(
                run_dir,
                run_id=run_id,
                world_size=self.world_size,
                train_cfg={
                    "model_cfg": exp.CFG_STEP,
                    "train_policy": exp.TRAIN_POLICY_STEP,
                    "lora_cfg": exp.LORA_CFG_STEP,
                    "loss_cfg": exp.LOSS_CFG,
                    "epochs": exp.EPOCHS,
                    "batch_size": exp.BATCH_SIZE,
                    "image_size": exp.IMAGE_SIZE,
                    "base_lr": exp.BASE_LR,
                    "min_lr": exp.MIN_LR,
                },
            )
        ddp_barrier()

        # =================================================
        # dataloaders
        # =================================================
        trainloader = build_trainloader(exp.DATALOADER_CFG)
        steps_per_epoch = len(trainloader)
        if steps_per_epoch <= 0:
            raise RuntimeError("trainloader empty")

        val_cfg = C.DataloaderConfig(
            train_files=STEP2_all.val,
            batch_size=exp.BATCH_SIZE * 2,
            num_workers=exp.NUM_WORKER,
            image_size=exp.IMAGE_SIZE,
            augmentations=None,
        )
        valloader = build_trainloader(val_cfg)

        # =================================================
        # model
        # =================================================
        model = build_model_from_exp(exp, device)

        if self.world_size > 1:
            model = DDP(
                model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=False,
            )

        # =================================================
        # loss / optimizer / scheduler
        # =================================================
        criterion = L.Loss(exp.LOSS_CFG).to(device)

        optimizer = AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=exp.BASE_LR,
            betas=exp.BETAS,
            weight_decay=exp.WEIGHT_DECAY,
        )

        scheduler = CosineCyclicWarmup(
            optimizer,
            steps_per_epoch=steps_per_epoch,
            epochs_per_cycle=exp.EPOCHS_PER_CYCLE,
            warmup_epochs=exp.WARMUP_EPOCHS,
            base_lr=exp.BASE_LR,
            min_lr=exp.MIN_LR,
        )

        use_autocast = (device.type == "cuda") and exp.PRECISION_BF16
        epoch_logger = EpochLogger(run_dir / "epoch_metrics.csv") if is_rank0() else None

        # =================================================
        # Epoch 0 validation (sanity check)  ✅
        # =================================================
        ddp_barrier()
        val_model = model.module if hasattr(model, "module") else model
        val_metrics = validate_one_epoch_local(
            model=val_model,
            valloader=valloader,
            device=device,
            criterion=criterion,
        )
        ddp_barrier()

        if is_rank0():
            epoch_logger.log({
                "epoch": 0,
                "train_total_loss": float("nan"),
                "train_ce": float("nan"),
                "train_aux": float("nan"),
                "train_aux2": float("nan"),
                "val_total_loss": val_metrics["val_total_loss"],
                "val_ce": val_metrics["val_ce"],
                "val_aux": val_metrics["val_aux"],
                "val_aux2": val_metrics["val_aux2"],
                "val_auc": val_metrics["val_auc"],
            })
            save_training_plots(
                csv_path=run_dir / "epoch_metrics.csv",
                save_dir=run_dir / "plots",
            )

        # =================================================
        # training loop (epoch 기반)
        # =================================================
        for epoch in range(1, exp.EPOCHS + 1):

            # sampler epoch sync
            sampler = getattr(trainloader, "sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)


            # =================================================
            # (2) train
            # =================================================
            t0 = time.time()
            running = {
                "total": 0.0,
                "ce": 0.0,
                "aux": 0.0,
                "aux2": 0.0,
                "align_real": 0.0,
                "align_fake": 0.0,
                "supcon": 0.0,
            }
            nsteps = 0

            data_iter = tqdm(trainloader, leave=False) if is_rank0() else trainloader

            for batch in data_iter:
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                is_diff = batch["is_diff"].to(device, non_blocking=True)
                is_reenact = batch["is_reenact"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast("cuda", torch.bfloat16, enabled=use_autocast):
                    outputs = model(images)
                    loss_out = criterion(L.LossInputs(
                        logits_labels=outputs.logits_labels,
                        labels=labels,
                        l2_embeddings=outputs.l2_embeddings,
                        head_embeddings=outputs.head_embeddings,
                        is_diff=is_diff,
                        aux_logits=getattr(outputs, "aux_logits", None),
                        is_reenact=is_reenact,
                        aux_logits2=getattr(outputs, "aux_logits2", None),
                    ))
                    total_loss = loss_out.total

                total_loss.backward()
                optimizer.step()
                scheduler.step()

                running["total"] += float(total_loss.detach())
                running["ce"] += float(loss_out.ce_labels or 0.0)
                running["aux"] += float(loss_out.aux_loss or 0.0)
                running["aux2"] += float(loss_out.aux2_loss or 0.0)
                nsteps += 1

            # 평균
            for k in running:
                running[k] /= max(1, nsteps)

            if ddp_is_initialized():
                keys = list(running.keys())
                vals = torch.tensor([running[k] for k in keys], device=device)
                dist.all_reduce(vals, op=dist.ReduceOp.SUM)
                vals /= ddp_world_size()
                for i, k in enumerate(keys):
                    running[k] = float(vals[i].item())

            if is_rank0():
                print(f"[epoch {epoch}] loss={running['total']:.6f}")

            # =================================================
            # (3) epoch 끝 validation + ckpt  ✅
            # =================================================
            do_eval = (epoch % exp.SAVE_EVERY_EPOCHS == 0) or (epoch == exp.EPOCHS)

            if do_eval:
                ddp_barrier()
                val_model = model.module if hasattr(model, "module") else model
                val_metrics = validate_one_epoch_local(
                    model=val_model,
                    valloader=valloader,
                    device=device,
                    criterion=criterion,
                )
                ddp_barrier()

                if is_rank0():
                    torch.cuda.synchronize()

                    save_checkpoint(
                        run_dir=run_dir,
                        model=model,
                        epoch=epoch,
                        val_metrics=val_metrics,
                    )

                    epoch_logger.log({
                        "epoch": epoch,
                        "train_total_loss": running["total"],
                        "train_ce": running["ce"],
                        "train_aux": running["aux"],
                        "train_aux2": running["aux2"],
                        "val_total_loss": val_metrics["val_total_loss"],
                        "val_ce": val_metrics["val_ce"],
                        "val_aux": val_metrics["val_aux"],
                        "val_aux2": val_metrics["val_aux2"],
                        "val_auc": val_metrics["val_auc"],
                    })

                    save_training_plots(
                        csv_path=run_dir / "epoch_metrics.csv",
                        save_dir=run_dir / "plots",
                    )

            ddp_barrier()

        self.cleanup()
