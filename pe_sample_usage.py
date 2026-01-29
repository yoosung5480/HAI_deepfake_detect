import os
import torch
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torchvision.transforms import v2 as T

from src.utils import files
from src.dataset.dataset import DeepfakeDataset
from src.dataset.augmentations import init_augmentations
from src import config as C
import src.encoders.pe as pe


def setup_ddp():
    # torchrun이 아래 환경변수들을 자동으로 세팅해줌
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    return rank, local_rank, world_size


def cleanup_ddp():
    dist.destroy_process_group()


def gather_and_print_frames(rank: int, world_size: int, local_frames: list[str]):
    """
    각 rank의 frame 리스트를 all_gather_object로 모아서
    rank0에서 전역 배치 프레임(=per_gpu_batch * world_size)을 출력/검증한다.
    """
    gathered_frames = [None for _ in range(world_size)]
    dist.all_gather_object(gathered_frames, local_frames)

    if rank == 0:
        all_frames = [f for sublist in gathered_frames for f in sublist]
        uniq = len(set(all_frames))

        print("\n===== DDP GLOBAL BATCH CHECK =====")
        print(f"World size (GPUs): {world_size}")
        print(f"Per-GPU batch size: {len(local_frames)}")
        print(f"Global batch size: {len(all_frames)}\n")

        print("Frames processed in this step:")
        print(all_frames)

        print(f"\nUnique frames: {uniq} / {len(all_frames)}")
        if uniq != len(all_frames):
            # 중복 프레임이 있으면 어떤 게 중복인지도 보여줌
            from collections import Counter
            c = Counter(all_frames)
            dup = {k: v for k, v in c.items() if v > 1}
            print("❌ Duplicate frames detected:", dup)
            raise AssertionError("중복 frame 발견! DistributedSampler/seed 설정 확인 필요.")
        else:
            print("✅ 모든 frame이 서로 다름 (DDP 정상 동작)")


def main():
    rank, local_rank, world_size = setup_ddp()
    device = torch.device("cuda", local_rank)
    # --------------------------------
    # 1) Dataset / Dataloader
    # --------------------------------
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)

    preprocess = T.Compose([
        T.Resize((448, 448), interpolation=T.InterpolationMode.BILINEAR),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    augmentations_cfg = C.Augmentations(
        random_horizontal_flip=0.5,
        random_affine_degrees=0,
        random_affine_translate=None,
        random_affine_scale=None,
        gaussian_blur_prob=0.05,
        gaussian_blur_kernel_size=7,
        gaussian_blur_sigma=[0.1, 1.0],
        color_jitter_brightness=0.0,
        color_jitter_contrast=0.0,
        jpeg_quality=[50, 100],
        resize=None,
    )

    # trn_files = files.DIFF.train  # 일단 DIFF로 스모크테스트
    trn_files = files.FF_actor.train  # 일단 DIFF로 스모크테스트

    dataset = DeepfakeDataset(
        files_with_paths=trn_files,
        preprocess=preprocess,
        augmentations=init_augmentations(augmentations_cfg),
        shuffle=False,      # sampler가 셔플 담당
        binary=True,
        limit_files=2000,   # 스모크테스트는 작게
        load_pairs=False,
    )

    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=4,             # per-GPU batch
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,           # sampler drop_last=True라서 맞춰주는 게 깔끔
    )

    # -------------------------
    # 2) Model (PE-Spatial)
    # -------------------------
    model = pe.VisionTransformer.from_config("PE-Spatial-G14-448", pretrained=True)

    model = model.to(device)
    model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False
    )

    # -------------------------
    # 3) Forward/Backward 스모크테스트
    # -------------------------
    model.train()

    # 각 epoch마다 sampler에 epoch 설정 (shuffle 시드 동기화)
    sampler.set_epoch(0)

    batch = next(iter(loader))

    images = batch["image"].to(device, non_blocking=True)

    # ✅ 여기서 각 rank가 받은 frame 목록 (길이=per_gpu_batch)
    # batch["frame"]는 list[str] 형태로 들어옴
    local_frames = batch["frame"]

    # ✅ 여기서 all-gather 해서 "총 16개 프레임"이 출력되도록
    gather_and_print_frames(rank, world_size, local_frames)

    # forward
    feats = model(images)   # 예: (B, 1024, 1536) 등

    # backward (더미 loss로 그래프/그라드 확인)
    loss = feats.mean()
    loss.backward()

    # rank 0만 출력 (shape / loss)
    if rank == 0:
        print(f"\n[OK] world_size={world_size}, per_gpu_batch={images.size(0)}")
        print("feats shape:", tuple(feats.shape))
        print("loss:", float(loss.detach().cpu()))

    cleanup_ddp()


if __name__ == "__main__":
    main()

# 실행 예시:
# CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 pe_sample_usage.py
