import torch
import torch.distributed as dist
from torchvision.transforms import v2 as T
from torch.utils.data import DataLoader, DistributedSampler

from src.dataset.dataset import DeepfakeDataset
from src.dataset.augmentations import init_augmentations
from src import config as C

def build_trainloader(dataloader_config: C.DataloaderConfig):
    """
    DDP-safe Train DataLoader builder
    - shuffle 책임은 sampler에게만 위임
    - epoch마다 sampler.set_epoch() 호출 전제
    """

    # -------------------------
    # 0. Config 검증 (fail-fast)
    # -------------------------
    if dataloader_config.train_files is None:
        raise ValueError(
            "DataloaderConfig.train_files is None.\n"
            "train.py에서 반드시 train_files를 지정해야 합니다."
        )

    # -------------------------
    # 1. DDP 상태 확인
    # -------------------------
    is_ddp = dist.is_available() and dist.is_initialized()

    if is_ddp:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1

    # -------------------------
    # 2. Preprocess
    # -------------------------
    preprocess = T.Compose([
        T.Resize(
            dataloader_config.image_size,
            interpolation=T.InterpolationMode.BILINEAR,
        ),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(
            mean=dataloader_config.mean,
            std=dataloader_config.std,
        ),
    ])

    # -------------------------
    # 3. Dataset
    # -------------------------
    dataset = DeepfakeDataset(
        files_with_paths=dataloader_config.train_files,
        preprocess=preprocess,
        augmentations=init_augmentations(dataloader_config.augmentations),
        shuffle=False,          # ❗️중요: sampler가 shuffle 담당
        binary=dataloader_config.binary,
        limit_files=dataloader_config.limit_files,
        load_pairs=dataloader_config.load_pairs,
    )

    # -------------------------
    # 4. Sampler
    # -------------------------
    if is_ddp:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,        # ✅ shuffle은 여기서만
            drop_last=True,
        )
        loader = DataLoader(
        dataset,
        batch_size=dataloader_config.batch_size,
        sampler=sampler,
        shuffle=False,          # ❗️중요: sampler 있으면 절대 True 금지
        num_workers=dataloader_config.num_workers,
        pin_memory=dataloader_config.pin_memory,
        persistent_workers=(
            dataloader_config.persistent_workers
            and dataloader_config.num_workers > 0
        ),
        drop_last=True,
    )
    else:
        sampler = None
        loader = DataLoader(
        dataset,
        batch_size=dataloader_config.batch_size,
        sampler=sampler,
        shuffle=True,          # 중요!! ddp아니여도 어느정도 섞어서 real이 들어가게해야함.
        num_workers=dataloader_config.num_workers,
        pin_memory=dataloader_config.pin_memory,
        persistent_workers=(
            dataloader_config.persistent_workers
            and dataloader_config.num_workers > 0
        ),
        drop_last=True,
    )

    # -------------------------
    # 5. DataLoader
    # -------------------------
    

    return loader

