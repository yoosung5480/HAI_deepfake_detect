import argparse
from src.experiments.exp_configs import get_experiment
from src.engines.trainer.trainerBuilder import build_trainer

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", type=str, required=True)
    return p.parse_args()

def main():
    args = parse_args()
    exp = get_experiment(args.exp)

    trainer = build_trainer(exp)
    trainer.train()

if __name__ == "__main__":
    main()

# CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 train.py --exp step1_G_linear2
# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29501 train.py --exp step2_G_linear2
# CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train.py --exp step2_G_linear2
# CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 train.py --exp step1_case2_linear2
# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29501 train.py --exp base_step2_linear2