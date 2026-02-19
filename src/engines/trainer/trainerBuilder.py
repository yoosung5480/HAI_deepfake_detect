from src.engines.trainer.GenDtrainer import GenDTrainer

def build_trainer(exp):
    """
    exp 기반으로 Trainer 선택
    """
    # 지금은 GenD만
    return GenDTrainer(exp)
