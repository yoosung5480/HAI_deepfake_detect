import torch

# =========================================================
# LR Scheduler (Cosine Cyclic + 1 epoch warmup)
# - 논문 방식:
#   cycle_len = 10 epochs
#   warmup = 1 epoch: lr from warmup_start_lr -> base_lr
#   cosine decay = remaining 9 epochs: lr from base_lr -> warmup_start_lr
# =========================================================
class CosineCyclicWarmup:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        steps_per_epoch: int,
        epochs_per_cycle: int,
        warmup_epochs: float,
        base_lr: float,
        min_lr: float,
    ):
        if steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be > 0")
        if epochs_per_cycle <= 0:
            raise ValueError("epochs_per_cycle must be > 0")
        if warmup_epochs < 0:
            raise ValueError("warmup_epochs must be >= 0")

        self.optimizer = optimizer
        self.steps_per_epoch = steps_per_epoch
        self.epochs_per_cycle = epochs_per_cycle
        self.warmup_epochs = warmup_epochs

        self.base_lr = base_lr
        self.min_lr = min_lr

        self.cycle_steps = int(round(self.epochs_per_cycle * self.steps_per_epoch))
        self.warmup_steps = int(round(self.warmup_epochs * self.steps_per_epoch))
        self.decay_steps = max(1, self.cycle_steps - self.warmup_steps)

        self.global_step = 0

    def _set_lr(self, lr: float):
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    @staticmethod
    def _cosine_decay(step: int, total_steps: int, start: float, end: float) -> float:
        # cosine from start -> end
        # step in [0, total_steps]
        import math

        step = max(0, min(step, total_steps))
        if total_steps <= 0:
            return end
        cos = (1.0 + math.cos(math.pi * step / total_steps)) * 0.5
        return end + (start - end) * cos

    def step(self):
        # cycle-local step
        cycle_step = self.global_step % self.cycle_steps

        # warmup
        if self.warmup_steps > 0 and cycle_step < self.warmup_steps:
            # linear warmup: min_lr -> base_lr
            t = cycle_step / max(1, self.warmup_steps)
            lr = self.min_lr + (self.base_lr - self.min_lr) * t
        else:
            # cosine decay: base_lr -> min_lr
            decay_step = cycle_step - self.warmup_steps
            lr = self._cosine_decay(decay_step, self.decay_steps, self.base_lr, self.min_lr)

        self._set_lr(lr)
        self.global_step += 1

    def get_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])