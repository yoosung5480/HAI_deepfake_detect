import torch
import torch.nn as nn
import torch.nn.functional as F


# class SupConLoss(nn.Module):
#     """
#     Supervised Contrastive Loss
#     https://arxiv.org/abs/2004.11362

#     Args:
#         temperature (float): scaling factor (tau)
#     """

#     def __init__(self, temperature: float = 0.1):
#         super().__init__()
#         self.temperature = temperature

#     def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
#         """
#         Args:
#             features: (B, D) L2-normalized embeddings
#             labels:   (B,)   class labels
#         """
#         device = features.device
#         batch_size = features.size(0)

#         # cosine similarity matrix
#         sim = torch.matmul(features, features.T) / self.temperature
#         sim = sim - sim.max(dim=1, keepdim=True)[0]  # numerical stability

#         labels = labels.contiguous().view(-1, 1)
#         mask = torch.eq(labels, labels.T).float().to(device)

#         # mask-out self-contrast
#         logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
#         mask = mask * logits_mask

#         exp_sim = torch.exp(sim) * logits_mask
#         log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

#         # mean of log-likelihood over positives
#         mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-12)

#         loss = -mean_log_prob_pos
#         return loss.mean()

def supconloss(features: torch.Tensor, labels: torch.Tensor, temperature:float = 0.1) -> torch.Tensor:
        """
        Args:
            features: (B, D) L2-normalized embeddings
            labels:   (B,)   class labels
        """
        device = features.device
        batch_size = features.size(0)

        # cosine similarity matrix
        sim = torch.matmul(features, features.T) / temperature
        sim = sim - sim.max(dim=1, keepdim=True)[0]  # numerical stability

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        # mask-out self-contrast
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
        mask = mask * logits_mask

        exp_sim = torch.exp(sim) * logits_mask
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

        # mean of log-likelihood over positives
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-12)

        loss = -mean_log_prob_pos
        return loss.mean()