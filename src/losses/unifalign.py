import torch



# def alignment(
#     embeddings: torch.Tensor,
#     labels: torch.Tensor,
#     alpha: float = 2,
# ):
#     """
#     Label-aware alignment loss (Wang & Isola, 2020)
#     embeddings: [N, D], unit-normalized
#     labels: [N] (dummy, but kept for interface consistency)

#     torch.pdist의 동작 : 
#     [x0, x1, x2, x3] 가 있으면,
#     pdist = [
#         ||x0 - x1||,
#         ||x0 - x2||,
#         ||x0 - x3||,
#         ||x1 - x2||,
#         ||x1 - x3||,
#         ||x2 - x3||
#     ]
#     """
#     n_samples = embeddings.size(0)
#     if n_samples < 2:
#         return torch.tensor(0.0, device=embeddings.device)

#     # all pairs inside the same class (already filtered before call)
#     pairwise = torch.pdist(embeddings, p=2)
#     if pairwise.numel() == 0:
#         return torch.tensor(0.0, device=embeddings.device)

#     return pairwise.pow(alpha).mean()



def alignment(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 2,
):
    """
    https://arxiv.org/pdf/2005.10242

    Label-aware Alignment loss.

    Calculates alignment for embeddings of samples with the SAME label
    within a batch, assuming embeddings are already unit-normalized.

    Args:
        embeddings: Tensor [N, D] - Batch of unit-normalized embeddings.
        labels: Tensor [N] - Corresponding labels.
        alpha: Power to raise squared distance (hyperparameter, default=2).

    Returns:
        Tensor: Label-aware Alignment loss (scalar). Returns 0 if no positive pairs.

    # 추가요구사항
    현재 반환결과 : (x - y).norm(p=2, dim=1).pow(alpha).mean()
    문제점 : 
    1. x와 y의 라벨링 분포는 불균형일수 있다. 그래서 현재 x - y 를 하고나서 mean하게되면 불균형 문제가 생긴다.
    2. x, y 둘중 1개 라벨이라도, 단 1개도 존재 하지 않는 경우. 예를들어 x속하는 임베딩만 batch_size 만큼 들어오고, y임베딩개수는 0이면, 아주 큰 문제 발생.

    해결방안
    1. if n_samples < 2:   해당 조건부를 각각의 클래쓰에 대해서 1개 이상 존재 보장으로 바꾸기. 아니면 그냥 0 반환. (그래디언트 영향 제로이게 해아함)
    2. 반환 결과가 mean을 먼저하고, x - y가 되게 해야함.

    """
    assert embeddings.size(0) == labels.size(0), "Embeddings and labels must have the same size."

    n_samples = embeddings.size(0)
    if n_samples < 2:   
        return torch.tensor(0.0, device=embeddings.device)

    # Create a pairwise label comparison matrix (N x N), exclude self-pairs
    labels_equal_mask = (labels[:, None] == labels[None, :]).triu(diagonal=1)

    positive_indices = torch.nonzero(labels_equal_mask, as_tuple=False)
    if positive_indices.numel() == 0:
        return torch.tensor(0.0, device=embeddings.device)

    # Get embeddings of positive pairs
    x = embeddings[positive_indices[:, 0]]
    y = embeddings[positive_indices[:, 1]]

    # Calculate alignment loss
    return (x - y).norm(p=2, dim=1).pow(alpha).mean()


def uniformity(
    x: torch.Tensor,
    t: float = 2,
    clip_value: float = 1e-6,
):
    """
    https://arxiv.org/pdf/2005.10242

    Calculates the Uniformity loss.

    Args:
        x: [N, D] - Batch of feature embeddings.
        t: Temperature parameter (hyperparameter).

    Returns:
        Tensor: Uniformity loss value (scalar).
    """
    return torch.pdist(x, p=2).pow(2).mul(-t).exp().mean().clamp(min=clip_value).log()


if __name__ == "__main__":
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
    )
    embeddings /= embeddings.norm(p=2, dim=1, keepdim=True)

    labels = torch.tensor([0, 0, 0, 1, 1])

    print("Embeddings:")
    print(embeddings.numpy())

    print("\nLabels:")
    print(labels.numpy())

    alignment_loss = alignment(embeddings, labels, alpha=2)
    print("\nAlignment loss:", alignment_loss.item())

    uniformity_loss = uniformity(embeddings, t=2, clip_value=1e-6)
    print("Uniformity loss:", uniformity_loss.item())



# config.py

# class Loss(Validation, validate_assignment=True):
#     # Cross-entropy loss (multi-class classification)
#     ce_labels: float = 0.0  # Loss weight
#     label_smoothing: float = 0.0  # Loss weight
#     # Uniformity and alignment loss
#     uniformity: float = 0.0  # Loss weight
#     alignment_labels: float = 0.0  # Loss weight
