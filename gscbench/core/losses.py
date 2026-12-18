import torch
import torch.nn.functional as F


def fixed_mapping_loss(mapping: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Keep all matched entries and sample negatives as in GEDGNN and GEDIOT."""
    positives = int(target.sum().item())
    negatives = target.numel() - positives
    if positives < negatives:
        threshold = 0.5 * (1.0 - positives / negatives)
        keep = torch.rand_like(target) + target > threshold
        # An all-negative pair can yield an empty mask. Use the full pair then.
        if positives or keep.any():
            mapping, target = mapping[keep], target[keep]
    return F.binary_cross_entropy_with_logits(mapping, target)
