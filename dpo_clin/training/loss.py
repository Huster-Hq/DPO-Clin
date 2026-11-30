import torch
from torch.nn import functional as F


def m2dpo_terms(policy: torch.Tensor, reference: torch.Tensor, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-case losses and reference-adjusted margins for both image conditions.

    Both tensors are [2, batch, 2]. The last axis is always [chosen, rejected];
    the report order is reversed in the second image condition by the caller.
    """
    if policy.shape != reference.shape or policy.ndim != 3 or policy.shape[0] != 2 or policy.shape[-1] != 2:
        raise ValueError("M²DPO expects policy and reference log-probs shaped [2, batch, 2].")
    log_ratios = policy.float() - reference.detach().float()
    margins = beta * (log_ratios[..., 0] - log_ratios[..., 1])
    return -F.logsigmoid(margins), margins


def completion_logprobs(logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum next-token log-probs over the unpadded report after an embedded prefix."""
    length = tokens.shape[1]
    report_logits = logits[:, -length - 1:-1, :].float()
    targets = tokens.masked_fill(~mask.bool(), -100)
    return -F.cross_entropy(report_logits.transpose(1, 2), targets, reduction="none").sum(dim=1)
