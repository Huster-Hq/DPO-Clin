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


def joint_m2dpo_loss(terms: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eq. (5) for packed terms, with a [case, explicit/latent] validity mask.

    Add both image directions and both enabled branches *within* each case
    before taking the batch mean. A case with two branches contributes both.
    """
    if mask.ndim != 2 or mask.shape[1] != 2 or mask.dtype != torch.bool or not len(mask):
        raise ValueError("Expected a nonempty boolean [batch, 2] branch mask.")
    if terms.shape != (2, int(mask.sum())):
        raise ValueError("Expected two image directions for each enabled branch.")
    per_case = terms.new_zeros((len(mask), 2, 2))
    per_case[mask.to(terms.device)] = terms.T
    by_branch_and_direction = per_case.mean(dim=0)
    return (by_branch_and_direction.sum(), by_branch_and_direction.sum(dim=1),
            by_branch_and_direction.sum(dim=0))


def completion_logprobs(logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum next-token log-probs over the unpadded report after an embedded prefix."""
    length = tokens.shape[1]
    report_logits = logits[:, -length - 1:-1, :].float()
    targets = tokens.masked_fill(~mask.bool(), -100)
    return -F.cross_entropy(report_logits.transpose(1, 2), targets, reduction="none").sum(dim=1)
