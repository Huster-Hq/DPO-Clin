from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch


@dataclass(frozen=True)
class Preference:
    original: tuple[str, ...]
    retrieved: tuple[str, ...]
    gt: str
    prediction: str


@dataclass(frozen=True)
class PreferenceCase:
    """Both terms in Eq. (5) share the original study and the rewritten GT."""

    explicit: Preference | None
    latent: Preference | None


def _preference(row: dict, retrieval: dict, negative: str) -> Preference | None:
    if retrieval.get("retrieved_case_id") is None or retrieval.get("text_candidate_count") == 0:
        return None
    original, retrieved = row.get("query_image_paths"), retrieval.get("retrieved_image_paths")
    for images in (original, retrieved):
        if not isinstance(images, list) or not images or any(not isinstance(x, str) or not x for x in images):
            raise ValueError(f"{row['case_id']}: expected two nonempty study image lists.")
    gt = row.get("rewritten_gt")
    if any(not isinstance(text, str) or not text.strip() for text in (gt, negative)):
        raise ValueError(f"{row['case_id']}: expected two nonempty reports.")
    if gt.strip() == negative.strip() or not set(original).isdisjoint(retrieved):
        return None
    return Preference(tuple(original), tuple(retrieved), gt, negative)


def read_preference_data(path: Path) -> tuple[list[PreferenceCase], float | None]:
    document = json.loads(path.read_text(encoding="utf-8"))
    cases = document.get("cases") if isinstance(document, dict) else None
    if not isinstance(cases, list):
        raise ValueError(f"{path} must contain a retrieval 'cases' list.")
    settings = document.get("settings", {}).get("latent_risk")
    joint = settings is not None or any(isinstance(row, dict) and "latent" in row for row in cases)
    threshold = (settings or {}).get("entropy_threshold", 0.5) if joint else None
    if joint and (not math.isfinite(threshold) or threshold < 0):
        raise ValueError(f"{path} contains an invalid entropy threshold.")
    result = []
    seen = set()
    for row in cases:
        case_id = row.get("case_id") if isinstance(row, dict) else None
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError(f"{path} contains an invalid or duplicate case_id.")
        seen.add(case_id)
        # Only the original prediction vs. its GT determines factual errors.
        # text_ecd_counts describes a different comparison with a retrieved report.
        counts = row.get("source_ecd_counts")
        has_error = True  # Legacy explicit-only manifests did not save source ECD.
        if "source_ecd_counts" in row or joint:
            if not isinstance(counts, dict) or counts.keys() != {"CM", "FA", "ME", "EE"} or any(
                type(value) is not int or value < 0 for value in counts.values()
            ):
                raise ValueError(f"{case_id}: invalid or missing source_ecd_counts.")
            has_error = any(counts[key] for key in ("FA", "ME", "EE"))
        explicit = _preference(row, row, row.get("prediction")) if has_error else None
        latent = None
        if joint:
            risk = row.get("latent")
            if not isinstance(risk, dict) or type(risk.get("verified")) is not bool:
                raise ValueError(f"{case_id}: missing latent verification result.")
            if risk["verified"] and counts["CM"] > 0:
                latent = _preference(row, risk, risk.get("report"))
        if explicit or latent:
            result.append(PreferenceCase(explicit, latent))
    if not result:
        raise ValueError(f"{path} has no usable M²DPO quadruplets.")
    return result, threshold


def read_preferences(path: Path) -> list[Preference]:
    """Flat quadruplets for callers that only inspect individual preferences."""
    cases, _ = read_preference_data(path)
    return [term for case in cases for term in (case.explicit, case.latent) if term is not None]


class DistributedBatches:
    """Deterministic round-local batches with a resumable microbatch position."""

    def __init__(self, cases: list[PreferenceCase], batch_size: int, rank: int, world: int, seed: int):
        self.cases, self.batch_size, self.seed = cases, batch_size, seed
        self.global_size = batch_size * world
        self.start = rank * batch_size
        self.batches = (len(cases) + self.global_size - 1) // self.global_size
        self.epoch = -1
        self.indices = []

    def at(self, position: int) -> list[PreferenceCase]:
        epoch, offset = divmod(position, self.batches)
        if epoch != self.epoch:
            order = torch.randperm(len(self.cases), generator=torch.Generator().manual_seed(self.seed + epoch)).tolist()
            size = self.batches * self.global_size
            self.indices = (order * ((size + len(order) - 1) // len(order)))[:size]
            self.epoch = epoch
        start = offset * self.global_size + self.start
        return [self.cases[i] for i in self.indices[start:start + self.batch_size]]


def preference_inputs(batch: list[Preference]) -> tuple[list[tuple[str, ...]], list[tuple[str, str]]]:
    images = [row.original for row in batch] + [row.retrieved for row in batch]
    reports = [(row.gt, row.prediction) for row in batch] + [(row.prediction, row.gt) for row in batch]
    return images, reports


def joint_inputs(batch: list[PreferenceCase]):
    """Pack valid terms in case order so masked branches cost no model forwards."""
    branches = [(case.explicit, case.latent) for case in batch]
    mask = torch.tensor([[ee is not None, lr is not None] for ee, lr in branches], dtype=torch.bool)
    active = [term for pair in branches for term in pair if term is not None]
    images, reports = preference_inputs(active)
    return images, reports, mask
