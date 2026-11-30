from dataclasses import dataclass
import json
from pathlib import Path

import torch


@dataclass(frozen=True)
class Preference:
    original: tuple[str, ...]
    retrieved: tuple[str, ...]
    gt: str
    prediction: str


def read_preferences(path: Path) -> list[Preference]:
    document = json.loads(path.read_text(encoding="utf-8"))
    cases = document.get("cases") if isinstance(document, dict) else None
    if not isinstance(cases, list):
        raise ValueError(f"{path} must contain a retrieval 'cases' list.")
    result = []
    seen = set()
    for row in cases:
        case_id = row.get("case_id") if isinstance(row, dict) else None
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError(f"{path} contains an invalid or duplicate case_id.")
        seen.add(case_id)
        if row.get("retrieved_case_id") is None:
            continue  # No retrieved study means this M²DPO term is masked out.
        original, retrieved = row.get("query_image_paths"), row.get("retrieved_image_paths")
        for images in (original, retrieved):
            if not isinstance(images, list) or not images or any(not isinstance(x, str) or not x for x in images):
                raise ValueError(f"{case_id}: expected two nonempty study image lists.")
        gt, prediction = row.get("rewritten_gt"), row.get("prediction")
        if any(not isinstance(text, str) or not text.strip() for text in (gt, prediction)):
            raise ValueError(f"{case_id}: expected the prediction and a nonempty rewritten_gt.")
        if gt.strip() == prediction.strip() or not set(original).isdisjoint(retrieved):
            continue
        result.append(Preference(tuple(original), tuple(retrieved), gt, prediction))
    if not result:
        raise ValueError(f"{path} has no usable M²DPO quadruplets.")
    return result


class DistributedBatches:
    """Deterministic round-local batches with a resumable microbatch position."""

    def __init__(self, cases: list[Preference], batch_size: int, rank: int, world: int, seed: int):
        self.cases, self.batch_size, self.seed = cases, batch_size, seed
        self.global_size = batch_size * world
        self.start = rank * batch_size
        self.batches = (len(cases) + self.global_size - 1) // self.global_size
        self.epoch = -1
        self.indices = []

    def at(self, position: int) -> list[Preference]:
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
