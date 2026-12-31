"""Threshold-constrained entity matching from DPO-Clin §4.2."""

from dataclasses import asdict, dataclass
import re
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Entity:
    text: str
    label: str
    assertion: Literal["Present", "Absent"]


def entity_spans(report: str, texts: list[str]) -> list[tuple[int, int] | None]:
    """Recover RaTE-NER mentions in extraction order, including repeated words."""
    spans = []
    cursor = 0
    for text in texts:
        # Decoding can insert spaces around punctuation, e.g. "left - sided".
        parts = re.findall(r"\w+|[^\w\s]", text)
        pattern = r"\s*".join(map(re.escape, parts))
        match = re.compile(r"(?<!\w)" + pattern + r"(?!\w)", re.IGNORECASE).search(report, cursor)
        if parts and match:
            spans.append(match.span())
            cursor = match.end()
        else:
            spans.append(None)
    return spans


def matched_indices(cosines: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    n_pred, n_ref = cosines.shape
    # One dummy per prediction makes it possible to leave any entity unmatched.
    # Losing one real match costs more than changing all real cosine distances.
    unmatched_cost = 2 * min(n_pred, n_ref) + 1
    costs = np.full((n_pred, n_ref + n_pred), unmatched_cost, dtype=float)
    costs[:, :n_ref] = np.where(cosines > threshold, 1 - cosines, np.inf)
    rows, columns = linear_sum_assignment(costs)
    real = columns < n_ref
    return rows[real], columns[real]


@dataclass(frozen=True)
class MatchCounts:
    cm: int
    fa: int
    me: int
    ee: int

    @property
    def score(self) -> float:
        if not self.cm:
            return 0.0
        return 2 * self.cm / (2 * self.cm + 2 * self.ee + self.me + self.fa)


def count_matches(
    predicted: np.ndarray, reference: np.ndarray, similarities: np.ndarray, threshold: float,
) -> MatchCounts:
    """Count the four ECD sets using the same assignment as the full diagnosis."""
    cosines = np.clip(similarities, -1.0, 1.0)
    rows, columns = matched_indices(cosines, threshold)
    cm = int(np.count_nonzero(predicted[rows] == reference[columns]))
    return MatchCounts(cm=cm, fa=len(rows) - cm, me=len(reference) - len(rows), ee=len(predicted) - len(rows))


def match_entities(
    predicted: list[Entity],
    reference: list[Entity],
    similarities: np.ndarray,
    threshold: float,
    *,
    prediction_text: str | None = None,
) -> dict[str, list[dict]]:
    """Maximize admissible match count, then minimize total cosine distance."""
    n_pred, n_ref = len(predicted), len(reference)
    if similarities.shape != (n_pred, n_ref):
        raise ValueError("The cosine matrix must have one row and column per entity.")
    if not np.isfinite(similarities).all() or not -1 <= threshold <= 1:
        raise ValueError("Cosines must be finite and the threshold must be within [-1, 1].")

    sets = {"CM": [], "FA": [], "ME": [], "EE": []}
    matched_pred, matched_ref = set(), set()
    if n_pred and n_ref:
        cosines = np.clip(similarities, -1.0, 1.0)
        rows, columns = matched_indices(cosines, threshold)
        if prediction_text is not None:
            spans = entity_spans(prediction_text, [entity.text for entity in predicted])
        for i, j in zip(rows, columns):
            matched_pred.add(i)
            matched_ref.add(j)
            pred, gt = predicted[i], reference[j]
            category = "CM" if pred.assertion == gt.assertion else "FA"
            sets[category].append({"prediction": asdict(pred), "gt": asdict(gt),
                                   "cosine_similarity": float(cosines[i, j])})
            if category == "CM" and prediction_text is not None:
                sets[category][-1]["prediction_span"] = spans[i]

    sets["ME"] = [asdict(entity) for j, entity in enumerate(reference) if j not in matched_ref]
    sets["EE"] = [asdict(entity) for i, entity in enumerate(predicted) if i not in matched_pred]
    return sets
