"""Threshold-constrained entity matching from DPO-Clin §4.2."""

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Entity:
    text: str
    label: str
    assertion: Literal["Present", "Absent"]


def _matched_indices(cosines: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    n_pred, n_ref = cosines.shape
    # One dummy per prediction makes it possible to leave any entity unmatched.
    # Losing one real match costs more than changing all real cosine distances.
    unmatched_cost = 2 * min(n_pred, n_ref) + 1
    costs = np.full((n_pred, n_ref + n_pred), unmatched_cost, dtype=float)
    costs[:, :n_ref] = np.where(cosines > threshold, 1 - cosines, np.inf)
    rows, columns = linear_sum_assignment(costs)
    real = columns < n_ref
    return rows[real], columns[real]


def all_correct_matches(
    predicted: np.ndarray, reference: np.ndarray, similarities: np.ndarray, threshold: float,
) -> bool:
    """Test the §4.3 filter using the same assignment as the full ECD diagnosis."""
    if not len(predicted) or len(predicted) != len(reference):
        return False
    cosines = np.clip(similarities, -1.0, 1.0)
    eligible = (cosines > threshold) & (predicted[:, None] == reference[None, :])
    if not eligible.any(axis=0).all() or not eligible.any(axis=1).all():
        return False
    rows, columns = _matched_indices(cosines, threshold)
    return len(rows) == len(predicted) and np.array_equal(predicted[rows], reference[columns])


def match_entities(
    predicted: list[Entity],
    reference: list[Entity],
    similarities: np.ndarray,
    threshold: float,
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
        rows, columns = _matched_indices(cosines, threshold)
        for i, j in zip(rows, columns):
            matched_pred.add(i)
            matched_ref.add(j)
            pred, gt = predicted[i], reference[j]
            category = "CM" if pred.assertion == gt.assertion else "FA"
            sets[category].append({"prediction": asdict(pred), "gt": asdict(gt),
                                   "cosine_similarity": float(cosines[i, j])})

    sets["ME"] = [asdict(entity) for j, entity in enumerate(reference) if j not in matched_ref]
    sets["EE"] = [asdict(entity) for i, entity in enumerate(predicted) if i not in matched_pred]
    return sets
