"""ECD filtering and MedKLIP re-ranking for DPO-Clin §4.3."""

import argparse
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from .cli import positive_int, read_report_map, write_json
from .matching import Entity, MatchCounts, count_matches
from .medklip import MedKLIPSpatialEncoder
from .ratescore import DEFAULT_ENCODER, DEFAULT_NER, RaTEFeatures

Signature = tuple[Entity, ...]


@dataclass(frozen=True)
class Study:
    case_id: str
    images: tuple[Path, ...]
    report: str


def read_studies(annotation: Path, split: str, image_root: Path) -> dict[str, Study]:
    document = json.loads(annotation.read_text(encoding="utf-8-sig"))
    rows = document.get(split) if isinstance(document, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{annotation} must contain a nonempty {split!r} list.")
    studies = {}
    root = image_root.resolve()
    if not root.is_dir():
        raise ValueError(f"Image root is not a directory: {image_root}")
    for pos, row in enumerate(rows, start=1):
        case_id = row.get("id") if isinstance(row, dict) else None
        if isinstance(case_id, int) and not isinstance(case_id, bool):
            case_id = str(case_id)
        if not isinstance(case_id, str) or not case_id.strip() or case_id in studies:
            raise ValueError(f"{annotation}: missing or duplicate ID in {split} row {pos}.")
        paths = row.get("image_path")
        if isinstance(paths, str):
            paths = [paths]
        if not isinstance(paths, list) or not paths or any(
            not isinstance(path, str) or not path.strip() or ".." in Path(path).parts for path in paths
        ):
            raise ValueError(f"{annotation}: invalid image_path for case {case_id!r}.")
        report = row.get("report", None if split == "train" else "")
        if not isinstance(report, str):
            raise ValueError(f"{annotation}: invalid report for case {case_id!r}.")
        studies[case_id] = Study(case_id, tuple(dict.fromkeys(root / path for path in paths)), report)
    return studies


def read_rewrite_rows(path: Path, predictions: dict[str, str]) -> dict[str, dict]:
    rewrites = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            row = json.loads(line)
            case_id = row.get("case_id") if isinstance(row, dict) else None
            if not isinstance(case_id, str):
                raise ValueError(f"{path}: missing case_id at row {number}.")
            if case_id not in predictions:
                continue
            report = row.get("rewritten_gt")
            if case_id in rewrites or row.get("prediction") != predictions[case_id] or (
                not isinstance(report, str) or not report.strip()
            ):
                raise ValueError(f"{path}: invalid or mismatched rewrite for case {case_id!r}.")
            rewrites[case_id] = row
    if predictions.keys() - rewrites.keys():
        raise ValueError(f"{path}: missing rewrites for {len(predictions.keys() - rewrites.keys())} selected cases.")
    return rewrites


def read_rewrites(path: Path, predictions: dict[str, str]) -> dict[str, str]:
    return {key: row["rewritten_gt"] for key, row in read_rewrite_rows(path, predictions).items()}


def read_counterfactuals(path: Path, rewrites: dict[str, dict]) -> tuple[dict, dict[str, dict]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for row in document["cases"]:
        key = row["case_id"]
        if key not in rewrites:
            continue
        rewrite = rewrites[key]
        if key in rows or any(row.get(field) != rewrite[field] for field in ("prediction", "rewritten_gt")):
            raise ValueError(f"{path}: duplicate or mismatched counterfactual for case {key!r}.")
        counts = row.get("source_ecd_counts")
        if not isinstance(counts, dict) or counts != rewrite.get("source_ecd_counts", counts):
            raise ValueError(f"{path}: inconsistent source ECD counts for case {key!r}.")
        latent = row.get("latent")
        if not isinstance(latent, dict) or type(latent.get("verified")) is not bool:
            raise ValueError(f"{path}: expected a graph verification result for case {key!r}.")
        if latent["verified"]:
            negative = latent.get("report")
            if not isinstance(negative, str) or not negative.strip() or negative.strip() == rewrite["rewritten_gt"].strip():
                raise ValueError(f"{path}: expected a distinct counterfactual report for case {key!r}.")
        rows[key] = row
    if rows.keys() != rewrites.keys():
        raise ValueError(f"{path}: missing counterfactual results for selected cases.")
    return document["settings"], rows


def extract_signatures(reports: Iterable[str], features: RaTEFeatures, batch_size: int) -> dict[str, Signature]:
    unique = list(dict.fromkeys(reports))
    signatures = {}
    for start in range(0, len(unique), batch_size):
        batch = unique[start:start + batch_size]
        signatures.update(zip(batch, map(tuple, features.extract(batch)), strict=True))
    return signatures


def assertion_counts(entities: Signature) -> tuple[int, int]:
    return len(entities), sum(entity.assertion == "Absent" for entity in entities)


def optimistic_counts(query: tuple[int, int], candidate: tuple[int, int]) -> MatchCounts:
    """Best possible ECD counts given report sizes and assertion totals alone."""
    n, n_absent = query
    m, m_absent = candidate
    matched = min(n, m)
    cm = min(n_absent, m_absent) + min(n - n_absent, m - m_absent)
    return MatchCounts(cm=cm, fa=matched - cm, me=m - matched, ee=n - matched)


@dataclass(frozen=True)
class TextMatch:
    study: Study
    counts: MatchCounts


class ECDIndex:
    def __init__(self, features: RaTEFeatures, predictions: dict[str, str], training: dict[str, Study],
                 batch_size: int, threshold: float, text_score_threshold: float, strict_text: bool,
                 counterfactuals: Iterable[str] = ()):
        self.threshold = threshold
        self.text_score_threshold = text_score_threshold
        self.strict_text = strict_text
        self.query_signatures = extract_signatures(chain(predictions.values(), counterfactuals), features, batch_size)
        wanted_counts = {assertion_counts(signature) for signature in self.query_signatures.values() if signature}
        self.groups = defaultdict(dict)
        if not wanted_counts:
            return

        @lru_cache(maxsize=None)
        def can_match(counts: tuple[int, int]) -> bool:
            return any(self.accepts(optimistic_counts(query, counts)) for query in wanted_counts)

        signatures = extract_signatures((study.report for study in training.values()), features, batch_size)
        for study in training.values():
            signature = signatures[study.report]
            counts = assertion_counts(signature)
            if can_match(counts):
                self.groups[counts].setdefault(signature, []).append(study)
        if not self.groups:
            return

        entities_by_text = {}
        for signature in self.query_signatures.values():
            entities_by_text.update((entity.text, entity) for entity in signature)
        for group in self.groups.values():
            for signature in group:
                entities_by_text.update((entity.text, entity) for entity in signature)
        entities = list(entities_by_text.values())
        self.rows = {entity.text: row for row, entity in enumerate(entities)}
        self.vectors = np.concatenate([features.embed(entities[i:i + batch_size])
                                       for i in range(0, len(entities), batch_size)])
        if not np.isfinite(self.vectors).all():
            raise ValueError("BioLORD returned nonfinite entity embeddings.")

        self.groups = {
            counts: [(self.encode_signature(signature), studies) for signature, studies in group.items()]
            for counts, group in self.groups.items()
        }

    def encode_signature(self, signature: Signature) -> tuple[np.ndarray, np.ndarray]:
        return (np.array([self.rows[entity.text] for entity in signature], dtype=np.intp),
                np.array([entity.assertion == "Absent" for entity in signature], dtype=bool))

    def accepts(self, counts: MatchCounts) -> bool:
        if self.strict_text:
            return counts.cm > 0 and not (counts.fa or counts.me or counts.ee)
        return counts.score > self.text_score_threshold

    def candidates(self, signature: Signature) -> list[TextMatch]:
        if not signature or not self.groups:
            return []
        query_counts = assertion_counts(signature)
        ids, assertions = self.encode_signature(signature)
        vectors = self.vectors[ids]
        pool = []
        for candidate_counts, group in self.groups.items():
            if not self.accepts(optimistic_counts(query_counts, candidate_counts)):
                continue
            for (candidate_ids, candidate_assertions), studies in group:
                similarities = vectors @ self.vectors[candidate_ids].T
                counts = count_matches(assertions, candidate_assertions, similarities, self.threshold)
                if self.accepts(counts):
                    pool.extend(TextMatch(study, counts) for study in studies)
        return sorted(pool, key=lambda candidate: candidate.study.case_id)


@dataclass(frozen=True)
class ViewMatch:
    query_image: Path
    candidate_image: Path
    similarity: float


@dataclass(frozen=True)
class VisualMatch:
    candidate: TextMatch
    views: tuple[ViewMatch, ...]
    score_sum: float


def rank_images(query: Study, pool: list[TextMatch], visual: MedKLIPSpatialEncoder,
                batch_size: int) -> VisualMatch | None:
    query_vectors = visual.encode(list(query.images))
    best = None
    for start in range(0, len(pool), batch_size):
        batch = pool[start:start + batch_size]
        vectors = visual.encode([path for candidate in batch for path in candidate.study.images])
        batch_scores = np.clip(query_vectors @ vectors.T, -1.0, 1.0)
        offset = 0
        for candidate in batch:
            width = len(candidate.study.images)
            scores = batch_scores[:, offset:offset + width]
            offset += width
            rows, columns = linear_sum_assignment(scores, maximize=True)
            if len(rows) != len(query.images):
                continue
            score_sum = float(scores[rows, columns].sum(dtype=np.float64))
            if best is None or score_sum > best.score_sum:
                views = tuple(ViewMatch(query.images[i], candidate.study.images[j], float(scores[i, j]))
                              for i, j in zip(rows, columns, strict=True))
                best = VisualMatch(candidate, views, score_sum)
    return best


def retrieve(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    if not -1 <= args.threshold <= 1:
        raise ValueError("--threshold must be within [-1, 1].")
    if not 0 <= args.text_score_threshold < 1:
        raise ValueError("--text-score-threshold must be within [0, 1).")
    if not args.medklip_checkpoint.is_file():
        raise ValueError(f"MedKLIP checkpoint not found: {args.medklip_checkpoint}")
    predictions = read_report_map(args.predictions, allow_empty=True)
    queries = read_studies(args.query_annotation, args.query_split, args.query_image_root)
    if predictions.keys() - queries.keys():
        raise ValueError(f"{len(predictions.keys() - queries.keys())} prediction IDs are missing from the query split.")
    predictions = {key: predictions[key] for key in list(predictions)[:args.limit]}
    rewrites = read_rewrite_rows(args.rewrites, predictions) if args.rewrites else {}
    risk_settings, risks = {}, {}
    if args.counterfactuals:
        if not rewrites:
            raise ValueError("--counterfactuals requires --rewrites.")
        risk_settings, risks = read_counterfactuals(args.counterfactuals, rewrites)
    training = read_studies(args.train_annotation, "train", args.train_image_root)
    shared_dataset = (args.query_annotation.resolve() == args.train_annotation.resolve() or
                      args.query_image_root.resolve() == args.train_image_root.resolve())

    features = RaTEFeatures(args.ner_model, args.embedding_model, args.device, args.batch_size)
    print(f"Indexing {len(training)} training reports for {len(predictions)} queries", flush=True)
    negatives = (row["latent"]["report"] for row in risks.values() if row["latent"]["verified"])
    index = ECDIndex(features, predictions, training, args.batch_size, args.threshold,
                     args.text_score_threshold, args.strict_text, negatives)
    candidates = lru_cache(maxsize=128)(index.candidates)
    visual = None

    def search(query: Study, report: str) -> dict:
        nonlocal visual
        query_images = set(query.images)
        pool = [candidate for candidate in candidates(index.query_signatures[report])
                if not (shared_dataset and candidate.study.case_id == query.case_id)
                and query_images.isdisjoint(candidate.study.images)]
        # A candidate can contribute only if every query view can be assigned to a distinct image.
        visual_pool = [candidate for candidate in pool if len(candidate.study.images) >= len(query.images)]
        match = None
        if visual_pool:
            if visual is None:
                visual = MedKLIPSpatialEncoder(args.medklip_checkpoint, args.device, args.image_batch_size)
            match = rank_images(query, visual_pool, visual, args.image_batch_size)
        study = match.candidate.study if match else None
        counts = match.candidate.counts if match else None
        best_view = max(match.views, key=lambda view: view.similarity) if match else None
        return {
            "text_candidate_count": len(pool),
            "visual_candidate_count": len(visual_pool),
            "text_score": counts.score if counts else None,
            "text_ecd_counts": {"CM": counts.cm, "FA": counts.fa, "ME": counts.me, "EE": counts.ee} if counts else None,
            "retrieved_case_id": study.case_id if study else None,
            "retrieved_image_paths": [str(path) for path in study.images] if study else None,
            "matched_query_image_path": str(best_view.query_image) if best_view else None,
            "matched_retrieved_image_path": str(best_view.candidate_image) if best_view else None,
            "matched_view_pairs": [{"query_image_path": str(view.query_image),
                                    "retrieved_image_path": str(view.candidate_image),
                                    "cosine_similarity": view.similarity} for view in match.views] if match else [],
            "visual_similarity_sum": match.score_sum if match else None,
            "visual_similarity": match.score_sum / len(match.views) if match else None,
        }

    rows = []
    for case_id, prediction in predictions.items():
        query = queries[case_id]
        rewrite = rewrites.get(case_id, {})
        row = {"case_id": case_id, "query_image_paths": [str(path) for path in query.images],
               "prediction": prediction, "rewritten_gt": rewrite.get("rewritten_gt"),
               **search(query, prediction)}
        if "source_ecd_counts" in rewrite:
            row["source_ecd_counts"] = rewrite["source_ecd_counts"]
        if risks:
            row["source_ecd_counts"] = risks[case_id]["source_ecd_counts"]
            latent = risks[case_id]["latent"]
            # The counterfactual has its own text pool and its own visual match,
            # even when the explicit branch has no usable training image.
            if latent["verified"]:
                latent.update(search(query, latent["report"]))
            row["latent"] = latent
        rows.append(row)
    write_json(args.output, {
        "settings": {"threshold": args.threshold, "ner_model": args.ner_model,
                     "embedding_model": args.embedding_model, "medklip_checkpoint": str(args.medklip_checkpoint),
                     "query_split": args.query_split, "train_split": "train", "train_studies": len(training),
                     "text_filter": "strict" if args.strict_text else "weighted",
                     "latent_risk": risk_settings or None,
                     "text_score_threshold": None if args.strict_text else args.text_score_threshold,
                     "visual_ranking": "one_to_one_cosine_sum"},
        "cases": rows,
    })
    count = sum(row["retrieved_case_id"] is not None for row in rows)
    print(f"Retrieved images for {count}/{len(rows)} queries. Wrote {args.output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--query-annotation", required=True, type=Path)
    parser.add_argument("--query-image-root", required=True, type=Path)
    parser.add_argument("--query-split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--train-annotation", required=True, type=Path)
    parser.add_argument("--train-image-root", required=True, type=Path)
    parser.add_argument("--medklip-checkpoint", required=True, type=Path)
    parser.add_argument("--rewrites", type=Path, help="Optional JSONL from dpo-clin-ecd rewrite.")
    parser.add_argument("--counterfactuals", type=Path, help="Verified §4.4 reports from dpo-clin-counterfactual.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", default=0.4, type=float)
    text_filter = parser.add_mutually_exclusive_group()
    text_filter.add_argument("--text-score-threshold", default=0.9, type=float,
                             help="Require a weighted text score strictly above this value (default: %(default)s).")
    text_filter.add_argument("--strict-text", action="store_true", help="Use the §4.3 zero-error text filter.")
    parser.add_argument("--ner-model", default=DEFAULT_NER)
    parser.add_argument("--embedding-model", default=DEFAULT_ENCODER)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", default=16, type=positive_int, help="Text batch size.")
    parser.add_argument("--image-batch-size", default=16, type=positive_int)
    parser.add_argument("--limit", type=positive_int, help="Limit queries for a smoke test.")
    try:
        retrieve(parser.parse_args(argv))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
