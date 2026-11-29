"""ECD filtering and MedKLIP re-ranking for DPO-Clin §4.3."""

import argparse
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

from .cli import positive_int, read_report_map, write_json
from .matching import Entity, all_correct_matches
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


def read_rewrites(path: Path, predictions: dict[str, str]) -> dict[str, str]:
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
            rewrites[case_id] = report
    if predictions.keys() - rewrites.keys():
        raise ValueError(f"{path}: missing rewrites for {len(predictions.keys() - rewrites.keys())} selected cases.")
    return rewrites


def extract_signatures(reports: Iterable[str], features: RaTEFeatures, batch_size: int) -> dict[str, Signature]:
    unique = list(dict.fromkeys(reports))
    signatures = {}
    for start in range(0, len(unique), batch_size):
        batch = unique[start:start + batch_size]
        signatures.update(zip(batch, map(tuple, features.extract(batch)), strict=True))
    return signatures


def assertion_counts(entities: Signature) -> tuple[int, int]:
    return len(entities), sum(entity.assertion == "Absent" for entity in entities)


class ECDIndex:
    def __init__(self, features: RaTEFeatures, predictions: dict[str, str], training: dict[str, Study],
                 batch_size: int, threshold: float):
        self.threshold = threshold
        self.query_signatures = extract_signatures(predictions.values(), features, batch_size)
        wanted_counts = {assertion_counts(signature) for signature in self.query_signatures.values() if signature}
        self.groups = defaultdict(dict)
        if not wanted_counts:
            return

        signatures = extract_signatures((study.report for study in training.values()), features, batch_size)
        # Equal sizes and assertion counts are necessary for a complete ECD match.
        for study in training.values():
            signature = signatures[study.report]
            counts = assertion_counts(signature)
            if counts in wanted_counts:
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

    def candidates(self, signature: Signature) -> list[Study]:
        group = self.groups.get(assertion_counts(signature), [])
        if not group:
            return []
        ids, assertions = self.encode_signature(signature)
        vectors = self.vectors[ids]
        pool = []
        for (candidate_ids, candidate_assertions), studies in group:
            similarities = vectors @ self.vectors[candidate_ids].T
            if all_correct_matches(assertions, candidate_assertions, similarities, self.threshold):
                pool.extend(studies)
        return sorted(pool, key=lambda study: study.case_id)


@dataclass(frozen=True)
class VisualMatch:
    study: Study
    query_image: Path
    candidate_image: Path
    similarity: float


def rank_images(query: Study, pool: list[Study], visual: MedKLIPSpatialEncoder,
                batch_size: int) -> VisualMatch | None:
    query_vectors = visual.encode(list(query.images))
    candidates = [(study, path) for study in pool for path in study.images]
    best = None
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        vectors = visual.encode([path for _, path in batch])
        scores = np.clip(query_vectors @ vectors.T, -1.0, 1.0)
        candidate_column, query_row = np.unravel_index(scores.T.argmax(), scores.T.shape)
        score = float(scores[query_row, candidate_column])
        if best is None or score > best.similarity:
            study, path = batch[candidate_column]
            best = VisualMatch(study, query.images[query_row], path, score)
    return best


def retrieve(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    if not -1 <= args.threshold <= 1:
        raise ValueError("--threshold must be within [-1, 1].")
    if not args.medklip_checkpoint.is_file():
        raise ValueError(f"MedKLIP checkpoint not found: {args.medklip_checkpoint}")
    predictions = read_report_map(args.predictions, allow_empty=True)
    queries = read_studies(args.query_annotation, args.query_split, args.query_image_root)
    if predictions.keys() - queries.keys():
        raise ValueError(f"{len(predictions.keys() - queries.keys())} prediction IDs are missing from the query split.")
    predictions = {key: predictions[key] for key in list(predictions)[:args.limit]}
    rewrites = read_rewrites(args.rewrites, predictions) if args.rewrites else {}
    training = read_studies(args.train_annotation, "train", args.train_image_root)
    shared_dataset = (args.query_annotation.resolve() == args.train_annotation.resolve() or
                      args.query_image_root.resolve() == args.train_image_root.resolve())

    features = RaTEFeatures(args.ner_model, args.embedding_model, args.device, args.batch_size)
    print(f"Indexing {len(training)} training reports for {len(predictions)} queries", flush=True)
    index = ECDIndex(features, predictions, training, args.batch_size, args.threshold)
    candidates = lru_cache(maxsize=128)(index.candidates)
    visual = None
    rows = []
    for case_id, prediction in predictions.items():
        query = queries[case_id]
        query_images = set(query.images)
        pool = [study for study in candidates(index.query_signatures[prediction])
                if not (shared_dataset and study.case_id == case_id)
                and query_images.isdisjoint(study.images)]
        match = None
        if pool:
            if visual is None:
                visual = MedKLIPSpatialEncoder(args.medklip_checkpoint, args.device, args.image_batch_size)
            match = rank_images(query, pool, visual, args.image_batch_size)
        rows.append({
            "case_id": case_id,
            "query_image_paths": [str(path) for path in query.images],
            "prediction": prediction,
            "rewritten_gt": rewrites.get(case_id),
            "text_candidate_count": len(pool),
            "retrieved_case_id": match.study.case_id if match else None,
            "retrieved_image_paths": [str(path) for path in match.study.images] if match else None,
            "matched_query_image_path": str(match.query_image) if match else None,
            "matched_retrieved_image_path": str(match.candidate_image) if match else None,
            "visual_similarity": match.similarity if match else None,
        })
    write_json(args.output, {
        "settings": {"threshold": args.threshold, "ner_model": args.ner_model,
                     "embedding_model": args.embedding_model, "medklip_checkpoint": str(args.medklip_checkpoint),
                     "query_split": args.query_split, "train_split": "train", "train_studies": len(training)},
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
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", default=0.4, type=float)
    parser.add_argument("--ner-model", default=DEFAULT_NER)
    parser.add_argument("--embedding-model", default=DEFAULT_ENCODER)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", default=16, type=positive_int, help="Text batch size.")
    parser.add_argument("--image-batch-size", default=16, type=positive_int)
    parser.add_argument("--limit", type=positive_int, help="Limit queries for a smoke test.")
    try:
        retrieve(parser.parse_args(argv))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
