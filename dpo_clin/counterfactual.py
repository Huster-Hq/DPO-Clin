"""Build RadGraph-verified counterfactual reports for DPO-Clin §4.4."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from .cli import load_diagnosis, write_json
from .graph import RadGraphVerifier
from .matching import Entity, entity_spans, matched_indices
from .ratescore import DEFAULT_ENCODER, DEFAULT_NER, RaTEFeatures
from .retrieval import read_rewrites, read_studies
from .training import DEFAULT_ADAPTER, adapter_factory
from .training.uncertainty import Mention, Risk


def gt_entities(ecd: dict) -> list[Entity]:
    # CM comes first, so a risk's index also addresses its corresponding GT entity.
    pairs = ecd["CM"] + ecd["FA"]
    return [Entity(**pair["gt"]) for pair in pairs] + [Entity(**item) for item in ecd["ME"]]


def entity_kind(label: str) -> str:
    # Assertion is carried by the sentence. The candidate vocabulary represents
    # the underlying entity type, including both present and absent mentions.
    return label.removeprefix("NON-")


def training_vocabulary(cases: list[dict]) -> dict[str, set[str]]:
    vocabulary = defaultdict(set)
    for case in cases:
        for entity in gt_entities(case["ecd"]):
            # NER can occasionally return a wordpiece rather than a full mention.
            text = entity.text.strip()
            kind = entity_kind(entity.label)
            if text not in vocabulary[kind] and entity_spans(case["gt"], [text])[0] is not None:
                vocabulary[kind].add(text)
    return vocabulary


def cm_mentions(case: dict) -> list[Mention]:
    pairs = case["ecd"]["CM"]
    report = case["prediction"]
    # For old ECD exports, recover offsets in prediction order.
    fallback = {}
    if any("prediction_span" not in pair for pair in pairs):
        texts = [pair["prediction"]["text"] for pair in pairs]
        # Older files cannot disambiguate a repeated mention that is also an
        # error. Skip it instead of taking the first occurrence by accident.
        errors = [pair["prediction"] for pair in case["ecd"]["FA"]] + case["ecd"]["EE"]
        ambiguous = {item["text"].casefold() for item in errors}
        fallback = {i: span for i, span in enumerate(entity_spans(report, texts))
                    if texts[i].casefold() not in ambiguous}
    mentions = []
    for i, pair in enumerate(pairs):
        span = pair.get("prediction_span", fallback.get(i))
        if span is None:
            continue
        start, end = span
        text = pair["prediction"]["text"]
        if not 0 <= start < end <= len(report) or (
            "".join(report[start:end].split()).casefold() != "".join(text.split()).casefold()
        ):
            raise ValueError(f"{case['case_id']}: CM span does not match the prediction.")
        mentions.append(Mention(i, start, end, entity_kind(pair["prediction"]["label"])))
    return mentions


def rewrite_targets(ecd: dict, rewritten: str, features: RaTEFeatures, threshold: float) -> dict[int, tuple[int, int]]:
    """Map original GT entities to occurrences in the LLM rewrite, which may reorder or paraphrase them."""
    original = gt_entities(ecd)
    extracted = features.extract([rewritten])[0]
    if not extracted:
        return {}
    spans = entity_spans(rewritten, [item.text for item in extracted])
    scores = features.similarities(original, extracted)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite entity similarities in the rewritten GT.")
    # Resolve repeated present/absent mentions before the one-to-one assignment.
    same_assertion = np.array([[a.assertion == b.assertion for b in extracted] for a in original])
    rows, columns = matched_indices(np.where(same_assertion, np.clip(scores, -1, 1), -np.inf), threshold)
    return {int(i): spans[j] for i, j in zip(rows, columns, strict=True)
            if spans[j] is not None}


def substitute(rewritten: str, risks: list[Risk], targets: dict[int, tuple[int, int]],
               pairs: list[dict]) -> tuple[str, list[dict]] | None:
    """Apply all edits at once and track the new offsets for graph verification."""
    changes = []
    for risk in risks:
        if risk.index not in targets or not risk.replacement:
            return None
        start, end = targets[risk.index]
        pair = pairs[risk.index]
        equivalents = (pair["prediction"]["text"], pair["gt"]["text"], rewritten[start:end])
        if any(risk.replacement.casefold() == text.casefold() for text in equivalents):
            return None
        changes.append((start, end, risk))

    report = ""
    cursor = 0
    edits = []
    for start, end, risk in sorted(changes, key=lambda change: change[0]):
        if start < cursor:
            return None
        report += rewritten[cursor:start]
        position = len(report)
        report += risk.replacement
        edits.append({"cm_index": risk.index, "entropy": risk.entropy, "original": rewritten[start:end],
                      "replacement": risk.replacement, "span": [position, len(report)]})
        cursor = end
    return report + rewritten[cursor:], edits


def construct(case: dict, rewritten: str, images: tuple[str, ...], scorer, features: RaTEFeatures,
              verifier, entropy_threshold: float, matching_threshold: float) -> dict:
    pairs = case["ecd"]["CM"]
    if not pairs:
        return {"verified": False, "status": "no_cm"}
    mentions = cm_mentions(case)
    if len(mentions) != len(pairs):
        return {"verified": False, "status": "unaligned_prediction"}
    risks = scorer(images, case["prediction"], mentions, entropy_threshold)
    if not risks:
        return {"verified": False, "status": "below_threshold"}
    targets = rewrite_targets(case["ecd"], rewritten, features, matching_threshold)
    change = substitute(rewritten, risks, targets, pairs)
    if change is None:
        return {"verified": False, "status": "no_valid_substitution"}
    report, edits = change
    verified = verifier(report, [tuple(edit["span"]) for edit in edits])
    return {"verified": verified, "status": "verified" if verified else "graph_rejected",
            "report": report, "edits": edits}


def build_counterfactuals(reference, *, diagnosis: Path, rewrites: Path, annotation: Path, image_root: Path,
                          output: Path, device: str = "auto", entropy_threshold: float = 0.5,
                          radgraph_cache: Path | None = None) -> None:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if not math.isfinite(entropy_threshold) or entropy_threshold < 0:
        raise ValueError("The entropy threshold must be finite and nonnegative.")
    document = load_diagnosis(diagnosis)
    cases = document["cases"]
    settings = document.get("settings", {})
    studies = read_studies(annotation, "train", image_root)
    predictions = {case["case_id"]: case["prediction"] for case in cases}
    if predictions.keys() - studies.keys():
        raise ValueError("Counterfactual construction requires ECD cases from the training split.")
    reports = read_rewrites(rewrites, predictions)
    if not hasattr(reference, "entity_scorer"):
        raise ValueError("The frozen adapter must implement entity_scorer(vocabulary) for latent risk construction.")
    scorer = reference.entity_scorer(training_vocabulary(cases))
    features = RaTEFeatures(settings.get("ner_model", DEFAULT_NER), settings.get("embedding_model", DEFAULT_ENCODER),
                            device, batch_size=8)
    verifier = RadGraphVerifier(device, radgraph_cache)
    rows = []
    for case in cases:
        key = case["case_id"]
        images = tuple(map(str, studies[key].images))
        latent = construct(case, reports[key], images, scorer, features, verifier, entropy_threshold,
                           settings.get("threshold", 0.4))
        rows.append({"case_id": key, "prediction": predictions[key], "rewritten_gt": reports[key],
                     "source_ecd_counts": {k: len(v) for k, v in case["ecd"].items()}, "latent": latent})
    write_json(output, {"settings": {"entropy_threshold": entropy_threshold, "verification": "radgraph",
                                     "vocabulary": "training_ecd_gt_by_type"}, "cases": rows})
    print(f"Verified {sum(row['latent']['verified'] for row in rows)}/{len(rows)} counterfactuals. Wrote {output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Training JSON with the starting SFT adapter.")
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--rewrites", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--entropy-threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--radgraph-cache", type=Path)
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        factory = adapter_factory(config.get("adapter", DEFAULT_ADAPTER))
        if args.device == "auto":
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        reference = factory(reference=True, **config["model"]).requires_grad_(False).eval().to(args.device)
        build_counterfactuals(reference, diagnosis=args.diagnosis, rewrites=args.rewrites,
                              annotation=args.annotation, image_root=args.image_root, output=args.output,
                              device=args.device, entropy_threshold=args.entropy_threshold,
                              radgraph_cache=args.radgraph_cache)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
