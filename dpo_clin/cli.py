"""Command line interface for the two stages of DPO-Clin ECD."""

import argparse
from collections.abc import Iterator
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from openai import OpenAI

from .matching import match_entities
from .ratescore import DEFAULT_ENCODER, DEFAULT_NER, RaTEFeatures
from .rewrite import APISettings, OpenAIRewriter

ECD_SETS = {"CM", "FA", "ME", "EE"}


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def read_report_map(path: Path, *, allow_empty: bool) -> dict[str, str]:
    reports = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(reports, dict) or not reports:
        raise ValueError(f"{path} must contain a nonempty JSON object keyed by case ID.")
    for case_id, value in reports.items():
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if not isinstance(value, str) or (not allow_empty and not value.strip()):
            raise ValueError(f"{path}: expected one report string for case {case_id!r}.")
        reports[case_id] = value
    return reports


def write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        pending = Path(handle.name)
        try:
            json.dump(document, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            os.link(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def diagnose(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    predictions = read_report_map(args.predictions, allow_empty=True)
    references = read_report_map(args.references, allow_empty=False)
    if predictions.keys() != references.keys():
        raise ValueError(
            f"Case IDs differ: {len(predictions.keys() - references.keys())} prediction-only and "
            f"{len(references.keys() - predictions.keys())} reference-only."
        )
    threshold = args.threshold
    if not -1 <= threshold <= 1:
        raise ValueError("--threshold must be within [-1, 1].")
    ner_model = args.ner_model or DEFAULT_NER
    features = RaTEFeatures(ner_model, args.embedding_model, args.device, args.batch_size)
    ids = list(predictions)[:args.limit]
    cases = []
    for start in range(0, len(ids), args.batch_size):
        batch = ids[start:start + args.batch_size]
        texts = [text for case_id in batch for text in (predictions[case_id], references[case_id])]
        entities = features.extract(texts)
        for index, case_id in enumerate(batch):
            predicted, gt = entities[2 * index:2 * index + 2]
            sets = match_entities(predicted, gt, features.similarities(predicted, gt), threshold,
                                  prediction_text=predictions[case_id])
            cases.append({"case_id": case_id, "prediction": predictions[case_id],
                          "gt": references[case_id], "ecd": sets})
    write_json(args.output, {"settings": {"domain": "cxr", "threshold": threshold,
                                         "ner_model": ner_model, "embedding_model": args.embedding_model},
                             "cases": cases})
    print(f"Wrote ECD diagnostics for {len(cases)} cases to {args.output}")


def load_diagnosis(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    cases = document.get("cases") if isinstance(document, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path} must contain a nonempty ECD cases list.")
    seen = set()
    for number, case in enumerate(cases, start=1):
        if not isinstance(case, dict) or any(
            not isinstance(case.get(field), str) for field in ("case_id", "prediction", "gt")
        ) or not case["gt"].strip():
            raise ValueError(f"Invalid case at position {number} in {path}.")
        sets = case.get("ecd")
        if not isinstance(sets, dict) or sets.keys() != ECD_SETS or any(
            not isinstance(value, list) for value in sets.values()
        ):
            raise ValueError(f"Invalid ECD sets at position {number} in {path}.")
        if case["case_id"] in seen:
            raise ValueError(f"Duplicate case ID at position {number} in {path}.")
        seen.add(case["case_id"])
    return document


def read_diagnosis(path: Path) -> list[dict]:
    return load_diagnosis(path)["cases"]


def pending_cases(handle, cases: list[dict], rewriter: OpenAIRewriter) -> Iterator[dict]:
    completed = 0
    handle.seek(0)
    for line in handle:
        if completed >= len(cases) or not line.endswith("\n"):
            raise ValueError("Existing rewrite output is incomplete or has extra cases.")
        saved = json.loads(line)
        case = cases[completed]
        if not isinstance(saved, dict) or saved.get("case_id") != case["case_id"] or (
            saved.get("request_sha256") != rewriter.fingerprint(case)
        ) or not isinstance(saved.get("rewritten_gt"), str) or not saved["rewritten_gt"].strip():
            raise ValueError("Existing rewrite output does not match this input, prompt, endpoint, and model.")
        completed += 1
    yield from cases[completed:]


def rewrite(args: argparse.Namespace) -> None:
    cases = read_diagnosis(args.diagnosis)[:args.limit]
    if args.output.resolve() in {args.config.resolve(), args.diagnosis.resolve()}:
        raise ValueError("Rewrite output must differ from the configuration and diagnosis paths.")
    settings = APISettings.load(args.config)
    rewriter = OpenAIRewriter(settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    mode = "a+" if args.resume else "x+"
    with open(args.output, mode, encoding="utf-8", newline="\n",
              opener=lambda path, flags: os.open(path, flags, 0o600)) as handle, OpenAI(
        base_url=settings.base_url, api_key=settings.api_key, timeout=60, max_retries=2,
    ) as client:
        for case in pending_cases(handle, cases, rewriter):
            try:
                rewritten = rewriter.rewrite(client, case)
            except RuntimeError as exc:
                raise RuntimeError(f"Case {case['case_id']!r}: {exc}") from None
            row = {"case_id": case["case_id"], "prediction": case["prediction"], "rewritten_gt": rewritten,
                   "source_ecd_counts": {key: len(items) for key, items in case["ecd"].items()},
                   "model": settings.model, "request_sha256": rewriter.fingerprint(case)}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            count += 1
    print(f"Wrote {count} GT rewrites to {args.output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extraction = subparsers.add_parser("diagnose", help="Extract entities and compute CM, FA, ME, and EE.")
    extraction.add_argument("--predictions", required=True, type=Path)
    extraction.add_argument("--references", required=True, type=Path)
    extraction.add_argument("--output", required=True, type=Path)
    extraction.add_argument("--threshold", type=float, default=0.4,
                            help="Cosine similarity threshold (default: %(default)s).")
    extraction.add_argument("--ner-model", help=f"Override the default RaTE-NER checkpoint ({DEFAULT_NER}).")
    extraction.add_argument("--embedding-model", default=DEFAULT_ENCODER)
    extraction.add_argument("--device", default="auto", help="auto, cpu, cuda, or for example cuda:1.")
    extraction.add_argument("--batch-size", default=8, type=positive_int)
    extraction.add_argument("--limit", type=positive_int)
    extraction.set_defaults(run=diagnose)

    rewriting = subparsers.add_parser("rewrite", help="Generate a style-aligned GT from ECD diagnostics.")
    rewriting.add_argument("--diagnosis", required=True, type=Path)
    rewriting.add_argument("--output", required=True, type=Path)
    rewriting.add_argument("--config", type=Path, default=Path("openai.local.json"))
    rewriting.add_argument("--limit", type=positive_int)
    rewriting.add_argument("--resume", action="store_true", help="Keep matching completed rows and continue.")
    rewriting.set_defaults(run=rewrite)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
