import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dpo_clin.matching import Entity, MatchCounts, count_matches
from dpo_clin.retrieval import main


class RetrievalTests(unittest.TestCase):
    def test_text_filter_uses_ecd_assignment_before_checking_assertions(self):
        assertions = np.array([False, True])
        self.assertEqual(count_matches(assertions, assertions, np.array([[0.6, 0.9], [0.9, 0.6]]), 0.4),
                         MatchCounts(cm=0, fa=2, me=0, ee=0))
        self.assertEqual(count_matches(assertions, assertions, np.diag([0.9, 0.4]), 0.4),
                         MatchCounts(cm=1, fa=0, me=1, ee=1))

    def test_weighted_score_and_strict_boundary(self):
        self.assertEqual(MatchCounts(cm=0, fa=0, me=0, ee=0).score, 0)
        self.assertEqual(MatchCounts(cm=9, fa=0, me=0, ee=1).score, 0.9)
        self.assertGreater(MatchCounts(cm=5, fa=0, me=1, ee=0).score, 0.9)
        self.assertLess(MatchCounts(cm=5, fa=0, me=0, ee=1).score, 0.9)

    def test_cli_ranks_only_training_images_that_pass_ecd(self):
        present = Entity("effusion", "DISEASE", "Present")
        absent = Entity("effusion", "NON-DISEASE", "Absent")
        reports = {"predicted": [present] * 5, "concordant": [present] * 5, "contradicts": [absent] * 5,
                   "near": [present] * 6, "empty": []}
        seen_images = []

        class TextFeatures:
            def extract(self, texts):
                return [reports[text] for text in texts]

            def embed(self, entities):
                return np.ones((len(entities), 1), dtype=np.float32)

        class VisualFeatures:
            def encode(self, paths):
                vectors = {"anchor.png": [1, 0], "anchor-side.png": [0, 1],
                           "weaker.png": [0.8, 0.6], "matched.png": [0.1, np.sqrt(0.99)],
                           "near.png": [0, 1], "poor.png": [-1, 0]}
                seen_images.extend(path.name for path in paths)
                return np.array([vectors[path.name] for path in paths])

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotation, predictions, rewrites, output, checkpoint = (
                root / name for name in ("annotation.json", "pred.json", "rewrites.jsonl", "out.json", "weights.pth")
            )
            annotation.write_text(json.dumps({
                "train": [
                    {"id": "query", "image_path": "same-study.png", "report": "concordant"},
                    {"id": "duplicate", "image_path": "anchor.png", "report": "concordant"},
                    {"id": "contradiction", "image_path": "never-score.png", "report": "contradicts"},
                    {"id": "incomplete", "image_path": "never-score.png", "report": "concordant"},
                    {"id": "winner", "image_path": ["matched.png", "weaker.png"], "report": "concordant"},
                    {"id": "near", "image_path": ["near.png", "poor.png"], "report": "near"},
                ],
                "test": [
                    {"id": "query", "image_path": ["anchor.png", "anchor-side.png"]},
                    {"id": "no-match", "image_path": "no-match.png"},
                ],
            }), encoding="utf-8")
            predictions.write_text(json.dumps({"query": ["predicted"], "no-match": "empty"}), encoding="utf-8")
            rewrites.write_text("\n".join(json.dumps({"case_id": key, "prediction": pred, "rewritten_gt": "GT"})
                                          for key, pred in (("query", "predicted"), ("no-match", "empty")))
                                + "\n", encoding="utf-8")
            checkpoint.touch()
            with patch("dpo_clin.retrieval.RaTEFeatures", return_value=TextFeatures()), patch(
                "dpo_clin.retrieval.MedKLIPSpatialEncoder", return_value=VisualFeatures(),
            ):
                argv = [
                    "--query-annotation", str(annotation), "--train-annotation", str(annotation),
                    "--query-image-root", str(root), "--train-image-root", str(root),
                    "--predictions", str(predictions), "--rewrites", str(rewrites),
                    "--medklip-checkpoint", str(checkpoint), "--image-batch-size", "1",
                ]
                self.assertEqual(main([*argv, "--output", str(output)]), 0)
                found, missing = json.loads(output.read_text(encoding="utf-8"))["cases"]
                strict_output = root / "strict.json"
                self.assertEqual(main([*argv, "--strict-text", "--output", str(strict_output)]), 0)
                strict_found = json.loads(strict_output.read_text(encoding="utf-8"))["cases"][0]

        self.assertEqual(strict_found["text_candidate_count"], 2)
        self.assertEqual(strict_found["retrieved_case_id"], "winner")
        self.assertEqual(found["text_candidate_count"], 3)
        self.assertEqual(found["visual_candidate_count"], 2)
        self.assertEqual(found["retrieved_case_id"], "winner")
        self.assertEqual(Path(found["matched_query_image_path"]).name, "anchor-side.png")
        self.assertEqual(Path(found["matched_retrieved_image_path"]).name, "matched.png")
        pairs = found["matched_view_pairs"]
        self.assertEqual([(Path(pair["query_image_path"]).name, Path(pair["retrieved_image_path"]).name)
                          for pair in pairs], [("anchor.png", "weaker.png"), ("anchor-side.png", "matched.png")])
        self.assertAlmostEqual(found["visual_similarity_sum"], 0.8 + np.sqrt(0.99))
        self.assertAlmostEqual(found["visual_similarity"], found["visual_similarity_sum"] / 2)
        self.assertEqual(found["text_score"], 1.0)
        self.assertEqual(found["text_ecd_counts"], {"CM": 5, "FA": 0, "ME": 0, "EE": 0})
        self.assertEqual(found["rewritten_gt"], "GT")
        self.assertEqual(missing["text_candidate_count"], 0)
        self.assertIsNone(missing["retrieved_case_id"])
        self.assertEqual(set(seen_images), {"anchor.png", "anchor-side.png", "weaker.png", "matched.png", "near.png", "poor.png"})
