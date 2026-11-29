import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dpo_clin.matching import Entity, all_correct_matches
from dpo_clin.retrieval import main


class RetrievalTests(unittest.TestCase):
    def test_text_filter_uses_ecd_assignment_before_checking_assertions(self):
        assertions = np.array([False, True])
        self.assertFalse(all_correct_matches(assertions, assertions, np.array([[0.6, 0.9], [0.9, 0.6]]), 0.4))
        self.assertFalse(all_correct_matches(assertions, assertions, np.diag([0.9, 0.4]), 0.4))
        self.assertTrue(all_correct_matches(assertions, assertions, np.diag([0.9, 0.8]), 0.4))

    def test_cli_ranks_only_training_images_that_pass_ecd(self):
        present = Entity("effusion", "DISEASE", "Present")
        absent = Entity("effusion", "NON-DISEASE", "Absent")
        reports = {"predicted": [present], "concordant": [present], "contradicts": [absent], "empty": []}
        seen_images = []

        class TextFeatures:
            def extract(self, texts):
                return [reports[text] for text in texts]

            def embed(self, entities):
                return np.ones((len(entities), 1), dtype=np.float32)

        class VisualFeatures:
            def encode(self, paths):
                vectors = {"anchor.png": [1, 0], "anchor-side.png": [0, 1],
                           "weaker.png": [0.8, 0.6], "matched.png": [0, 1]}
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
                    {"id": "weaker", "image_path": "weaker.png", "report": "concordant"},
                    {"id": "winner", "image_path": ["weaker.png", "matched.png"], "report": "concordant"},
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
                self.assertEqual(main([
                    "--query-annotation", str(annotation), "--train-annotation", str(annotation),
                    "--query-image-root", str(root), "--train-image-root", str(root),
                    "--predictions", str(predictions), "--rewrites", str(rewrites),
                    "--medklip-checkpoint", str(checkpoint), "--output", str(output), "--image-batch-size", "1",
                ]), 0)
            found, missing = json.loads(output.read_text(encoding="utf-8"))["cases"]

        self.assertEqual(found["text_candidate_count"], 2)
        self.assertEqual(found["retrieved_case_id"], "winner")
        self.assertEqual(Path(found["matched_query_image_path"]).name, "anchor-side.png")
        self.assertEqual(Path(found["matched_retrieved_image_path"]).name, "matched.png")
        self.assertEqual(found["visual_similarity"], 1.0)
        self.assertEqual(found["rewritten_gt"], "GT")
        self.assertEqual(missing["text_candidate_count"], 0)
        self.assertIsNone(missing["retrieved_case_id"])
        self.assertEqual(set(seen_images), {"anchor.png", "anchor-side.png", "weaker.png", "matched.png"})
