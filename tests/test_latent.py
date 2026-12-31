import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from dpo_clin.counterfactual import build_counterfactuals, construct, training_vocabulary
from dpo_clin.graph import valid_substitution
from dpo_clin.matching import Entity, match_entities
from dpo_clin.retrieval import main as retrieve
from dpo_clin.training.data import read_preference_data
from dpo_clin.training.uncertainty import EntityTrie, Mention, ReferenceScorer, Risk, second_entity, token_entropy


class TinyTokenizer:
    vocab = {"left": [2], "opacity": [3, 4], "mass": [3, 5], "edema": [6], "lung": [7]}

    unk_token_id = 0

    def __call__(self, text, add_special_tokens, return_offsets_mapping=False):
        if text in self.vocab:
            return SimpleNamespace(input_ids=self.vocab[text])
        return SimpleNamespace(input_ids=[2, 3, 4], offset_mapping=[(0, 4), (4, 7), (7, 12)])


class TinyReference(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language = LlamaForCausalLM(LlamaConfig(
            vocab_size=8, hidden_size=16, intermediate_size=24, num_attention_heads=2,
            num_hidden_layers=1, num_key_value_heads=2, max_position_embeddings=32,
        ))
        self.tokenizer = TinyTokenizer()

    def _prefix(self, images):
        return self.language.get_input_embeddings()(torch.tensor([[1, 1]]))


class UncertaintyTests(unittest.TestCase):
    def test_second_entity_uses_complete_sequence_probabilities(self):
        trie = EntityTrie()
        trie.add([0, 0], "effusion")
        trie.add([0, 1], "effusions")
        trie.add([1], "edema")
        trie.add([2], "opacity")
        root = torch.tensor([0.6, 0.25, 0.15]).log()
        # Both best entities start with token 0, so taking token 1 would fail.
        result = second_entity(trie, root, lambda path: torch.tensor([0.55, 0.45]).log())
        self.assertEqual(result, "effusions")
        self.assertIsNone(second_entity(EntityTrie(), root, lambda path: self.fail()))
        variants = EntityTrie()
        variants.add([0], "Edema")
        variants.add([1], "edema")
        variants.add([2], "mass")
        self.assertEqual(second_entity(variants, root, lambda path: self.fail()), "mass")

    def test_training_vocabulary_ignores_subword_fragments(self):
        case = dict(gt="Infiltrate.", ecd=dict(CM=[], FA=[], EE=[], ME=[
            dict(text="In", label="ABNORMALITY", assertion="Present"),
            dict(text="Infiltrate", label="ABNORMALITY", assertion="Present"),
        ]))
        self.assertEqual(training_vocabulary([case]), {"ABNORMALITY": {"Infiltrate"}})

    def test_reference_entropy_and_cached_ranking_match_full_forwards(self):
        torch.manual_seed(17)
        model = TinyReference().requires_grad_(False).eval()
        vocabulary = {"finding": {"opacity", "mass", "edema"}, "anatomy": {"left", "lung"}}
        scorer = ReferenceScorer(model, vocabulary, TinyTokenizer())
        mentions = [Mention(0, 0, 4, "anatomy"), Mention(1, 5, 12, "finding")]
        risks = scorer(("study",), "left opacity", mentions, 0.)
        actual = {risk.index: risk for risk in risks}
        logits = model.language(torch.tensor([[1, 1, 2, 3, 4]])).logits[0, 1:-1]
        expected = token_entropy(logits)
        self.assertAlmostEqual(actual[0].entropy, expected[0].item(), places=5)
        self.assertAlmostEqual(actual[1].entropy, expected[1:].max().item(), places=5)
        for index, context in enumerate(([1, 1], [1, 1, 2])):
            scores = {}
            for text in vocabulary[mentions[index].kind]:
                tokens = TinyTokenizer.vocab[text]
                out = model.language(torch.tensor([context + tokens])).logits.log_softmax(-1)
                scores[text] = sum(out[0, len(context) - 1 + i, token].item() for i, token in enumerate(tokens))
            self.assertEqual(actual[index].replacement, sorted(scores, key=scores.get, reverse=True)[1])
        threshold = max(risk.entropy for risk in risks)
        self.assertEqual(scorer(("study",), "left opacity", mentions, threshold), [])
        with self.assertRaisesRegex(ValueError, "frozen"):
            ReferenceScorer(model.train(), vocabulary, TinyTokenizer())

    def test_correct_match_offsets_distinguish_a_repeated_false_assertion(self):
        present = Entity("edema", "DISEASE", "Present")
        absent = Entity("edema", "NON-DISEASE", "Absent")
        sets = match_entities([absent, present], [present, present], np.eye(2), 0.4,
                              prediction_text="No edema. Edema.")
        self.assertEqual(sets["CM"][0]["prediction_span"], (10, 15))


class GraphTests(unittest.TestCase):
    def test_directed_relations_must_connect_the_edited_occurrence(self):
        graph = {"text": "Left opacity and right opacity .", "entities": {
            "1": dict(label="ANAT-DP", start_ix=0, end_ix=0, relations=[]),
            "2": dict(label="OBS-DP", start_ix=1, end_ix=1, relations=[["located_at", "1"]]),
            "3": dict(label="ANAT-DP", start_ix=3, end_ix=3, relations=[["located_at", "4"]]),
            "4": dict(label="OBS-DP", start_ix=4, end_ix=4, relations=[]),
        }}
        text = "Left opacity and right opacity."
        self.assertTrue(valid_substitution(graph, text, 0, 4))  # Incoming relation.
        self.assertTrue(valid_substitution(graph, text, 5, 12))
        self.assertFalse(valid_substitution(graph, text, 23, 30))  # Wrong direction for located_at.
        self.assertFalse(valid_substitution(graph, text, 13, 16))  # No node.
        graph["entities"]["4"]["relations"] = [["located_at", "3"]]
        self.assertTrue(valid_substitution(graph, text, 23, 30))
        single = {"text": "Edema .", "entities": {"1": dict(label="OBS-DP", start_ix=0, end_ix=0, relations=[])}}
        self.assertTrue(valid_substitution(single, "Edema.", 0, 5))


class CounterfactualTests(unittest.TestCase):
    def test_reordered_rewrite_and_multiple_simultaneous_edits(self):
        heart = Entity("heart", "ANATOMY", "Present")
        edema = Entity("edema", "DISEASE", "Present")
        case = dict(case_id="1", prediction="heart and edema",
                    ecd=match_entities([heart, edema], [heart, edema], np.eye(2), 0.4))
        features = Mock()
        features.extract.return_value = [[edema, heart]]
        features.similarities.return_value = np.array([[0., 1.], [1., 0.]])
        scorer = Mock(return_value=[Risk(0, 0.6, "lung"), Risk(1, 1.0, "effusion")])
        verifier = Mock(return_value=True)
        result = construct(case, "Edema and heart.", ("image",), scorer, features, verifier, 0.5, 0.4)
        self.assertEqual(result["report"], "effusion and lung.")
        verifier.assert_called_once_with("effusion and lung.", [(0, 8), (13, 17)])
        verifier.return_value = False
        self.assertFalse(construct(case, "Edema and heart.", ("image",), scorer, features, verifier, 0.5, 0.4)["verified"])
        scorer.return_value = [Risk(1, 0.6, "edema")]
        rejected = construct(case, "Edema and heart.", ("image",), scorer, features, verifier, 0.5, 0.4)
        self.assertFalse(rejected["verified"])

    def test_joint_pipeline_uses_independent_retrieval_and_rejects_stale_rewrites(self):
        entities = {text: Entity(text, "DISEASE", "Present") for text in ["mass", "edema", "effusion"]}
        index = list(entities)

        class Features:
            def extract(self, texts):
                return [[entities[word] for word in text.split()] for text in texts]

            def embed(self, items):
                return np.eye(len(index))[[index.index(item.text) for item in items]]

            def similarities(self, left, right):
                return self.embed(left) @ self.embed(right).T

        features = Features()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotation, predictions, diagnosis, rewrites, counterfactuals, output, weights = (
                root / name for name in ("train.json", "pred.json", "ecd.json", "rewrites.jsonl",
                                         "risk.json", "out.json", "weights.pth"))
            studies = [dict(id=key, report=report, image_path=key + ".png") for key, report in
                       [("X", "mass edema"), ("E", "mass"), ("L", "effusion edema")]]
            annotation.write_text(json.dumps({"train": studies}))
            predictions.write_text(json.dumps({"X": "mass"}))
            rewrites.write_text(json.dumps(dict(case_id="X", prediction="mass", rewritten_gt="mass edema")) + "\n")
            ecd = match_entities([entities["mass"]], [entities["mass"], entities["edema"]], np.array([[1., 0.]]), 0.4)
            case = dict(case_id="X", prediction="mass", gt="mass edema", ecd=ecd)
            diagnosis.write_text(json.dumps({"cases": [case]}))
            self.assertEqual(training_vocabulary([case]), {"DISEASE": {"mass", "edema"}})
            reference = Mock()
            reference.entity_scorer.return_value.return_value = [Risk(0, 0.7, "effusion")]
            with patch("dpo_clin.counterfactual.RaTEFeatures", return_value=features), patch(
                "dpo_clin.counterfactual.RadGraphVerifier", return_value=Mock(return_value=True)
            ):
                build_counterfactuals(reference, diagnosis=diagnosis, rewrites=rewrites, annotation=annotation,
                                      image_root=root, output=counterfactuals)
            weights.touch()
            visual = Mock()
            visual.encode.side_effect = lambda paths: np.ones((len(paths), 1))
            argv = ["--predictions", str(predictions), "--query-annotation", str(annotation), "--query-split", "train",
                    "--query-image-root", str(root), "--train-annotation", str(annotation), "--train-image-root", str(root),
                    "--rewrites", str(rewrites), "--counterfactuals", str(counterfactuals), "--strict-text",
                    "--medklip-checkpoint", str(weights)]
            with patch("dpo_clin.retrieval.RaTEFeatures", return_value=features), patch(
                "dpo_clin.retrieval.MedKLIPSpatialEncoder", return_value=visual
            ):
                self.assertEqual(retrieve([*argv, "--output", str(output)]), 0)
                rewrites.write_text(json.dumps(dict(case_id="X", prediction="mass", rewritten_gt="other")) + "\n")
                self.assertEqual(retrieve([*argv, "--output", str(root / "bad.json")]), 1)
            dataset, threshold = read_preference_data(output)
            self.assertEqual(threshold, 0.5)
            self.assertEqual(Path(dataset[0].explicit.retrieved[0]).name, "E.png")
            self.assertEqual(Path(dataset[0].latent.retrieved[0]).name, "L.png")
            self.assertEqual(dataset[0].latent.prediction, "effusion edema")
