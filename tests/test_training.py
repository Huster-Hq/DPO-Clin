from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

from dpo_clin.training.data import Preference, joint_inputs, preference_inputs, read_preference_data
from dpo_clin.training.loss import completion_logprobs, joint_m2dpo_loss, m2dpo_terms
from dpo_clin.training.refresh import RefreshConfig, build_round
from dpo_clin.training.train import TrainConfig, train


class ToyAdapter(nn.Module):
    def __init__(self, *, reference):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.0), requires_grad=not reference)

    def forward(self, studies, reports):
        slopes = [[1.0 if path[0] == report else -1.0 for report in pair]
                  for path, pair in zip(studies, reports, strict=True)]
        return self.weight * self.weight.new_tensor(slopes) - 5

    def generate(self, studies, **settings):
        return ["Generated report" for _ in studies]


class TrainingTests(unittest.TestCase):
    def test_joint_loss_adds_per_case_before_averaging_and_masks_gradients(self):
        mask = torch.tensor([[True, True], [False, True], [True, False], [False, False]])
        dense = torch.arange(16.0).reshape(4, 2, 2).requires_grad_()
        total, branches, directions = joint_m2dpo_loss(dense[mask].T, mask)
        expected = dense.detach() * mask[..., None]
        torch.testing.assert_close(total, expected.sum() / len(mask))
        torch.testing.assert_close(branches, expected.sum((0, 2)) / len(mask))
        torch.testing.assert_close(directions, expected.sum((0, 1)) / len(mask))
        total.backward()
        torch.testing.assert_close(dense.grad, mask[..., None].expand_as(dense).float() / len(mask))

    def test_source_errors_and_verified_retrieval_control_independent_terms(self):
        correct = dict(CM=1, EE=0, ME=0, FA=0)
        error = dict(correct, FA=1)
        latent = dict(verified=True, report="risk", retrieved_case_id="L", retrieved_image_paths=["L"])
        row = dict(query_image_paths=["X"], prediction="different wording", rewritten_gt="GT",
                   retrieved_case_id="E", retrieved_image_paths=["E"], text_ecd_counts=correct,
                   source_ecd_counts=error, latent=latent)
        cases = [
            dict(row, case_id="both"),
            dict(row, case_id="no-source-error", source_ecd_counts=correct),
            dict(row, case_id="empty-pool", text_candidate_count=0),
            dict(row, case_id="graph-rejected", latent=dict(latent, verified=False)),
            dict(row, case_id="no-latent-image", latent=dict(latent, retrieved_case_id=None)),
            dict(row, case_id="both-off", retrieved_case_id=None, latent=dict(verified=False)),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "joint.json"
            path.write_text(json.dumps({"cases": cases}))
            dataset, threshold = read_preference_data(path)
            self.assertEqual(threshold, 0.5)
            images, reports, mask = joint_inputs(dataset)
            self.assertEqual(mask.tolist(), [[True, True], [False, True], [False, True],
                                             [True, False], [True, False]])
            self.assertEqual(images[6:], [("E",), ("L",), ("L",), ("L",), ("E",), ("E",)])
            self.assertEqual(reports[:2], [("GT", "different wording"), ("GT", "risk")])
            self.assertEqual(reports[6:8], [("different wording", "GT"), ("risk", "GT")])
            del cases[0]["source_ecd_counts"]
            path.write_text(json.dumps({"cases": cases}))
            with self.assertRaisesRegex(ValueError, "source_ecd_counts"):
                read_preference_data(path)

    def test_joint_training_refresh_keeps_reference_and_branch_scale(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "joint.json"
            row = dict(case_id="anchor", query_image_paths=["left"], rewritten_gt="left",
                       prediction="right", retrieved_case_id="B", retrieved_image_paths=["right"],
                       source_ecd_counts=dict(CM=1, EE=0, ME=1, FA=0),
                       latent=dict(verified=True, report="other", retrieved_case_id="C", retrieved_image_paths=["other"]))
            initial.write_text(json.dumps({"settings": {"latent_risk": {"entropy_threshold": 0.7}}, "cases": [row]}))
            config = TrainConfig(data=str(initial), output_dir=str(root / "run"), model={}, max_steps=2,
                                 adapter=f"{__name__}:ToyAdapter", mixed_precision="no", checkpoint_every=1,
                                 refresh=RefreshConfig(1, "unused", "unused", "unused"))
            with patch("dpo_clin.training.train.build_round", return_value=initial) as refresh:
                train(config)
                reference = refresh.call_args.kwargs["reference"]
                self.assertFalse(reference.training or reference.weight.requires_grad)
                self.assertEqual(reference.weight.item(), 0.0)
                self.assertEqual(refresh.call_args.kwargs["entropy_threshold"], 0.7)
            metrics = [json.loads(line) for line in (root / "run/metrics.jsonl").read_text().splitlines()]
            self.assertAlmostEqual(metrics[0]["loss"], 4 * torch.log(torch.tensor(2.)).item())
            self.assertAlmostEqual(metrics[0]["explicit_loss"], metrics[0]["latent_loss"])
            self.assertLess(metrics[1]["loss"], metrics[0]["loss"])

    def test_m2dpo_directions_and_initial_loss(self):
        images, reports = preference_inputs([Preference(("left",), ("right",), "GT", "prediction")])
        self.assertEqual(images, [("left",), ("right",)])
        self.assertEqual(reports, [("GT", "prediction"), ("prediction", "GT")])
        scores = torch.zeros((2, 1, 2), requires_grad=True)
        terms, margins = m2dpo_terms(scores, scores.detach(), 0.1)
        self.assertTrue(torch.equal(margins, torch.zeros_like(margins)))
        torch.testing.assert_close(terms.sum(), torch.tensor(2 * torch.log(torch.tensor(2.0)).item()))
        terms.sum().backward()
        torch.testing.assert_close(scores.grad[:, 0], torch.tensor([[-0.05, 0.05], [-0.05, 0.05]]))

    def test_completion_logprob_excludes_prefix_and_padding(self):
        logits = torch.arange(1, 25, dtype=torch.float32).remainder(7).reshape(1, 6, 4)
        tokens = torch.tensor([[2, 1, 0]])
        mask = torch.tensor([[True, True, False]])
        expected = logits.log_softmax(dim=-1)[0, 2, 2] + logits.log_softmax(dim=-1)[0, 3, 1]
        torch.testing.assert_close(completion_logprobs(logits, tokens, mask), expected[None])

    def test_training_resumes_at_refresh_boundary(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "initial.json"
            row = dict(case_id="original", retrieved_case_id="retrieved", query_image_paths=["left"],
                       retrieved_image_paths=["right"], rewritten_gt="left", prediction="right")
            initial.write_text(json.dumps({"cases": [row]}))
            run = root / "run"
            config = TrainConfig(data=str(initial), output_dir=str(run), model={}, max_steps=3,
                                 adapter=f"{__name__}:ToyAdapter", mixed_precision="no", accumulation_steps=2,
                                 checkpoint_every=1, refresh=RefreshConfig(1, "unused", "unused", "unused"))

            def new_round(adapter, accelerator, options, root, step):
                path = root / f"test-{step}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                self.assertGreater(adapter.weight.item(), 0.0)
                path.write_text(json.dumps({"cases": [row]}))
                return path

            with patch("dpo_clin.training.train.build_round", side_effect=new_round) as refresh:
                train(config, stop_after=1)
                train(config, resume=run / "checkpoints/step-00000001")
                self.assertEqual([call.args[-1] for call in refresh.call_args_list], [1, 2])
            metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in metrics], [1, 2, 3])
            self.assertEqual([row["round_start"] for row in metrics], [0, 1, 2])
            self.assertGreater(metrics[0]["loss"], metrics[2]["loss"])

    def test_refresh_dispatches_existing_pipeline_and_publishes_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = root / "annotation.json"
            annotation.write_text(json.dumps({"train": [{"id": "A", "image_path": ["a.png"], "report": "GT"}]}))
            config = RefreshConfig(1, str(annotation), str(root), "unused")
            row = dict(case_id="A", retrieved_case_id="B", query_image_paths=["left"],
                       retrieved_image_paths=["right"], rewritten_gt="left", prediction="right")

            def fake_stage(module, *args):
                flags = args[1:] if module == "dpo_clin.cli" else args
                path = Path(flags[flags.index("--output") + 1])
                path.write_text(json.dumps({"cases": [row]}))

            with patch("dpo_clin.training.refresh.run_stage", side_effect=fake_stage) as stage:
                accelerator = type("Autocast", (), {"autocast": staticmethod(nullcontext)})()
                final = build_round(ToyAdapter(reference=False), accelerator, config, root / "rounds", 1)
                self.assertEqual(build_round(ToyAdapter(reference=False), accelerator, config, root / "rounds", 1), final)
                self.assertEqual([args.args[0] for args in stage.call_args_list],
                                 ["dpo_clin.cli", "dpo_clin.cli", "dpo_clin.retrieval"])
                self.assertIn("--query-split", stage.call_args_list[-1].args)
            self.assertEqual(final.parent.name, "step-00000001")
            self.assertEqual(json.loads((final.parent / "predictions.json").read_text()), {"A": "Generated report"})

            reference = ToyAdapter(reference=True).eval()
            with patch("dpo_clin.training.refresh.run_stage", side_effect=fake_stage) as stage, patch(
                "dpo_clin.counterfactual.build_counterfactuals"
            ) as build:
                build_round(ToyAdapter(reference=False), accelerator, config, root / "rounds", 2,
                            reference=reference, entropy_threshold=0.6)
                self.assertIs(build.call_args.args[0], reference)
                self.assertEqual(build.call_args.kwargs["entropy_threshold"], 0.6)
                args = stage.call_args_list[-1].args
                self.assertEqual(args[args.index("--counterfactuals") + 1], str(build.call_args.kwargs["output"]))
