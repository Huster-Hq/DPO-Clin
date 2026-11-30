from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

from dpo_clin.training.data import Preference, preference_inputs
from dpo_clin.training.loss import completion_logprobs, m2dpo_terms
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
