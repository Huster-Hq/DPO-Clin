"""Build a versioned M²DPO data round using the existing ECD and retrieval commands."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import sys

import torch

from ..cli import write_json
from ..retrieval import read_studies
from ..rewrite import APISettings
from .data import read_preferences


@dataclass(frozen=True)
class RefreshConfig:
    every_steps: int
    annotation: str
    image_root: str
    medklip_checkpoint: str
    openai_config: str = "openai.local.json"
    limit: int | None = None
    generation_batch_size: int = 4
    data_device: str = "auto"
    strict_text: bool = False
    text_score_threshold: float = 0.9
    generation: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.every_steps < 1 or self.generation_batch_size < 1 or (self.limit is not None and self.limit < 1):
            raise ValueError("Refresh intervals, batch size, and any limit must be positive.")
        if not 0 <= self.text_score_threshold < 1:
            raise ValueError("Refresh text_score_threshold must be within [0, 1).")
        if not Path(self.medklip_checkpoint).is_file():
            raise ValueError("Refresh MedKLIP checkpoint is missing.")
        APISettings.load(Path(self.openai_config))


def run_stage(module: str, *args: str) -> None:
    subprocess.run([sys.executable, "-m", module, *args], check=True)


def build_round(adapter, accelerator, options: RefreshConfig, root: Path, step: int, *,
                reference=None, entropy_threshold: float = 0.5) -> Path:
    """Called by the main rank at an optimizer-step boundary after saving state."""
    ready = root / f"step-{step:08d}"
    if ready.is_dir():
        read_preferences(ready / "quadruplets.json")
        return ready / "quadruplets.json"
    pending = root / f".step-{step:08d}-pending"
    pending.mkdir(parents=True, exist_ok=True, mode=0o700)
    predictions = pending / "predictions.json"
    references = pending / "references.json"
    if not predictions.is_file() or not references.is_file():
        studies = list(read_studies(Path(options.annotation), "train", Path(options.image_root)).values())
        studies = [study for study in studies if study.report.strip()][:options.limit]
        if not studies:
            raise ValueError("The refresh training split has no reference reports.")
        pred = {}
        gt = {}
        adapter.eval()
        try:
            for offset in range(0, len(studies), options.generation_batch_size):
                batch = studies[offset:offset + options.generation_batch_size]
                with torch.inference_mode(), accelerator.autocast():
                    reports = adapter.generate([tuple(map(str, study.images)) for study in batch], **options.generation)
                for study, report in zip(batch, reports, strict=True):
                    if report.strip():
                        pred[study.case_id] = report
                        gt[study.case_id] = study.report
        finally:
            adapter.train()
        if not pred:
            raise ValueError("The refresh policy generated no nonempty reports.")
        # A partial export can be completed on restart only if regeneration produced the same data.
        for path, items in ((predictions, pred), (references, gt)):
            if path.exists():
                if json.loads(path.read_text(encoding="utf-8")) != items:
                    raise ValueError(f"Incomplete refresh export differs from regenerated data: {path}")
            else:
                write_json(path, items)

    diagnostics, rewrites, retrieved = (pending / name for name in ("ecd.json", "rewrites.jsonl", "quadruplets.json"))
    if not diagnostics.is_file():
        run_stage("dpo_clin.cli", "diagnose", "--predictions", str(predictions), "--references", str(references),
                  "--output", str(diagnostics), "--device", options.data_device)
    if not retrieved.is_file():
        run_stage("dpo_clin.cli", "rewrite", "--diagnosis", str(diagnostics), "--config", options.openai_config,
                  "--output", str(rewrites), "--resume")
        risk_args = []
        if reference is not None:
            from ..counterfactual import build_counterfactuals

            risks = pending / "counterfactuals.json"
            if not risks.is_file():
                build_counterfactuals(reference, diagnosis=diagnostics, rewrites=rewrites,
                                      annotation=Path(options.annotation), image_root=Path(options.image_root),
                                      output=risks, device=options.data_device, entropy_threshold=entropy_threshold)
            risk_args = ["--counterfactuals", str(risks)]
        text_filter = ["--strict-text"] if options.strict_text else ["--text-score-threshold", str(options.text_score_threshold)]
        run_stage("dpo_clin.retrieval", "--predictions", str(predictions), "--rewrites", str(rewrites),
                  "--query-annotation", options.annotation, "--query-split", "train", "--query-image-root", options.image_root,
                  "--train-annotation", options.annotation, "--train-image-root", options.image_root,
                  "--medklip-checkpoint", options.medklip_checkpoint, "--device", options.data_device,
                  "--output", str(retrieved), *text_filter, *risk_args)
    read_preferences(retrieved)
    pending.rename(ready)
    return ready / "quadruplets.json"
