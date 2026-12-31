"""Accelerate training with a fixed reference and optional periodic data refresh."""

import argparse
from dataclasses import asdict, dataclass
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, mkdtemp

from accelerate import Accelerator, DistributedType
from accelerate.utils import InitProcessGroupKwargs, broadcast_object_list, set_seed
from safetensors.torch import load_file, save_file
import torch
from transformers import get_linear_schedule_with_warmup

from ..cli import write_json
from . import DEFAULT_ADAPTER, adapter_factory
from .data import DistributedBatches, joint_inputs, read_preference_data
from .loss import joint_m2dpo_loss, m2dpo_terms
from .refresh import RefreshConfig, build_round


@dataclass(frozen=True)
class TrainConfig:
    data: str
    output_dir: str
    model: dict
    max_steps: int
    adapter: str = DEFAULT_ADAPTER
    batch_size: int = 1
    accumulation_steps: int = 1
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    beta: float = 0.1
    warmup_steps: int = 0
    checkpoint_every: int = 100
    mixed_precision: str = "bf16"
    seed: int = 42
    max_grad_norm: float = 1.0
    distributed_timeout_minutes: int = 180
    refresh: RefreshConfig | None = None

    @classmethod
    def load(cls, path: Path) -> "TrainConfig":
        settings = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("Training config must be a JSON object.")
        if settings.get("refresh") is not None:
            settings["refresh"] = RefreshConfig(**settings["refresh"])
        result = cls(**settings)
        for value in (result.max_steps, result.batch_size, result.accumulation_steps, result.checkpoint_every,
                      result.distributed_timeout_minutes):
            if type(value) is not int or value < 1:
                raise ValueError("Step counts, batch size, and distributed timeout must be positive integers.")
        if not 0 <= result.warmup_steps < result.max_steps:
            raise ValueError("warmup_steps must be in [0, max_steps).")
        for value in (result.learning_rate, result.beta, result.max_grad_norm):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("learning_rate, beta and max_grad_norm must be positive and finite.")
        if not math.isfinite(result.weight_decay) or result.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative and finite.")
        if result.mixed_precision not in {"no", "bf16"}:
            raise ValueError("This trainer supports mixed_precision 'no' or 'bf16'.")
        if result.refresh:
            result.refresh.validate()
        return result


def run_on_main(accelerator: Accelerator, operation):
    """Broadcast an operation's result or failure to every training rank."""
    payload = [None]
    if accelerator.is_main_process:
        try:
            payload[0] = (True, operation())
        except Exception as exc:
            payload[0] = (False, f"{type(exc).__name__}: {exc}")
    broadcast_object_list(payload)
    ok, result = payload[0]
    if not ok:
        raise RuntimeError(result)
    return result


def data_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register_parameter_checkpoints(accelerator: Accelerator) -> None:
    def save_hook(models, weights, directory):
        if accelerator.is_main_process:
            policy = accelerator.unwrap_model(models[0])
            state = {name: parameter.detach().cpu().contiguous() for name, parameter in policy.named_parameters()
                     if parameter.requires_grad}
            save_file(state, Path(directory) / "trainable.safetensors")
        weights.clear()

    def load_hook(models, directory):
        policy = accelerator.unwrap_model(models.pop())
        state = load_file(Path(directory) / "trainable.safetensors")
        expected = {name for name, param in policy.named_parameters() if param.requires_grad}
        if state.keys() != expected:
            raise ValueError("Checkpoint trainable parameter names differ from the current policy.")
        policy.load_state_dict(state, strict=False)

    accelerator.register_save_state_pre_hook(save_hook)
    accelerator.register_load_state_pre_hook(load_hook)


def save_checkpoint(accelerator: Accelerator, root: Path, state: dict) -> Path:
    final = root / f"step-{state['step']:08d}"

    def reserve():
        root.mkdir(parents=True, exist_ok=True)
        if final.exists():
            raise FileExistsError(f"Checkpoint already exists: {final}")
        return mkdtemp(prefix=f".{final.name}-", dir=root)

    pending = Path(run_on_main(accelerator, reserve))
    accelerator.save_state(str(pending))
    accelerator.wait_for_everyone()

    def publish():
        write_json(pending / "progress.json", state)
        pending.rename(final)

    run_on_main(accelerator, publish)
    return final


def train(config: TrainConfig, *, resume: Path | None = None, stop_after: int | None = None) -> None:
    accelerator = Accelerator(
        mixed_precision=config.mixed_precision, gradient_accumulation_steps=config.accumulation_steps,
        step_scheduler_with_optimizer=False,
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=config.distributed_timeout_minutes))],
    )
    if accelerator.distributed_type not in {DistributedType.NO, DistributedType.MULTI_GPU, DistributedType.MULTI_CPU}:
        raise ValueError("This trainer currently supports single-process execution and DDP.")
    set_seed(config.seed)
    end_step = min(stop_after if stop_after is not None else config.max_steps, config.max_steps)
    root = Path(config.output_dir).resolve()
    checkpoint_dir = root / "checkpoints"
    run_config = {"training": asdict(config), "world_size": accelerator.num_processes}
    run_file = root / "run.json"
    metrics_path = root / "metrics.jsonl"

    def initialize():
        if resume:
            if json.loads(run_file.read_text(encoding="utf-8")) != run_config:
                raise ValueError("The resume configuration or DDP process count differs from the original run.")
            if any(path.is_dir() and path.name > resume.name for path in checkpoint_dir.glob("step-*")):
                raise ValueError("Resume from the latest published checkpoint in the run.")
            if metrics_path.exists():
                lines = metrics_path.read_text(encoding="utf-8").splitlines(keepends=True)
                committed = [line for line in lines if line.endswith("\n") and json.loads(line)["step"] <= state["step"]]
                if committed != lines:
                    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as handle:
                        handle.writelines(committed)
                    os.replace(handle.name, metrics_path)
        elif root.exists() and any(root.iterdir()):
            raise FileExistsError(f"Training output directory already contains files: {root}")
        else:
            write_json(run_file, run_config)

    state = {"step": 0, "round_start": 0, "microbatch": 0, "data": str(Path(config.data).resolve())}
    if resume:
        resume = resume.resolve()
        if resume.parent != checkpoint_dir:
            raise ValueError("Resume must point to a checkpoint from this run's output_dir.")
        state = json.loads((resume / "progress.json").read_text(encoding="utf-8"))
    dataset_path = Path(state["data"])
    digest = data_digest(dataset_path)
    if resume and digest != state["data_sha256"]:
        raise ValueError("The saved round dataset has changed since the checkpoint.")
    state["data_sha256"] = digest
    if end_step <= state["step"]:
        raise ValueError("The requested stopping step must exceed the saved optimizer step.")
    dataset, entropy_threshold = read_preference_data(dataset_path)
    if resume:
        run_on_main(accelerator, initialize)

    factory = adapter_factory(config.adapter)
    policy = factory(reference=False, **config.model)
    reference = factory(reference=True, **config.model).requires_grad_(False).eval().to(accelerator.device)
    params = [param for param in policy.parameters() if param.requires_grad]
    if not params:
        raise ValueError("The policy adapter has no trainable parameters.")
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, config.warmup_steps, config.max_steps)
    policy, optimizer, scheduler = accelerator.prepare(policy, optimizer, scheduler)
    register_parameter_checkpoints(accelerator)
    if resume:
        accelerator.load_state(str(resume))
    else:
        run_on_main(accelerator, initialize)
    accelerator.print(f"M2DPO start: step={state['step']} examples={len(dataset)} trainable={sum(p.numel() for p in params)}", flush=True)

    def batches():
        return DistributedBatches(dataset, config.batch_size, accelerator.process_index,
                                  accelerator.num_processes, config.seed + state["round_start"])

    sampler = batches()
    pending_metrics = torch.zeros(8, device=accelerator.device)
    policy.train()
    while state["step"] < end_step:
        step = state["step"]
        refresh = config.refresh
        if refresh and step and step % refresh.every_steps == 0 and step != state["round_start"]:
            checkpoint = checkpoint_dir / f"step-{step:08d}"
            if not checkpoint.is_dir():
                save_checkpoint(accelerator, checkpoint_dir, state)
            accelerator.print(f"Refreshing preference data from optimizer step {step}", flush=True)
            risk_options = {}
            if entropy_threshold is not None:
                risk_options = {"reference": reference, "entropy_threshold": entropy_threshold}
            path = run_on_main(accelerator, lambda: str(build_round(
                accelerator.unwrap_model(policy), accelerator, refresh, root / "rounds", step, **risk_options,
            )))
            dataset, refreshed_threshold = read_preference_data(Path(path))
            if refreshed_threshold != entropy_threshold:
                raise ValueError("Refresh changed the latent risk mode or entropy threshold.")
            state.update(data=path, data_sha256=data_digest(Path(path)), round_start=step, microbatch=0)
            sampler = batches()
            accelerator.print(f"Refreshed round {step}: examples={len(dataset)}", flush=True)

        batch = sampler.at(state["microbatch"])
        images, reports, mask = joint_inputs(batch)
        with accelerator.accumulate(policy):
            with torch.no_grad(), accelerator.autocast():
                reference_scores = reference(images, reports).reshape(2, -1, 2)
            policy_scores = policy(images, reports).reshape(2, -1, 2)
            terms, margins = m2dpo_terms(policy_scores, reference_scores, config.beta)
            loss, branches, direction = joint_m2dpo_loss(terms, mask)
            finite = accelerator.reduce(torch.isfinite(loss).int(), reduction="sum")
            if int(finite.item()) != accelerator.num_processes:
                raise FloatingPointError("Nonfinite M²DPO loss.")
            accelerator.backward(loss)
            pending_metrics[:2] += direction.detach()
            pending_metrics[2:4] += branches.detach()
            pending_metrics[4:6] += margins.detach().sum(dim=1)
            pending_metrics[6] += (margins.detach() > 0).sum()
            pending_metrics[7] += margins.shape[1]
            if accelerator.sync_gradients:
                norm = accelerator.clip_grad_norm_(params, config.max_grad_norm)
                if not torch.isfinite(norm).item():
                    raise FloatingPointError("Nonfinite M²DPO gradient norm.")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        state["microbatch"] += 1
        if not accelerator.sync_gradients:
            continue
        state["step"] += 1
        step = state["step"]
        original, retrieved, explicit, latent, orig_margin, ret_margin, correct, active = accelerator.reduce(
            pending_metrics / config.accumulation_steps, reduction="mean",
        ).tolist()
        pending_metrics.zero_()
        metrics = dict(step=step, round_start=state["round_start"], loss=original + retrieved,
                       explicit_loss=explicit, latent_loss=latent,
                       original_loss=original, retrieved_loss=retrieved, grad_norm=norm.item(),
                       original_margin=orig_margin / active, retrieved_margin=ret_margin / active,
                       preference_accuracy=correct / (2 * active))
        if accelerator.is_main_process:
            with metrics_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(metrics, allow_nan=False) + "\n")
            print(json.dumps(metrics), flush=True)
        if step % config.checkpoint_every == 0 or step == end_step:
            save_checkpoint(accelerator, checkpoint_dir, state)
    accelerator.wait_for_everyone()
    accelerator.end_training()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int, help="Pause at this global optimizer step without changing the schedule.")
    args = parser.parse_args()
    try:
        train(TrainConfig.load(args.config), resume=args.resume, stop_after=args.stop_after)
    except (OSError, ValueError, TypeError, RuntimeError, FloatingPointError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
