# DPO-Clin: Linguistically-Aligned and Visually-Grounded Preference Optimization for Clinically-Augmented Medical Report Generation (ECCV 2026)

<div align="center">

[**📖 Paper**](https://arxiv.org/abs/2608.08494)

[Qiang Hu](https://huster-hq.github.io/)<sup>1,†</sup> ·
Yuxuan Luo<sup>1,†</sup> ·
Yingjie Guo<sup>1</sup> ·
Hao Wang<sup>1</sup> ·
Qimei Wang<sup>1</sup> ·
[Qiang Li](https://faculty.hust.edu.cn/liqiang15/zh_CN/index.htm)<sup>1</sup> ·
[Zhiwei Wang](https://andysis.github.io/)<sup>1,✉</sup>

<sup>1</sup> Huazhong University of Science and Technology

<sup>†</sup> Equal contribution &emsp; <sup>✉</sup> Corresponding author

</div>

[Data](#1-prepare-the-data) · [Checkpoints](#2-prepare-the-checkpoints) · [Installation](#3-install-the-environment) · [Training](#4-train-with-m2dpo)

**DPO-Clin** is a clinical-oriented post-training framework for medical report generation (MRG) that combines linguistically aligned preference report pairs with a visually grounded variant of Direct Preference Optimization (DPO). It encourages MRG models to prioritize clinically relevant information over superficial linguistic preferences, thereby improving the clinical accuracy and quality of generated reports.

DPO-Clin introduces two key designs:

- **Entity-level Clinical Diagnostic (ECD):** An entity-level diagnostic mechanism that identifies explicit clinical errors in model-generated reports, enabling more reliable construction of linguistically aligned preference report pairs.

- **Multimodal DPO (M²DPO):** A visually grounded preference optimization objective that explicitly reverses report preferences under different visual contexts, encouraging models to establish preferences based on visual-clinical consistency rather than linguistic shortcuts.

The R2GenGPT training pipeline combines explicit error correction with latent risk mitigation. The latter uses the frozen SFT model to identify uncertain correct entities, verifies counterfactual edits with RadGraph, and retrieves a supporting study for each verified report.

## 1. Prepare the data

| Dataset | Download |
| --- | --- |
| **MIMIC-CXR** | Get radiographs from [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) and use the [R2GenGPT annotations](https://drive.google.com/file/d/14689ztodTtrQJYs--ihB_hgsPMMNHX-H/view?usp=sharing). Original reports are available through [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.1.0/). PhysioNet requires credentialed access for these releases. |
| **IU X-Ray** | The [R2GenGPT IU X-Ray archive](https://drive.google.com/file/d/1c0BXEuDy8Cmm2jfN0YYGkQxFZd2ZIoLg/view) provides a prepared download. |

Use the R2GenGPT annotation format. Each split is a list of study records with `id`, `report`, and `image_path`. Set the image root so that `image_root / image_path` resolves to the downloaded image. Keep a study's views together in the `image_path` list. For the paper's chest X-ray protocol, use MIMIC-CXR `train` for constructing and retrieving training preferences and hold out IU X-Ray for evaluation. [DPO-Clin §5.1](https://arxiv.org/abs/2608.08494)

## 2. Prepare the checkpoints

| Component | Download and configuration |
| --- | --- |
| **R2GenGPT shallow SFT** | R2GenGPT links the [official MIMIC-CXR checkpoint folder](https://drive.google.com/drive/folders/1ywEITWfYIAAYy0VY1IZ24Ec_GoNmkqIY?usp=sharing). Use a shallow-alignment `.pth` with `llama_proj` and `layer_norm` weights. You can also create one with the [upstream shallow SFT recipe](https://github.com/wang-zhanyu/R2GenGPT#training). Set `model.sft_checkpoint` to that file. |
| **Llama 2 and Swin** | Use the backbones from the SFT run. The R2GenGPT defaults are [Llama-2-7b-chat-hf](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf) and [Swin Base 224](https://huggingface.co/microsoft/swin-base-patch4-window7-224). Request access to Llama 2 on its model page. Set `model.llama_model` and `model.vision_model` to the model IDs or local snapshot directories. |
| **ECD encoders** | The CLI loads [RaTE-NER DeBERTa](https://huggingface.co/Angelakeke/RaTE-NER-Deberta) and [BioLORD-2023-C](https://huggingface.co/FremyCompany/BioLORD-2023-C) by default. The ECD and retrieval commands accept local snapshots via `--ner-model` and `--embedding-model`. |
| **MedKLIP** | Download the pretrained ResNet-50 checkpoint from [the official MedKLIP repository](https://github.com/MediaBrain-SJTU/MedKLIP/tree/main/checkpoints). Pass the `.pth` path to `--medklip-checkpoint`. |
| **RadGraph** | The [Stanford RadGraph package](https://github.com/Stanford-AIMI/radgraph) downloads the [original RadGraph checkpoint](https://huggingface.co/StanfordAIMI/RRG_scorers/blob/main/radgraph.tar.gz) and PubMedBERT tokenizer on first use. For a local cache, pass the parent of the extracted `radgraph/` directory to `--radgraph-cache`. |

The R2GenGPT adapter loads the shallow SFT weights into the starting policy and the frozen reference. For MIMIC-CXR, set `model.max_length` to match the SFT recipe you used. [R2GenGPT shallow evaluation script](https://github.com/wang-zhanyu/R2GenGPT/blob/main/scripts/4-2.shallow_test.sh)

## 3. Install the environment

Use Python 3.10 and a CUDA-enabled PyTorch build. The following example uses PyTorch 2.6 and CUDA 12.4 wheels. For other CUDA builds, see the [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/).

```bash
git clone https://github.com/Huster-Hq/DPO-Clin.git
cd DPO-Clin
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[training,ratescore,retrieval,latent]'
```

Copy the two configuration templates. Fill in the model paths in `train.local.json`, and set `base_url`, `api_key`, and `model` in `openai.local.json`. Use the API prefix, such as `https://api.openai.com/v1`. The rewrite stage sends the prediction, reference report, and ECD annotations to the configured Chat Completions endpoint. Use an endpoint authorized for the dataset you are processing.

```bash
cp train.example.json train.local.json
cp openai.example.json openai.local.json
chmod 600 openai.local.json
mkdir -p outputs
```

## 4. Train with M2DPO

### Generate the initial reports

Set the training annotation, image root, and MedKLIP paths. If you already have predictions from the SFT model on the training split, place them in `outputs/train_predictions.json` and save the corresponding references in `outputs/train_refs.json`. Both files map study IDs to report strings or single-element report lists.

```bash
export TRAIN_ANNOTATION=/path/to/annotation.json
export TRAIN_IMAGES=/path/to/images
export MEDKLIP_CHECKPOINT=/path/to/medklip.pth
```

The following example exports initial predictions with the R2GenGPT adapter. Set `INIT_LIMIT` to a positive number to generate a small subset for a smoke test.

```bash
python - <<'PY'
import json
import os
from pathlib import Path

import torch

from dpo_clin.cli import write_json
from dpo_clin.retrieval import read_studies
from dpo_clin.training.r2gengpt import R2GenGPTAdapter

config = json.loads(Path("train.local.json").read_text())
studies = read_studies(Path(os.environ["TRAIN_ANNOTATION"]), "train", Path(os.environ["TRAIN_IMAGES"]))
rows = [study for study in studies.values() if study.report.strip()]
limit = int(os.environ.get("INIT_LIMIT", len(rows)))
rows = rows[:limit]
model = R2GenGPTAdapter(reference=True, **config["model"]).to("cuda").eval()
predictions, references = {}, {}
for start in range(0, len(rows), 4):
    batch = rows[start:start + 4]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        reports = model.generate([tuple(map(str, study.images)) for study in batch], num_beams=3)
    for study, report in zip(batch, reports, strict=True):
        if report.strip():
            predictions[study.case_id] = report
            references[study.case_id] = study.report
if not predictions:
    raise ValueError("No nonempty reports were generated.")
write_json(Path("outputs/train_predictions.json"), predictions)
write_json(Path("outputs/train_refs.json"), references)
PY
```

### Diagnose predictions and rewrite the references

```bash
dpo-clin-ecd diagnose \
  --predictions outputs/train_predictions.json \
  --references outputs/train_refs.json \
  --output outputs/train_ecd.json

dpo-clin-ecd rewrite \
  --diagnosis outputs/train_ecd.json \
  --config openai.local.json \
  --output outputs/train_rewrites.jsonl \
  --resume
```

### Construct latent risk preferences

Use the same SFT checkpoint and training split as above. The frozen reference scores the original prediction under the study's images. A correctly matched entity is eligible when its maximum token entropy exceeds `0.5` nats. Set `--entropy-threshold` to change this threshold.

```bash
dpo-clin-counterfactual \
  --config train.local.json \
  --diagnosis outputs/train_ecd.json \
  --rewrites outputs/train_rewrites.jsonl \
  --annotation "$TRAIN_ANNOTATION" --image-root "$TRAIN_IMAGES" \
  --output outputs/train_counterfactuals.json
```

This implementation builds the candidate vocabulary from GT entities in the supplied training diagnostics, grouped by RaTE-NER type across assertion states. It ranks complete entity token sequences by their conditional log probabilities given the image and preceding prediction tokens. The second-ranked entity replaces the corresponding mention in the rewritten GT. Each edit must map to a RadGraph node and, when other entities occur in the sentence, share a valid relation with another node. Unaligned, unchanged, or rejected substitutions disable the latent term for that case.

### Retrieve supporting studies

Both branches use the same training index. The original prediction and the verified counterfactual each get a separate text search and MedKLIP ranking.

```bash
dpo-clin-retrieve \
  --predictions outputs/train_predictions.json \
  --rewrites outputs/train_rewrites.jsonl \
  --counterfactuals outputs/train_counterfactuals.json \
  --query-annotation "$TRAIN_ANNOTATION" --query-split train \
  --query-image-root "$TRAIN_IMAGES" \
  --train-annotation "$TRAIN_ANNOTATION" --train-image-root "$TRAIN_IMAGES" \
  --medklip-checkpoint "$MEDKLIP_CHECKPOINT" \
  --output outputs/train_quadruplets.json
```

Retrieval uses a weighted text score cutoff of **0.9** by default. Use `--text-score-threshold` to change the cutoff or `--strict-text` to use the paper's zero-error text filter. Use the generated `outputs/train_quadruplets.json` to train.

For explicit-only training, skip counterfactual construction and omit `--counterfactuals`. New rewrite files carry the original ECD counts used for masking. Regenerate older explicit-only manifests to enable this check.

### Launch training

Set `data` in `train.local.json` to the quadruplet JSON. `batch_size` is per GPU. `max_steps`, `checkpoint_every`, and the refresh interval count optimizer updates. The default trains Llama LoRA adapters. Set `model.trainable` to `projection` to train the visual projection and layer norm instead.

The trainer applies [Eq. (5)](https://arxiv.org/html/2608.08494v2#S4.SS5) per study. The explicit term requires a factual error against the original GT. The latent term requires a verified counterfactual. Each term also needs its own retrieved study. Cases with neither term are skipped. The trainer adds enabled terms within each case and averages over the batch.

```bash
# One GPU
CUDA_VISIBLE_DEVICES=0 dpo-clin-train --config train.local.json

# Two GPUs with DDP. Use a fresh output_dir for a separate run.
CUDA_VISIBLE_DEVICES=0,1 python -m accelerate.commands.launch \
  --multi_gpu --num_processes 2 --mixed_precision bf16 \
  -m dpo_clin.training.train --config train.local.json
```

Use `--stop-after N` to pause at optimizer step `N`. To resume, use the same config and GPU count and pass the latest checkpoint to `--resume`.

```bash
dpo-clin-train --config train.local.json \
  --resume outputs/m2dpo_run/checkpoints/step-00000100
```

### Refresh preferences during training

To regenerate preferences every 100 optimizer steps, set `refresh` in `train.local.json` as shown below.

```json
{
  "every_steps": 100,
  "annotation": "/path/to/annotation.json",
  "image_root": "/path/to/images",
  "medklip_checkpoint": "/path/to/medklip.pth",
  "openai_config": "openai.local.json",
  "generation_batch_size": 2,
  "data_device": "cuda:0"
}
```

At each refresh boundary, the main rank generates reports from the current policy and reruns ECD, GT rewriting, and retrieval. Joint runs also rebuild counterfactuals with the frozen SFT reference and the original entropy threshold. Use `refresh.strict_text: true` for strict retrieval and `refresh.limit` to try a small refresh set. For fixed-data training, keep `refresh` set to `null`.

To integrate another report-generation architecture, set `adapter` to a `module:factory` path and put the factory arguments in `model`. The factory receives `reference=True` or `False`. Its module exposes `forward(studies, report_pairs)` for report-only sequence log-probabilities and `generate(studies, **settings)` for refresh. For counterfactual construction, implement `entity_scorer(vocabulary)` on the frozen adapter following the [R2GenGPT scorer](dpo_clin/training/uncertainty.py).

## Citation

```bibtex
@inproceedings{hu2026linguistically,
  title={Linguistically-Aligned and Visually-Grounded Preference Optimization for Clinically-Augmented Medical Report Generation},
  author={Hu, Qiang and Luo, Yuxuan and Guo, Yingjie and Wang, Hao and Wang, Qimei and Li, Qiang and Wang, Zhiwei},
  booktitle={European Conference on Computer Vision},
  pages={187--204},
  year={2026},
  organization={Springer}
}
```

The implementation builds on [R2GenGPT](https://github.com/wang-zhanyu/R2GenGPT), [RaTEScore](https://github.com/MAGIC-AI4Med/RaTEScore), [MedKLIP](https://github.com/MediaBrain-SJTU/MedKLIP), and [Hugging Face Accelerate](https://github.com/huggingface/accelerate).
