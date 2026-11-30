# DPO-Clin

Implementation of the Entity-level Clinical Diagnostic (ECD) and ground-truth report rewriting for chest X-ray reports from [DPO-Clin §4.2](https://arxiv.org/abs/2608.08494).
The package also implements the two-stage chest X-ray retrieval in §4.3.

## Install

Use Python 3.10 or newer. Install a [PyTorch build](https://pytorch.org/get-started/locally/) for your GPU or CPU, then install the ECD package.

```bash
python -m pip install -e '.[ratescore]'
```

To run only the rewrite stage from existing ECD output, use `python -m pip install -e .`.

## Diagnose report pairs

Provide two JSON objects keyed by the same case IDs. Each value can be a report string or a single-element list containing a report string, as in R2GenGPT's `test_result.json` and `test_refs.json`.

```bash
dpo-clin-ecd diagnose \
  --predictions path/to/test_result.json \
  --references path/to/test_refs.json \
  --output outputs/ecd.json
```

ECD calls the NER and embedding routines from [RaTEScore 0.6.0](https://github.com/MAGIC-AI4Med/RaTEScore). It defaults to the official [`Angelakeke/RaTE-NER-Deberta` checkpoint](https://huggingface.co/Angelakeke/RaTE-NER-Deberta) and BioLORD-2023-C. Use `--ner-model` or `--embedding-model` to supply a different Hugging Face model ID or local checkpoint directory. A replacement NER checkpoint must use the RaTE-NER BIO label scheme.

A cosine similarity strictly above the threshold qualifies an entity pair for matching. Because Equation (2) permits an empty assignment, the solver first maximizes the number of qualifying one-to-one matches and then minimizes their total cosine distance. The default threshold is **0.4**.

| Set | Definition |
| --- | --- |
| `CM` | Matched prediction and GT entities with the same assertion |
| `FA` | Matched entities with opposite assertions |
| `ME` | Unmatched GT entities |
| `EE` | Unmatched predicted entities |

The output includes both reports, the four sets, the RaTE-NER labels and assertions, and the cosine similarity of each match. RaTE-NER's `NON-DISEASE` and `NON-ABNORMALITY` labels map to `Absent`. `DISEASE`, `ABNORMALITY`, and `ANATOMY` map to `Present`.

## Rewrite the GT in the prediction's style

```bash
cp openai.example.json openai.local.json
chmod 600 openai.local.json
```

Fill in `base_url`, `api_key`, and `model` in `openai.local.json`. Use the provider's API prefix, such as `https://api.openai.com/v1`. The client uses Chat Completions. The configured endpoint receives the two report texts and ECD annotations. Use data you are authorized to send to that endpoint.

```bash
dpo-clin-ecd rewrite \
  --diagnosis outputs/ecd.json \
  --config openai.local.json \
  --output outputs/rewrites.jsonl
```

The prompt uses the full GT as the factual source, the prediction as the stylistic template, and the four ECD sets as editing guidance. Each JSONL line has the case ID, the original prediction, and `rewritten_gt` ($\overline{y}^{\mathrm{GT}}$). The local API config and the `outputs/` directory are ignored by Git. Use `--limit 1` for a single-case smoke test. Use `--resume` with the same input and configuration to continue after an API failure. Run one rewrite process per output file.

## Retrieve a training image for a predicted report

Install the retrieval dependencies and obtain the pretrained ResNet-50 checkpoint from [MedKLIP](https://github.com/MediaBrain-SJTU/MedKLIP/tree/main/checkpoints).

```bash
python -m pip install -e '.[ratescore,retrieval]'
dpo-clin-retrieve \
  --predictions path/to/test_result.json \
  --query-annotation path/to/query_annotation.json \
  --query-image-root path/to/query_images \
  --train-annotation path/to/train_annotation.json \
  --train-image-root path/to/train_images \
  --medklip-checkpoint path/to/checkpoint_final.pth \
  --output outputs/retrieval.json
```

Annotations use the R2GenGPT format. Each split contains a list of rows with `id`, `image_path`, and `report`. `image_path` can be one path or a list of paths. Relative paths are resolved under the corresponding image root. The query split defaults to `test`, and the candidate database is the training annotation's `train` split.

1. The text stage compares the **predicted report** with each candidate training report using ECD. By default it retains candidates with a weighted text score strictly above **0.9**. The score is `2*CM / (2*CM + 2*EE + ME + FA)`, where the terms are entity counts and a pair with zero `CM` scores zero. Use `--text-score-threshold` to set the cutoff or `--strict-text` to use the paper's criterion of nonempty `CM` and empty `FA`, `ME`, and `EE`. The text stage excludes the query study when it is in the same database and excludes candidates that share a query image path.
2. The image stage flattens MedKLIP's projected spatial grid and matches every query view to a distinct candidate image. It ranks studies by the maximum sum of the assigned cosine similarities. With two views on each side, this is the greater of the two possible one-to-one sums. Image order alone does not encode projection labels. A candidate with fewer images than the query is excluded from visual ranking.

The result includes the selected candidate's `text_score`, `text_ecd_counts`, `matched_view_pairs` with their individual cosines, and `visual_similarity_sum`. `visual_similarity` reports the mean cosine across those pairs. The singular matched-image fields identify the highest-scoring pair in the assignment. Rows with no eligible study have null retrieval scores and an empty `matched_view_pairs` list. To construct M²DPO quadruplets, pass `--rewrites outputs/rewrites.jsonl` from §4.2. Matched rows then contain the query images, retrieved images, `rewritten_gt`, and `prediction`. Use `--limit` to select a smaller number of queries for verification.
