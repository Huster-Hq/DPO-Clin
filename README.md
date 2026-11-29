# DPO-Clin

Implementation of the Entity-level Clinical Diagnostic (ECD) and ground-truth report rewriting for chest X-ray reports from [DPO-Clin §4.2](https://arxiv.org/abs/2608.08494).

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
