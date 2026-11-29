"""Use RaTEScore's NER and BioLORD encoder as the ECD feature extractor."""

import numpy as np

from .matching import Entity

DEFAULT_NER = "Angelakeke/RaTE-NER-Deberta"
DEFAULT_ENCODER = "FremyCompany/BioLORD-2023-C"
PRESENT_LABELS = {"ANATOMY", "DISEASE", "ABNORMALITY"}
ABSENT_LABELS = {"NON-DISEASE", "NON-ABNORMALITY"}


class RaTEFeatures:
    def __init__(self, ner_model: str, embedding_model: str, device: str, batch_size: int):
        try:
            import torch
            from loguru import logger
            from RaTEScore.score import process_embedding, run_ner
            from transformers import AutoModel, AutoModelForTokenClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install the ECD model dependencies with pip install -e '.[ratescore]'.") from exc

        # PyRuSH debug messages contain the full tokenized reports.
        logger.disable("PyRuSH")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.run_ner = run_ner
        self.process_embedding = process_embedding
        self.ner_tokenizer = AutoTokenizer.from_pretrained(ner_model)
        self.ner_model = AutoModelForTokenClassification.from_pretrained(ner_model).eval().to(self.device)
        self.labels = self.ner_model.config.id2label
        self.embedding_tokenizer = AutoTokenizer.from_pretrained(embedding_model)
        self.embedding_model = AutoModel.from_pretrained(embedding_model).eval().to(self.device)

    def extract(self, reports: list[str]) -> list[list[Entity]]:
        entities = [[] for _ in reports]
        # Upstream filters out sentences shorter than three characters, so submit
        # only reports that contribute a sentence to its flattened NER batch.
        from RaTEScore.utils import sentence_split

        valid = [i for i, report in enumerate(reports) if sentence_split([report])[0]]
        if not valid:
            return entities
        extracted = self.run_ner(
            [reports[i] for i in valid], self.labels, self.ner_tokenizer,
            self.ner_model, self.device, self.batch_size,
        )
        for i, pairs in zip(valid, extracted, strict=True):
            for text, label in pairs:
                label = label.upper()
                if label in ABSENT_LABELS:
                    assertion = "Absent"
                elif label in PRESENT_LABELS:
                    assertion = "Present"
                else:
                    raise ValueError(f"Unexpected RaTE-NER entity label: {label!r}.")
                if text.strip():
                    entities[i].append(Entity(text.strip(), label, assertion))
        return entities

    def embed(self, entities: list[Entity]) -> np.ndarray:
        """Return normalized BioLORD vectors in the order of the input entities."""
        vectors, _ = self.process_embedding(
            [(entity.text, entity.label) for entity in entities],
            self.embedding_tokenizer, self.embedding_model, self.device,
        )
        vectors = vectors.float().numpy()
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, np.finfo(vectors.dtype).tiny)

    def similarities(self, prediction: list[Entity], gt: list[Entity]) -> np.ndarray:
        if not prediction or not gt:
            return np.empty((len(prediction), len(gt)))
        vectors = self.embed(prediction + gt)
        return vectors[:len(prediction)] @ vectors[len(prediction):].T
