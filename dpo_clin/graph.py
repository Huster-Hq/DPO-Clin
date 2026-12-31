"""Sentence-local verification of counterfactual entities with Stanford RadGraph."""

from pathlib import Path

import torch


# RadGraph relations are directed, even when the substituted node is the target.
RELATIONS = {
    "located_at": {("OBS", "ANAT")},
    "suggestive_of": {("OBS", "OBS")},
    "modify": {("OBS", "OBS"), ("ANAT", "ANAT")},
}


def valid_substitution(graph: dict, sentence: str, start: int, end: int) -> bool:
    """Check the edited occurrence, rather than any mention of the same name."""
    tokens = graph["text"].split()
    # RadGraph inserts spaces around punctuation. Align both strings by
    # non-whitespace character offsets, using its inclusive token indices.
    if "".join(tokens) != "".join(sentence.split()):
        return False
    left = len("".join(sentence[:start].split()))
    right = left + len("".join(sentence[start:end].split()))
    offsets = [0]
    for token in tokens:
        offsets.append(offsets[-1] + len(token))

    entities = graph["entities"]
    edited = set()
    for key, entity in entities.items():
        begin, stop = offsets[entity["start_ix"]], offsets[entity["end_ix"] + 1]
        if begin < right and stop > left:
            edited.add(key)
    if not edited:
        return False
    if len(edited) == len(entities):
        return True  # There is no other entity in this sentence to link to.

    kinds = {key: entity["label"].split("-")[0] for key, entity in entities.items()}
    for source, entity in entities.items():
        for relation, target in entity["relations"]:
            if (source in edited) == (target in edited):
                continue
            if (kinds[source], kinds.get(target)) in RELATIONS.get(relation, ()):
                return True
    return False


class RadGraphVerifier:
    def __init__(self, device: str, cache: Path | None = None):
        try:
            from radgraph import RadGraph
            from RaTEScore.utils import nlp
        except ImportError as exc:
            raise RuntimeError("Install the latent risk dependencies with pip install -e '.[ratescore,latent]'.") from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        target = torch.device(device)
        cuda = (target.index or 0) if target.type == "cuda" else -1
        self.graph = RadGraph(model_type="radgraph", cuda=cuda,
                              model_cache_dir=str(cache) if cache else None).eval()
        self.nlp = nlp

    @torch.inference_mode()
    def __call__(self, report: str, spans: list[tuple[int, int]]) -> bool:
        sentences = list(self.nlp(report).sents)
        checks = {}
        for start, end in spans:
            sentence = next((s for s in sentences if s.start_char <= start < end <= s.end_char), None)
            if sentence is None:
                return False
            checks.setdefault(sentence.text, []).append((start - sentence.start_char, end - sentence.start_char))
        if not checks:
            return False
        graphs = self.graph(list(checks))
        for index, (sentence, edits) in enumerate(checks.items()):
            if str(index) not in graphs:
                raise RuntimeError("RadGraph did not return an annotation for every edited sentence.")
            if not all(valid_substitution(graphs[str(index)], sentence, start, end) for start, end in edits):
                return False
        return True
