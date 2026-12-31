"""Reference-model uncertainty and constrained entity ranking for §4.4."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import heapq
import math

import torch


@dataclass(frozen=True)
class Mention:
    index: int  # Position in the original ECD CM list.
    start: int
    end: int
    kind: str


@dataclass(frozen=True)
class Risk:
    index: int
    entropy: float
    replacement: str | None


@dataclass
class EntityTrie:
    children: dict[int, "EntityTrie"] = field(default_factory=dict)
    text: str | None = None

    def add(self, tokens: Iterable[int], text: str) -> None:
        node = self
        for token in tokens:
            node = node.children.setdefault(token, EntityTrie())
        if node is not self and node.text is None:
            node.text = text


def second_entity(root: EntityTrie, first_log_probs: torch.Tensor,
                  continuation: Callable[[tuple[int, ...]], torch.Tensor]) -> str | None:
    """Exact top-two search under the autoregressive distribution on a lexicon.

    The log probability of a prefix bounds the log probability of every
    completion below it. Only expand prefixes that can still reach rank two.
    """
    queue = []

    def expand(node: EntityTrie, prefix: tuple[int, ...], cost: float, log_probs: torch.Tensor):
        ids = list(node.children)
        scores = log_probs[ids].tolist()
        for token, score in zip(ids, scores, strict=True):
            if math.isfinite(score):
                heapq.heappush(queue, (cost - score, prefix + (token,), node.children[token]))

    expand(root, (), 0.0, first_log_probs)
    found = set()
    while queue:
        cost, prefix, node = heapq.heappop(queue)
        if node.text is not None:
            # Casing variants of a single entity must not occupy both ranks.
            found.add(node.text.casefold())
            if len(found) == 2:
                return node.text
        if node.children:
            expand(node, prefix, cost, continuation(prefix))
    return None


def token_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Shannon entropy in nats over the full vocabulary at each token."""
    probs = logits.float().softmax(dim=-1)
    entropy = torch.special.entr(probs).sum(dim=-1)
    if not torch.isfinite(entropy).all():
        raise ValueError("Reference model returned nonfinite token entropy.")
    return entropy


class ReferenceScorer:
    """Teacher-force the complete prediction and score alternatives at each CM span."""

    def __init__(self, adapter, vocabulary: dict[str, set[str]], offsets_tokenizer):
        if adapter.training or any(p.requires_grad for p in adapter.parameters()):
            raise ValueError("Entity scoring requires a frozen reference in evaluation mode.")
        self.adapter = adapter
        self.offsets_tokenizer = offsets_tokenizer
        self.tries = {}
        for kind, candidates in vocabulary.items():
            trie = EntityTrie()
            for text in sorted(candidates):
                tokens = adapter.tokenizer(text, add_special_tokens=False).input_ids
                if adapter.tokenizer.unk_token_id not in tokens:
                    trie.add(tokens, text)
            self.tries[kind] = trie

    @torch.inference_mode()
    def __call__(self, images: tuple[str, ...], report: str, mentions: list[Mention],
                 threshold: float) -> list[Risk]:
        encoded = self.offsets_tokenizer(report, add_special_tokens=False, return_offsets_mapping=True)
        ids = self.adapter.tokenizer(report, add_special_tokens=False).input_ids
        if encoded.input_ids != ids:
            raise ValueError("Fast tokenizer offsets do not match the R2GenGPT report token IDs.")
        language = self.adapter.language
        prefix = self.adapter._prefix([images])
        tokens = torch.tensor([ids], device=prefix.device)
        embeds = language.get_input_embeddings()(tokens)
        output = language(inputs_embeds=torch.cat((prefix, embeds), dim=1), use_cache=True, return_dict=True)
        # A causal logit immediately BEFORE a report token predicts that token.
        offset = prefix.shape[1]
        logits = output.logits[0, offset - 1:-1]
        entropies = token_entropy(logits).tolist()
        cache = output.past_key_values
        risks = []
        # Reuse the prefill cache. Later spans are scored first, so cropping
        # never discards context required by a preceding span.
        for mention in sorted(mentions, key=lambda item: item.start, reverse=True):
            positions = [i for i, (begin, end) in enumerate(encoded.offset_mapping)
                         if end > mention.start and begin < mention.end]
            if not positions:
                raise ValueError("CM span has no corresponding reference tokens.")
            entropy = max(entropies[i] for i in positions)
            if entropy <= threshold:
                continue
            start = positions[0]
            trie = self.tries.get(mention.kind)
            # The lexicon is tokenized at word boundaries. Never score an
            # isolated word against a context ending inside a word.
            original = self.adapter.tokenizer(report[mention.start:mention.end], add_special_tokens=False).input_ids
            if not trie or ids[start:positions[-1] + 1] != original:
                risks.append(Risk(mention.index, entropy, None))
                continue

            def continuation(path: tuple[int, ...]) -> torch.Tensor:
                cache.crop(offset + start)
                next_ids = torch.tensor([path], device=prefix.device)
                result = language(input_ids=next_ids, past_key_values=cache, use_cache=True, return_dict=True)
                return result.logits[0, -1].float().log_softmax(dim=-1)

            replacement = second_entity(trie, logits[start].float().log_softmax(dim=-1), continuation)
            risks.append(Risk(mention.index, entropy, replacement))
        return risks
