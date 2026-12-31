"""Adapter for Swin/Llama R2GenGPT checkpoints with a frozen Swin encoder."""

from pathlib import Path

from PIL import Image
import torch
from torch import nn
from transformers import AutoImageProcessor, LlamaForCausalLM, LlamaTokenizer, LlamaTokenizerFast, SwinModel

from .loss import completion_logprobs
from .uncertainty import ReferenceScorer

PROMPT = 'Generate a comprehensive and detailed diagnosis report for this chest xray image.'


class _LegacyHparams(dict):
    """Deserialize Lightning's data-only checkpoint metadata without importing Lightning."""


class R2GenGPTAdapter(nn.Module):
    def __init__(self, *, reference: bool, vision_model: str, llama_model: str, sft_checkpoint: str,
                 dtype: str = "bfloat16", max_length: int = 60, global_only: bool = False,
                 trainable: str = "lora", lora_rank: int = 16, lora_alpha: int = 16,
                 prompt: str = PROMPT, end_symbol: str = "</s>"):
        super().__init__()
        if dtype not in {"float32", "bfloat16", "float16"} or max_length < 1:
            raise ValueError("Invalid R2GenGPT weight dtype or max_length.")
        if trainable not in {"lora", "projection"}:
            raise ValueError("R2GenGPT trainable must be lora or projection.")
        self.max_length, self.global_only, self.end_symbol = max_length, global_only, end_symbol
        self.image_processor = AutoImageProcessor.from_pretrained(vision_model, use_fast=False)
        self.tokenizer = LlamaTokenizer.from_pretrained(llama_model)
        self.tokenizer.pad_token_id = 0
        self.tokenizer.padding_side = "right"
        self.vision = SwinModel.from_pretrained(vision_model)
        self.language = LlamaForCausalLM.from_pretrained(llama_model, torch_dtype=getattr(torch, dtype),
                                                         attn_implementation="eager")
        width = self.language.config.hidden_size
        self.llama_proj = nn.Linear(self.vision.num_features, width)
        self.layer_norm = nn.LayerNorm(width)
        with torch.serialization.safe_globals([(_LegacyHparams, "lightning.pytorch.utilities.parsing.AttributeDict")]):
            saved = torch.load(Path(sft_checkpoint), map_location="cpu", weights_only=True)
        weights = saved["model"]
        projection_keys = {"llama_proj.weight", "llama_proj.bias", "layer_norm.weight", "layer_norm.bias"}
        if weights.keys() != projection_keys:
            raise ValueError("This R2GenGPT adapter expects a shallow SFT checkpoint containing projection and layer norm.")
        self.load_state_dict(weights, strict=False)
        self.requires_grad_(False)
        if not reference:
            if trainable == "projection":
                self.llama_proj.requires_grad_(True)
                self.layer_norm.requires_grad_(True)
            else:
                from peft import LoraConfig, get_peft_model

                self.language = get_peft_model(self.language, LoraConfig(
                    r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0,
                    target_modules="all-linear", task_type="CAUSAL_LM",
                ))
        before = self.tokenizer("Human: <Img>", add_special_tokens=False).input_ids
        after = self.tokenizer(f"</Img> {prompt} \nAssistant:", add_special_tokens=False).input_ids
        self.register_buffer("before_image", torch.tensor([self.tokenizer.bos_token_id, *before]), persistent=False)
        self.register_buffer("after_image", torch.tensor(after), persistent=False)

    def _prefix(self, studies: list[tuple[str, ...]]) -> torch.Tensor:
        images = []
        for study in studies:
            for path in study:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
        # Run the fixed visual tower in evaluation mode and average within each study.
        self.vision.eval()
        with torch.no_grad():
            pixels = self.image_processor(images=images, return_tensors="pt").pixel_values.to(self.before_image.device)
            outputs = self.vision(pixels)
            features = outputs.pooler_output[:, None, :] if self.global_only else outputs.last_hidden_state
            average = torch.stack([views.mean(dim=0) for views in features.split([len(s) for s in studies])])
        embed = self.language.get_input_embeddings()
        image_features = self.layer_norm(self.llama_proj(average.to(self.llama_proj.weight.dtype)))
        before = embed(self.before_image).unsqueeze(0).expand(len(studies), -1, -1)
        after = embed(self.after_image).unsqueeze(0).expand(len(studies), -1, -1)
        return torch.cat((before, image_features.to(before.dtype), after), dim=1)

    def forward(self, studies: list[tuple[str, ...]], reports: list[tuple[str, str]]) -> torch.Tensor:
        prefix = self._prefix(studies).repeat_interleave(2, dim=0)
        texts = [report + self.end_symbol for pair in reports for report in pair]
        encoded = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                                 max_length=self.max_length, add_special_tokens=False).to(prefix.device)
        embeds = self.language.get_input_embeddings()(encoded.input_ids)
        attention = torch.cat((encoded.attention_mask.new_ones(prefix.shape[:2]), encoded.attention_mask), dim=1)
        out = self.language(inputs_embeds=torch.cat((prefix, embeds), dim=1), attention_mask=attention,
                            use_cache=False, return_dict=True)
        return completion_logprobs(out.logits, encoded.input_ids, encoded.attention_mask).reshape(len(studies), 2)

    def entity_scorer(self, vocabulary: dict[str, set[str]]) -> ReferenceScorer:
        offsets = LlamaTokenizerFast.from_pretrained(self.tokenizer.name_or_path)
        return ReferenceScorer(self, vocabulary, offsets)

    @torch.no_grad()
    def generate(self, studies: list[tuple[str, ...]], **settings) -> list[str]:
        prefix = self._prefix(studies)
        options = {"max_new_tokens": self.max_length, "do_sample": False, **settings}
        ids = self.language.generate(inputs_embeds=prefix, attention_mask=torch.ones_like(prefix[:, :, 0], dtype=torch.long),
                                     pad_token_id=self.tokenizer.pad_token_id, **options)
        return [text.strip() for text in self.tokenizer.batch_decode(ids, skip_special_tokens=True)]
