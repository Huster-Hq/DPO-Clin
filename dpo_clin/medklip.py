"""Load the image branch of a pretrained MedKLIP ResNet-50 checkpoint."""

from collections import OrderedDict
from pathlib import Path

import numpy as np


class MedKLIPSpatialEncoder:
    def __init__(self, checkpoint: Path, device: str, batch_size: int):
        try:
            from PIL import Image
            import torch
            from torchvision import models, transforms
        except ImportError as exc:
            raise RuntimeError("Install the image dependencies with pip install -e '.[retrieval]'.") from exc

        self.torch = torch
        self.open_image = Image.open
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        self.batch_size = batch_size
        self.cache: OrderedDict[Path, np.ndarray] = OrderedDict()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = weights.get("model", weights)
        state = {name.removeprefix("module."): tensor for name, tensor in state.items()}

        resnet = models.resnet50(weights=None)
        self.backbone = torch.nn.Sequential(*list(resnet.children())[:-3])
        self.projection_in = torch.nn.Linear(1024, 1024)
        self.projection_out = torch.nn.Linear(1024, 256)
        for prefix, module in (("res_features.", self.backbone), ("res_l1.", self.projection_in),
                               ("res_l2.", self.projection_out)):
            module.load_state_dict({name.removeprefix(prefix): tensor for name, tensor in state.items()
                                    if name.startswith(prefix)})
            module.eval().to(self.device)

    def encode(self, paths: list[Path]) -> np.ndarray:
        vectors = {}
        missing = []
        for path in dict.fromkeys(paths):
            if path in self.cache:
                self.cache.move_to_end(path)
                vectors[path] = self.cache[path]
            else:
                missing.append(path)

        for start in range(0, len(missing), self.batch_size):
            chunk = missing[start:start + self.batch_size]
            tensors = []
            for path in chunk:
                with self.open_image(path) as image:
                    tensors.append(self.transform(image.convert("RGB")))
            batch = self.torch.stack(tensors).to(self.device)
            with self.torch.inference_mode():
                spatial = self.backbone(batch).flatten(start_dim=2).transpose(1, 2)
                projected = self.projection_out(self.projection_in(spatial).relu())
                # Flatten the aligned patch grid to retain spatial locations in the cosine.
                flat = projected.flatten(start_dim=1).float()
                norms = flat.norm(dim=1, keepdim=True)
                if not self.torch.isfinite(norms).all() or (norms == 0).any():
                    raise ValueError("MedKLIP returned a nonfinite or zero image embedding.")
                encoded = (flat / norms).cpu().numpy()
            for path, vector in zip(chunk, encoded, strict=True):
                vectors[path] = self.cache[path] = vector.copy()
                if len(self.cache) > 512:
                    self.cache.popitem(last=False)
        return np.stack([vectors[path] for path in paths])
