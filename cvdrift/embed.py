"""
Image embedding — CLIP by default, ResNet-18 fallback.

Both are lazy-loaded so the rest of cvdrift (features, stats, report) can run
and be tested without torch installed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np


def _load_pil(path: Path):
    from PIL import Image
    img = Image.open(path).convert("RGB")
    return img


# ---------- CLIP ----------

@lru_cache(maxsize=2)
def _clip_bundle(name: str, pretrained: str):
    import open_clip
    import torch
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    model.eval()
    return model, preprocess, torch


class ClipEmbedder:
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai"):
        self.model_name = model_name
        self.pretrained = pretrained

    def embed(self, paths: list[Path], batch: int = 32) -> np.ndarray:
        model, preprocess, torch = _clip_bundle(self.model_name, self.pretrained)
        out = []
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            tensors = torch.stack([preprocess(_load_pil(p)) for p in chunk])
            with torch.no_grad():
                feats = model.encode_image(tensors)
                feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-12)
            out.append(feats.cpu().numpy())
        if not out:
            return np.zeros((0, 512), dtype=np.float32)
        return np.concatenate(out, axis=0)


# ---------- ResNet-18 fallback ----------

@lru_cache(maxsize=1)
def _resnet_bundle():
    import torch
    from torchvision import models, transforms
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = torch.nn.Identity()  # remove classifier, keep 512-d features
    m.eval()
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return m, preprocess, torch


class ResnetEmbedder:
    def embed(self, paths: list[Path], batch: int = 32) -> np.ndarray:
        m, preprocess, torch = _resnet_bundle()
        out = []
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            tensors = torch.stack([preprocess(_load_pil(p)) for p in chunk])
            with torch.no_grad():
                feats = m(tensors)
                feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-12)
            out.append(feats.cpu().numpy())
        if not out:
            return np.zeros((0, 512), dtype=np.float32)
        return np.concatenate(out, axis=0)


def get_embedder(name: str):
    name = name.lower()
    if name == "clip":
        return ClipEmbedder()
    if name == "resnet":
        return ResnetEmbedder()
    raise ValueError(f"unknown embedder '{name}'. Use 'clip' or 'resnet'.")
