"""Text tokenization and the uint8 RGB input shared by all three benchmarks."""

import html
import json
import re
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2.functional import resize
from transformers import AutoTokenizer

from .config import checkpoint_member


def resize_rgb(image, size=(256, 320), *, antialias=True):
    """Resize uint8 [...,3,H,W] RGB using the training pipeline's v2 pixel kernel."""
    if tuple(image.shape[-2:]) == tuple(size):
        return image
    return resize(image, list(size), interpolation=InterpolationMode.BICUBIC, antialias=antialias)


class Ego2DexProcessor:
    def __init__(self, tokenizer, config=None):
        self.tokenizer = tokenizer
        self.config = dict(
            tokenizer_subdir="tokenizer",
            image_size_hw=[256, 320],
            image_resize_interpolation="bicubic",
            resize_antialias=True,
            max_text_length=512,
            padding="max_length",
            truncation=True,
            add_special_tokens=True,
            text_padding_side="right",
        )
        self.config.update(config or {})
        self.tokenizer.padding_side = self.config["text_padding_side"]

    @classmethod
    def from_pretrained(cls, directory):
        path = Path(directory)
        config = json.loads((path / "processor_config.json").read_text())
        return cls(
            AutoTokenizer.from_pretrained(
                checkpoint_member(path, config["tokenizer_subdir"], directory=True),
                local_files_only=True,
                trust_remote_code=False,
            ),
            config,
        )

    @classmethod
    def from_foundation(cls, directory):
        tokenizer = Path(directory) / "google" / "umt5-xxl"
        return cls(
            AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, trust_remote_code=False)
        )

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        tokenizer = checkpoint_member(path, self.config["tokenizer_subdir"], directory=True)
        self.tokenizer.save_pretrained(tokenizer)
        (path / "processor_config.json").write_text(json.dumps(self.config, indent=2) + "\n")

    def encode_text(self, instruction):
        import ftfy

        single = isinstance(instruction, str)
        texts = [instruction] if single else instruction
        texts = [
            re.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(s))).strip()) for s in texts
        ]
        batch = self.tokenizer(
            texts,
            max_length=self.config["max_text_length"],
            padding=self.config["padding"],
            truncation=self.config["truncation"],
            add_special_tokens=self.config["add_special_tokens"],
            return_tensors="pt",
        )
        out = {"input_ids": batch.input_ids, "attention_mask": batch.attention_mask.bool()}
        return {k: v[0] for k, v in out.items()} if single else out

    def process_images(self, frames):
        """Accept PIL/uint8 HWC or CHW frames and return [T,3,H,W]."""
        if not isinstance(frames, (list, tuple)) and getattr(frames, "ndim", 0) != 4:
            frames = [frames]
        out = []
        for frame in frames:
            frame = frame if torch.is_tensor(frame) else torch.from_numpy(np.array(frame, copy=True))
            if frame.ndim != 3 or frame.dtype != torch.uint8:
                raise ValueError("Expected uint8 RGB frames")
            if frame.shape[0] != 3:
                frame = frame.permute(2, 0, 1)
            if frame.shape[0] != 3:
                raise ValueError("Expected three RGB channels")
            frame = resize_rgb(
                frame, self.config["image_size_hw"], antialias=self.config["resize_antialias"]
            )
            out.append(frame.contiguous())
        return torch.stack(out)
