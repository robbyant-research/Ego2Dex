"""CPU regressions for checkpoint continuation and published inference numerics."""

import tempfile
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from ego2dex.model.checkpoint import assign_tensors, indexed_tensors, save_checkpoint
from ego2dex.model.policy import stable_velocity
from ego2dex.model.processor import resize_rgb
from ego2dex.model.wan.vae import ResidualBlock
from ego2dex.training.state import restore_training_state, save_training_checkpoint


class SmallPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(8, 12), nn.GELU(), nn.Linear(12, 4))
        self.config = SimpleNamespace(model_type="test_mlp")
        self.normalization = {}

    def update(self, optimizer):
        optimizer.zero_grad()
        loss = self.network(torch.randn(4, 8)).square().mean()
        loss.backward()
        optimizer.step()
        return loss.detach()


class RuntimeTest(unittest.TestCase):
    def test_sharded_hf_resume_preserves_next_update(self):
        with tempfile.TemporaryDirectory() as tmp, patch("torch.cuda.is_available", return_value=False):
            torch.manual_seed(42)
            model = SmallPolicy()
            opt = torch.optim.AdamW(model.parameters())
            model.update(opt)
            # Exercise the production sharded file path with a few hundred bytes on CPU.
            save_small_shards = partial(save_checkpoint, shard_bytes=256)
            config = {"world_size": 1, "batch_size": 4}
            cursor = SimpleNamespace(epoch=3, offset=16)
            processor = SimpleNamespace(save_pretrained=lambda directory: None)
            with patch("ego2dex.training.state.save_checkpoint", save_small_shards):
                step = save_training_checkpoint(tmp, 1, model, processor, opt, cursor, config)
            self.assertTrue((step / "hf_ckpt" / "model.safetensors.index.json").is_file())
            expected = model.update(opt)

            restored = SmallPolicy()
            assign_tensors(restored, indexed_tensors(step / "hf_ckpt", "model"))
            resumed_opt = torch.optim.AdamW(restored.parameters())
            saved_step, saved_cursor = restore_training_state(step, resumed_opt, config)
            self.assertEqual((saved_step, saved_cursor), (1, (3, 16)))
            self.assertTrue(torch.equal(restored.update(resumed_opt), expected))
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]), key)
            for param, moments in opt.state_dict()["state"].items():
                for key, value in moments.items():
                    self.assertTrue(torch.equal(value, resumed_opt.state_dict()["state"][param][key]))

    def test_independent_video_cache_cursors(self):
        block = ResidualBlock(4, 4, dropout=0.0).eval()
        frame = torch.ones(1, 4, 1, 4, 4)
        first, _, cursor = block(frame, feat_cache=[None, None])
        second, _, next_cursor = block(frame, feat_cache=[None, None])
        self.assertEqual(cursor, [2])
        self.assertEqual(next_cursor, [2])
        self.assertIsNot(cursor, next_cursor)
        self.assertTrue(torch.equal(first, second))

    def test_uint8_antialiased_bicubic_pixels(self):
        channel = torch.tensor(
            [[126, 92, 126, 245], [182, 56, 251, 150], [125, 65, 22, 180], [59, 40, 250, 241]],
            dtype=torch.uint8,
        )
        rgb = channel.expand(3, -1, -1).contiguous()
        resized = resize_rgb(rgb, size=(7, 7))
        self.assertEqual(resized[0, 0].tolist(), [124, 112, 96, 95, 122, 212, 255])
        self.assertEqual(resized[0, 3].tolist(), [169, 128, 62, 87, 133, 151, 158])

    def test_velocity_cache_requires_both_streams_and_every_row(self):
        initial = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        self.assertTrue(stable_velocity((initial, initial), (initial, 2 * initial)))
        # This batch's mean cosine exceeds .99, but the second action row falls below .99.
        changed = torch.tensor([[1.0, 0.0], [0.985, 0.17255]])
        self.assertFalse(stable_velocity((initial, initial), (initial, changed)))
        self.assertFalse(stable_velocity((initial, initial), (changed, initial)))
        self.assertFalse(stable_velocity((initial, torch.zeros_like(initial)), (initial, initial)))


if __name__ == "__main__":
    unittest.main()
