"""Serve an exported Ego2Dex post-training checkpoint to any of the three simulators."""

import argparse
import base64
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging

import numpy as np
import torch

from ego2dex.data.transforms import PolicyTransform
from ego2dex.model import Ego2DexPolicy, Ego2DexProcessor


HANDS = {"sharpa": 0, "allegro": 1, "shadow": 2, "wuji": 3}


class Policy:
    def __init__(self, checkpoint, device):
        self.model = Ego2DexPolicy.from_pretrained(checkpoint, device=device).eval()
        self.processor = Ego2DexProcessor.from_pretrained(checkpoint)
        self.benchmark = self.model.config.benchmark
        if self.benchmark not in ("bidex100", "dexjoco", "bench2dex"):
            raise ValueError("Evaluation requires a post-trained benchmark checkpoint")

    @lru_cache(maxsize=4)
    def transform(self, hand):
        return PolicyTransform(self.benchmark, hand, self.model.normalization)

    @lru_cache(maxsize=256)
    def text(self, instruction):
        return self.processor.encode_text([instruction])

    def prepare(self, request):
        if request["benchmark"] != self.benchmark:
            raise ValueError(f"Checkpoint was trained for {self.benchmark}")
        hand = request["hand_type"]
        valid = np.asarray(request["valid"], bool)
        state = np.asarray(request["state"], np.float32)
        if state.shape != (68,) or valid.shape != (68,) or not np.isfinite(state).all():
            raise ValueError("Expected a single finite D68 state and validity mask")
        shape = tuple(request["shape"])
        if len(shape) != 3 or shape[-1] != 3:
            raise ValueError("Expected an RGB image")
        image = np.frombuffer(
            base64.b64decode(request["image"], validate=True), dtype=np.uint8
        ).reshape(shape)
        transform = self.transform(hand)
        prepared, state_mask = transform.prepare_state(state, valid)
        generation = np.asarray(state_mask, dtype=bool).copy()
        for i, q in ((18, 14), (50, 41)):
            generation[i : i + 32] = valid[q + transform.source].all()
        return (
            self.processor.process_images(image),
            torch.as_tensor(prepared),
            torch.as_tensor(state_mask),
            torch.from_numpy(generation),
            transform,
            state,
            valid,
        )

    @torch.inference_mode()
    def predict(self, requests):
        limit = 4 if self.benchmark == "bidex100" else 1
        if not isinstance(requests, list) or not 1 <= len(requests) <= limit:
            raise ValueError(f"Expected between one and {limit} query rows")
        rows = [self.prepare(request) for request in requests]
        images, states, valid, generation, transforms, anchors, masks = zip(*rows)
        tokens = [self.text(request["instruction"]) for request in requests]
        kwargs = {}
        rng_state = None
        if self.benchmark == "bidex100":
            # Each episode/query owns an independent CPU RNG. Draw both noises
            # before combining up to four rows in a single Euler integration.
            ashape, vshape = self.model.sampling_noise_shapes(batch_size=1)
            actions, videos = [], []
            for request in requests:
                generator = torch.Generator(device="cpu").manual_seed(int(request["seed"]))
                actions.append(torch.randn(ashape, generator=generator, dtype=torch.float32))
                videos.append(torch.randn(vshape, generator=generator, dtype=torch.float32))
            kwargs.update(
                initial_action_noise=torch.cat(actions), initial_video_noise=torch.cat(videos)
            )
        else:
            request = requests[0]
            generator = torch.Generator(device=self.model.device)
            if request.get("rng_state"):
                rng = base64.b64decode(request["rng_state"], validate=True)
                generator.set_state(torch.from_numpy(np.frombuffer(rng, np.uint8).copy()))
            else:
                generator.manual_seed(int(request.get("seed") or 0))
            kwargs["generator"] = generator
            if self.benchmark == "bench2dex":
                kwargs["hand_type_id"] = torch.tensor([HANDS[request["hand_type"]]])
        result = self.model.sample_joint(
            current_rgb=torch.cat(images),
            input_ids=torch.cat([t["input_ids"] for t in tokens]),
            attention_mask=torch.cat([t["attention_mask"] for t in tokens]),
            faas_state=torch.stack(states),
            faas_state_valid_mask=torch.stack(valid),
            action_valid_mask=torch.stack(generation)[:, None, :].expand(-1, 32, -1),
            **kwargs,
        )
        wrist = result.actions[..., :18].float().cpu().numpy()
        qpos = result.hand_qpos.float().cpu().numpy()
        actions = np.stack(
            [
                transform.decode_actions(w, q, anchor, mask)
                for transform, w, q, anchor, mask in zip(transforms, wrist, qpos, anchors, masks)
            ]
        )
        if actions.shape != (len(requests), 32, 68) or not np.isfinite(actions).all():
            raise ValueError("Invalid decoded action chunk")
        if self.benchmark != "bidex100":
            rng_state = base64.b64encode(generator.get_state().numpy().tobytes()).decode("ascii")
        return dict(actions=actions.tolist(), rng_state=rng_state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    policy = Policy(args.checkpoint, args.device)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/predict":
                return self.send_error(404)
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 64 * 1024**2:
                    return self.send_error(413)
                result = policy.predict(json.loads(self.rfile.read(length)))
                body = json.dumps(result, allow_nan=False).encode()
            except Exception:
                logging.exception("Policy inference failed")
                return self.send_error(400, "Prediction failed. See the policy server log.")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_request(self, code="-", size="-"):
            pass

    with HTTPServer((args.host, args.port), Handler) as server:
        print(f"Serving {policy.benchmark} on http://{args.host}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
