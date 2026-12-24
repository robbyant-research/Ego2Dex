import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from ego2dex.evaluation.dexjoco import __main__ as runner


class DexJoCoLifecycleTest(unittest.TestCase):
    def test_previous_environment_is_gone_before_the_next_seed(self):
        previous = []
        closed = []

        class Environment:
            _front_camera_id = 0

            def __init__(self, seed):
                self.seed = seed
                self._model = SimpleNamespace(cam_pos=np.zeros((1, 3)), cam_quat=np.zeros((1, 4)))

            @property
            def unwrapped(self):
                return self

            def randomize_camera(self):
                pass

            def close(self):
                closed.append(self.seed)

        def create(*, seed, **options):
            if previous:
                self.assertIsNone(previous[-1](), "previous renderer survived into the next seed")
            env = Environment(seed)
            previous.append(weakref.ref(env))
            return env

        def episode(env, *args):
            if env.seed == 1:
                raise RuntimeError("episode interrupted")
            return {"seed": env.seed}

        task_config = SimpleNamespace(get_environment=create)
        tasks = SimpleNamespace(CONFIG_MAPPING={"water_plant": lambda: task_config})
        with tempfile.TemporaryDirectory() as folder:
            config_dir = Path(folder) / "configs" / "rand_full"
            config_dir.mkdir(parents=True)
            (config_dir / "water_plant.yaml").write_text("{}")
            output = Path(folder) / "episodes.jsonl"
            argv = [
                "dexjoco", "--sim-root", folder, "--tasks", "water_plant",
                "--conditions", "spatial+appearance", "--seeds", "0", "1",
                "--episodes", "1", "--output", str(output),
            ]
            with (
                patch.dict(sys.modules, {"dexjoco.tasks": tasks}),
                patch.object(sys, "argv", argv),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys, "stdout", io.StringIO()),
                patch.object(runner, "run_episode", episode),
            ):
                with self.assertRaisesRegex(RuntimeError, "episode interrupted"):
                    runner.main()
            self.assertEqual(json.loads(output.read_text()), {"seed": 0})
            self.assertEqual(closed, [0, 1])
