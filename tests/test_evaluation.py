import json
from pathlib import Path
import tempfile
import unittest

from ego2dex.evaluation.summary import summarize


class EvaluationTest(unittest.TestCase):
    def test_bidex_full_credit_can_still_fail_final_state(self):
        row = dict(
            task="task", domain="in_domain", seed=0, ep=0, score=100, max_score=100, success=False
        )
        with tempfile.TemporaryDirectory() as folder:
            result = Path(folder) / "episodes.jsonl"
            result.write_text(json.dumps(row))
            scores = summarize([result], "bidex100")
        self.assertEqual(scores["progress_percent"], 100)
        self.assertEqual(scores["success_percent"], 0)
        self.assertFalse(scores["complete"])
