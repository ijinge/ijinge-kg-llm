import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from kgqa.monitor import last_line, log_info, metrics, state
from kgqa.progress import Progress
from kgqa.run import feedback_counts


class Monitor(unittest.TestCase):
    def test_status(self):
        with tempfile.TemporaryDirectory() as path:
            log = Path(path) / "experiment.log"
            log.write_text(
                "session=s pid=2 gpu=1\n"
                + "x" * 18000
                + "\nRuntimeError: bad\nworker_exit=1\n",
                encoding="utf8",
            )
            info, lines, age = log_info(log)
            self.assertEqual(info["session"], "s")
            self.assertEqual(last_line(lines), "RuntimeError: bad")
            self.assertIn("失败", state(info, lines, age))
            self.assertEqual(state(info, ["worker_exit=0"], age), "完成")
            self.assertIn("失败", state(info, ["launcher_exit=5"], age))

    def test_metrics(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            (folder / "matrix.json").write_text(
                json.dumps({"arms": ["D", "U"], "seeds": [13]})
            )
            job = folder / "D-13"
            job.mkdir()
            (job / "epochs.jsonl").write_text(
                json.dumps({"epoch": 1, "train_loss": 0.8, "val": {"f1": 0.1}})
            )
            (job / "scores.json").write_text("{")
            lines = " ".join(metrics(folder))
            self.assertIn("0/2", lines)
            self.assertIn("val_F1=0.1000", lines)
            (job / "scores.json").write_text('{"validation":{"f1":0.23}}')
            self.assertIn("1/2", metrics(folder)[0])
            self.assertIn("0/2", metrics(folder, True)[0])
            (job / "heldout.json").write_text('{"f1":0.37}')
            self.assertIn("D-13=0.3700", metrics(folder, True)[0])

    def test_feedback(self):
        states = [("s", ["r"], [], [([True, False], 2)], [0.5, 0, 0.5])]
        keys = {("s", ("r",))}
        self.assertEqual(feedback_counts(states, set(), set()), (False, False))
        self.assertEqual(feedback_counts(states, keys, set()), (True, False))
        self.assertEqual(feedback_counts(states, keys, keys), (True, True))

    def test_progress(self):
        with (
            redirect_stdout(io.StringIO()) as f,
            patch("kgqa.progress.time.monotonic", side_effect=[0, 2, 12, 13]),
        ):
            progress = Progress("training", 3)
            for i in range(1, 4):
                progress.update(i)
        self.assertNotIn("1/3", f.getvalue())
        self.assertIn("2/3", f.getvalue())
        self.assertIn("3/3", f.getvalue())
