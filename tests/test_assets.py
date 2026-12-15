import unittest
from pathlib import Path
from unittest.mock import patch
from kgqa.data import manifest, public_files
from tools.download import select


class AssetPlan(unittest.TestCase):
    def test_small_run(self):
        jobs = select(manifest(), ["train", "validation", "e5", "qwen"], True)
        self.assertEqual(
            {r["path"] for r in jobs if r["path"].endswith(".parquet")},
            {
                f"data/{s}/{n}0000.parquet"
                for n in ("webqsp", "cwq")
                for s in ("train", "validation")
            },
        )
        self.assertEqual(len([j for j in jobs if j["group"] == "qwen"]), 2)
        self.assertEqual(len([j for j in jobs if j["group"] == "e5"]), 6)

    def test_full_split_is_not_truncated(self):
        with patch.object(
            Path,
            "is_file",
            autospec=True,
            side_effect=lambda p: p.name.endswith("0000.parquet"),
        ):
            self.assertEqual(
                public_files("cwq", "train", 12), [Path("data/train/cwq0000.parquet")]
            )
            with self.assertRaisesRegex(FileNotFoundError, "cwq0001.parquet"):
                public_files("cwq", "train")
            with self.assertRaisesRegex(FileNotFoundError, "webqsp0001.parquet"):
                public_files("webqsp", "train")
        self.assertEqual(len(select(manifest(), ["train", "validation"])), 24)
