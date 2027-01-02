"""Regression tests for Hy-MT3 cache resolution and fresh-cache behavior."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import dub.translate as tr  # noqa: E402

REPO = "tencent/Hy-MT3-1.8B"
REPO_DIR = "models--tencent--Hy-MT3-1.8B"


def make_cache(root: Path, *, config: dict | None = None, weights: bool = True) -> Path:
    repo = root / REPO_DIR
    snap = repo / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("abc123", encoding="utf-8")
    if config is not None:
        (snap / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if weights:
        (snap / "model.safetensors").write_bytes(b"weights")
    return snap


class HyCacheTests(unittest.TestCase):
    def test_valid_snapshot_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = make_cache(root, config={"model_type": "hunyuan_v1_dense"})
            with mock.patch.object(tr, "_hy_cache_roots", return_value=[root]):
                reasons = []
                self.assertEqual(tr._hy_local_snapshot(REPO, reasons), snap)
                self.assertEqual(reasons, [])

    def test_lookup_retries_whole_pass(self):
        calls = {"n": 0}

        def flaky(repo_id, reasons=None):
            calls["n"] += 1
            if calls["n"] < 3:
                if reasons is not None:
                    reasons.append(f"listing failed attempt {calls['n']}")
                return None
            return Path("recovered-snapshot")

        reasons = []
        with mock.patch.object(tr, "_hy_local_snapshot_once", side_effect=flaky):
            self.assertEqual(tr._hy_local_snapshot(REPO, reasons), Path("recovered-snapshot"))
        self.assertEqual(calls["n"], 3)
        # Issues from failed passes matter only when every pass fails; success
        # returns the recovered snapshot without noisy diagnostics.
        self.assertEqual(reasons, [])

    def test_corrupt_existing_cache_raises_actionable_error_not_remote(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_cache(root, config={"not_model_type": True})
            with mock.patch.object(tr, "_hy_cache_roots", return_value=[root]):
                import transformers
                with mock.patch.object(transformers.AutoConfig, "from_pretrained") as cfg:
                    with self.assertRaises(RuntimeError) as raised:
                        tr.HyMT3Translator(REPO, device="cpu").load()
                    cfg.assert_not_called()
            text = str(raised.exception)
            self.assertIn("cache folder exists but no usable local snapshot validated", text)
            self.assertIn("no model_type", text)

    def test_fresh_empty_cache_keeps_repo_id_download_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(tr, "_hy_cache_roots", return_value=[root]):
                import transformers
                with mock.patch.object(
                    transformers.AutoConfig,
                    "from_pretrained",
                    side_effect=ValueError("simulated offline"),
                ) as cfg:
                    with self.assertRaises(RuntimeError) as raised:
                        tr.HyMT3Translator(REPO, device="cpu").load()
            self.assertEqual(cfg.call_args.args[0], REPO)
            self.assertIs(cfg.call_args.kwargs.get("local_files_only"), False)
            self.assertIn("searched local caches", str(raised.exception))
            self.assertIn("no snapshots folder", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
