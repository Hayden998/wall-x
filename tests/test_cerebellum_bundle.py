"""Relocation, immutable baseline and SDK admission failures without a GPU."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from wall_x.inference.cerebellum.bundle import export_bundle
from wall_x.inference.cerebellum.config import WallXEngineConfig
from wall_x.inference.cerebellum.selfcheck import (
    OUTPUT_KEYS,
    asset_fingerprint,
    load_baseline,
    sha256,
)
from wallx_infer import WallXDualHeadPolicy


class BundleTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "source"
        source.mkdir()
        for name in (
            "config.json",
            "config.yml",
            "model.safetensors",
            "normalizer_action.pth",
            "normalizer_propri.pth",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            (source / name).write_bytes(b"fixture")
        (source / "serving_assets").mkdir()
        (source / "serving_assets" / "calibration.json").write_text("{}")
        golden = root / "golden.npz"
        config = WallXEngineConfig(
            checkpoint_dir=str(source),
            norm_key="x2_normal",
            robot_id="10070",
            golden_path=str(golden),
            compile_mode="cuda_graph",
        )
        requests = [{"cerebellum": {"hist_follow": [0] * n}} for n in (0, 2, 4)]
        meta = {
            "schema": 1,
            "semantic_config": config.semantic_config(),
            "assets": asset_fingerprint(config),
        }
        arrays = {f"case{i}.{k}": np.zeros(1) for i in range(3) for k in OUTPUT_KEYS}
        np.savez(
            golden, metadata=json.dumps(meta), requests=json.dumps(requests), **arrays
        )
        return config

    def test_export_survives_relocation_and_preserves_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.fixture(root)
            original = sha256(config.golden_path)
            dest = root / "bundle"
            export_bundle(config, dest)
            with self.assertRaises(FileExistsError):
                export_bundle(config, dest)
            moved = root / "relocated"
            dest.rename(moved)
            shutil.rmtree(root / "source")
            current = WallXEngineConfig.from_file(moved / "deployment/engine.json")
            self.assertEqual(sha256(current.golden_path), original)
            load_baseline(current.golden_path, current, asset_fingerprint(current))
            self.assertFalse(any(p.is_symlink() for p in moved.rglob("*")))
            (moved / "serving_assets/calibration.json").write_text('{"changed":true}')
            with patch("wall_x.inference.cerebellum.engine.WallXEngine") as constructor:
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    WallXDualHeadPolicy.from_pretrained(moved)
                constructor.assert_not_called()

    def test_sdk_rejects_numerical_drift_before_returning_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.fixture(root)
            dest = root / "bundle"
            export_bundle(config, dest)
            with (
                patch("wall_x.inference.cerebellum.engine.WallXEngine") as constructor,
                patch(
                    "wall_x.inference.cerebellum.selfcheck.check_baseline",
                    return_value={"status": "failed"},
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "selfcheck failed"):
                    WallXDualHeadPolicy.from_pretrained(dest)
                constructor.return_value.reset.assert_not_called()


if __name__ == "__main__":
    unittest.main()
