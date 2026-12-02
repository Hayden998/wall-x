"""Configuration and golden failure-path tests; no model or GPU required."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from wall_x.inference.cerebellum.config import WallXEngineConfig
from wall_x.inference.cerebellum.selfcheck import OUTPUT_KEYS, compare, load_baseline


class EngineTests(unittest.TestCase):
    def config(self, **kwargs):
        return WallXEngineConfig(
            checkpoint_dir="/checkpoint",
            norm_key="x2_normal",
            robot_id="10070",
            **kwargs,
        )

    def outputs(self):
        result = {k: np.zeros((1, 32, 26), dtype=np.float32) for k in OUTPUT_KEYS}
        result.update(
            valid_rows=np.array([31]),
            model_valid_rows=np.array(31),
            action_horizon=np.array(32),
        )
        return result

    def test_invalid_configuration(self):
        for kwargs in (
            {"rtc_enabled": True},
            {"compile_mode": "compile"},
            {"precision": "float16"},
            {"max_history_steps": 5},
            {"follow_gripper_zero_left": float("nan")},
            {"allow_client_control_context": "false"},
            {"port": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.config(**kwargs)

    def test_paths_and_unknown_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "engine.json"
            data = {
                "checkpoint_dir": "ckpt",
                "golden_path": "golden.npz",
                "norm_key": "x2_normal",
                "robot_id": "10070",
            }
            file.write_text(json.dumps(data))
            config = WallXEngineConfig.from_file(file)
            self.assertEqual(config.checkpoint_dir, str(Path(tmp) / "ckpt"))
            file.write_text(json.dumps(dict(data, typo=True)))
            with self.assertRaisesRegex(ValueError, "Unknown"):
                WallXEngineConfig.from_file(file)

    def test_device_is_portable_but_calibration_is_not(self):
        config = self.config()
        self.assertEqual(
            config.semantic_config(),
            replace(config, device="cuda:3", port=43820).semantic_config(),
        )
        self.assertNotEqual(
            config.semantic_config(),
            replace(config, follow_gripper_zero_left=0.1).semantic_config(),
        )
        self.assertEqual(config.environment()["ENABLE_GPU_RESIZE"], "false")
        self.assertEqual(config.environment()["SERVE_CONTROL_CONTEXT_FILE"], "")

    def test_numerical_drift_and_counts_fail(self):
        ref = self.outputs()
        actual = {k: v.copy() for k, v in ref.items()}
        self.assertTrue(all(v["passed"] for v in compare(ref, actual).values()))
        actual["predict_action"][0, 0, 0] = 0.01
        self.assertFalse(compare(ref, actual)["predict_action"]["passed"])
        actual["valid_rows"][0] = 30
        self.assertFalse(compare(ref, actual)["valid_rows"]["passed"])
        actual["predict_action"][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            compare(ref, actual)

    def test_asset_config_and_coverage_fail_before_loading_model(self):
        config = self.config()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.npz"
            metadata = {
                "schema": 1,
                "semantic_config": config.semantic_config(),
                "assets": {"model": "a"},
            }
            np.savez(path, metadata=json.dumps(metadata), requests="[]")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_baseline(path, config, {"model": "b"})
            with self.assertRaisesRegex(ValueError, "configuration"):
                load_baseline(
                    path, replace(config, num_inference_timesteps=5), {"model": "a"}
                )
            with self.assertRaisesRegex(ValueError, "coverage"):
                load_baseline(path, config, {"model": "a"})

    def test_engine_rejects_env_and_history_overrides(self):
        import os

        from wall_x.inference.cerebellum.engine import WallXEngine

        engine = WallXEngine.__new__(WallXEngine)
        engine.config = self.config()
        engine._environment = {"WALLX_TEST_CONFIG": "expected"}
        with mock.patch.dict(os.environ, {"WALLX_TEST_CONFIG": "expected"}):
            engine._validate({})
            for obs in (
                {"infer_mode": "ar"},
                {"rtc": {}},
                {"use_rtc": True},
                {"cerebellum": {"hist_follow": [1]}},
                {"cerebellum": {"hist_follow": [1] * 5, "hist_cmd": [1] * 5}},
            ):
                with self.assertRaises(ValueError):
                    engine._validate(obs)
        with self.assertRaises(RuntimeError):
            engine._validate({})


if __name__ == "__main__":
    unittest.main()
