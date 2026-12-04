"""Exercise the public Bash launcher without loading weights or opening sockets."""

import contextlib
import io
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from scripts.cerebellum_inference import run
from wall_x.inference.cerebellum.config import WallXEngineConfig


ROOT = Path(__file__).resolve().parents[1]


class RunServingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="wallx launcher ")
        self.addCleanup(self.tmp.cleanup)
        self.fake_python = Path(self.tmp.name) / "fake python"
        self.fake_python.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "print(json.dumps({'argv': sys.argv[1:], "
            "'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')}))\n"
        )
        self.fake_python.chmod(0o755)
        self.env = os.environ.copy()
        for key in (
            "ENGINE_CONFIG",
            "ENGINE_REPORT",
            "HOST",
            "PORT",
            "CUDA_ID",
            "CHECKPOINT_PATH",
            "TRAIN_CONFIG_PATH",
            "WALLX_ENV",
            "ACTION_HORIZON",
            "ROBOT_TYPE",
            "SERIALIZE_ACTIONS",
            "MAX_BATCH_SIZE",
            "DEFAULT_PROMPT",
            "DEBUG",
            "MODEL_DEVICE",
            "ROBOT_ACTION_INTERPOLATE_MULTIPLIER",
            "ROBOT_ACTION_END_RATIO",
        ):
            self.env.pop(key, None)
        self.env["PYTHON_BIN"] = str(self.fake_python)

    def invoke(self, *args, env=None):
        return subprocess.run(
            ["bash", str(ROOT / "scripts/run_serving.sh"), *args],
            cwd=self.tmp.name,
            env=self.env if env is None else env,
            capture_output=True,
            text=True,
        )

    def payload(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout.splitlines()[-1])

    def test_engine_keeps_config_defaults_and_paths_with_spaces(self):
        result = self.payload(self.invoke("--engine-config", "/models/my engine.json"))
        self.assertEqual(
            result["argv"],
            [
                "-m",
                "scripts.cerebellum_inference",
                "serve",
                "--config",
                "/models/my engine.json",
            ],
        )
        self.assertEqual(result["cuda"], "0")

    def test_engine_forwards_only_explicit_deployment_overrides(self):
        result = self.payload(
            self.invoke(
                "--port=43810",
                "--engine-config=/models/engine.json",
                "--host",
                "0.0.0.0",
                "--cuda-id",
                "1",
                "--report",
                "/tmp/check report.json",
            )
        )
        self.assertEqual(
            result["argv"],
            [
                "-m",
                "scripts.cerebellum_inference",
                "serve",
                "--config",
                "/models/engine.json",
                "--report",
                "/tmp/check report.json",
                "--host",
                "0.0.0.0",
                "--port",
                "43810",
            ],
        )
        self.assertEqual(result["cuda"], "1")

    def test_engine_environment_and_cli_precedence(self):
        env = dict(
            self.env,
            ENGINE_CONFIG="/models/env.json",
            ENGINE_REPORT="/tmp/report.json",
            HOST="127.0.0.1",
            PORT="43811",
            CUDA_ID="2",
            CHECKPOINT_PATH="/legacy/ignored",
        )
        result = self.payload(self.invoke("--port", "43812", env=env))
        self.assertIn("/models/env.json", result["argv"])
        self.assertEqual(
            result["argv"][-4:], ["--host", "127.0.0.1", "--port", "43812"]
        )
        self.assertNotIn("/legacy/ignored", result["argv"])
        self.assertEqual(result["cuda"], "2")

    def test_engine_rejects_mixed_model_arguments_in_either_order(self):
        for extra in (
            ["--train-config-path=/other.yml"],
            ["--action-horizon", "16"],
            ["--raw-actions"],
            ["--", "--model-config.norm-key", "other"],
        ):
            for before in (False, True):
                args = (
                    extra + ["--engine-config", "/engine.json"]
                    if before
                    else ["--engine-config", "/engine.json", *extra]
                )
                # Everything after -- is deliberately forwarded in legacy mode.
                if before and extra[0] == "--":
                    continue
                with self.subTest(args=args):
                    result = self.invoke(*args)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("cannot be combined", result.stderr)
                    self.assertNotIn('"argv"', result.stdout)

    def test_dry_run_does_not_execute_python(self):
        result = self.invoke("--engine-config", "/not-present.json", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("scripts.cerebellum_inference", result.stdout)
        self.assertNotIn('"argv"', result.stdout)

    def test_legacy_launch_and_extra_arguments_are_preserved(self):
        result = self.payload(
            self.invoke(
                "--checkpoint-path",
                "/models/old model",
                "--serialize-actions",
                "--host",
                "0.0.0.0",
                "--port",
                "43812",
                "--cuda-id",
                "3",
                "--",
                "--model-config.norm-key",
                "ex_normal",
            )
        )
        argv = result["argv"]
        self.assertEqual(
            argv[:2], ["-m", "wall_x._vendor.harrix.serving.launch_serving"]
        )
        self.assertIn("--serialize-actions", argv)
        self.assertEqual(
            argv[argv.index("--model-config.checkpoint-path") + 1], "/models/old model"
        )
        self.assertEqual(argv[-2:], ["--model-config.norm-key", "ex_normal"])
        self.assertEqual(result["cuda"], "3")

    def test_report_requires_engine_mode_and_legacy_requires_checkpoint(self):
        for args, error in [
            (
                ["--report", "/tmp/report.json", "--checkpoint-path", "/old"],
                "--report requires a checkpoint deployment/engine.json",
            ),
            ([], "--checkpoint-path is required"),
        ]:
            result = self.invoke(*args)
            self.assertEqual(result.returncode, 2)
            self.assertIn(error, result.stderr)

    def test_actual_engine_refuses_missing_golden_before_loading(self):
        config = Path(self.tmp.name) / "missing-golden.json"
        config.write_text(
            json.dumps(
                {
                    "checkpoint_dir": "missing-checkpoint",
                    "golden_path": "missing.npz",
                    "norm_key": "x2_normal",
                    "robot_id": "10070",
                }
            )
        )
        report = Path(self.tmp.name) / "failure-report.json"
        result = self.invoke(
            "--engine-config",
            str(config),
            "--report",
            str(report),
            env=dict(self.env, PYTHON_BIN=sys.executable),
        )
        self.assertNotEqual(result.returncode, 0)
        failure = json.loads(report.read_text())
        self.assertEqual(failure["error_type"], "FileNotFoundError")
        self.assertIn("missing.npz", failure["error"])
        self.assertNotIn("Hashing checkpoint", result.stdout)

    def make_checkpoint(self, name="checkpoint", dual=True):
        root = Path(self.tmp.name) / name
        root.mkdir()
        (root / "config.json").write_text(
            json.dumps({"vla_config": {"cerebellum": {"enabled": dual}}})
        )
        deployment = root / "deployment"
        deployment.mkdir()
        (deployment / "engine.json").write_text(
            json.dumps(
                {
                    "checkpoint_dir": "..",
                    "golden_path": "golden_selfcheck.npz",
                    "norm_key": "x2_normal",
                    "robot_id": "10070",
                    "compile_mode": "cuda_graph",
                }
            )
        )
        return root

    def test_checkpoint_auto_routes_directory_file_symlink_and_environment(self):
        root = self.make_checkpoint()
        weight = root / "model.safetensors"
        weight.touch()
        alias = Path(self.tmp.name) / "checkpoint link"
        alias.symlink_to(root, target_is_directory=True)
        for selected in (root, weight, alias):
            result = self.invoke(
                "--checkpoint-path",
                str(selected),
                "--serialize-actions",
                "--dry-run",
                env=dict(self.env, PYTHON_BIN=sys.executable),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("scripts.cerebellum_inference", result.stdout)
            self.assertIn("deployment/engine.json", result.stdout)
            self.assertNotIn("harrix.serving.launch_serving", result.stdout)
        result = self.invoke(
            "--dry-run",
            env=dict(self.env, PYTHON_BIN=sys.executable, CHECKPOINT_PATH=str(root)),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("scripts.cerebellum_inference", result.stdout)

    def test_missing_deployment_fails_closed_only_for_dualhead(self):
        for dual in (False, True):
            root = self.make_checkpoint(str(dual), dual=dual)
            (root / "deployment/engine.json").unlink()
            result = self.invoke(
                "--checkpoint-path",
                str(root),
                "--dry-run",
                env=dict(self.env, PYTHON_BIN=sys.executable),
            )
            if dual:
                self.assertEqual(result.returncode, 2)
                self.assertIn("Dual-head checkpoint requires", result.stderr)
                self.assertNotIn("launch_serving", result.stdout)
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("harrix.serving.launch_serving", result.stdout)

    def test_auto_engine_preserves_missing_golden_gate(self):
        root = self.make_checkpoint()
        report = Path(self.tmp.name) / "auto-report.json"
        result = self.invoke(
            "--checkpoint-path",
            str(root),
            "--report",
            str(report),
            env=dict(self.env, PYTHON_BIN=sys.executable),
        )
        self.assertNotEqual(result.returncode, 0)
        failure = json.loads(report.read_text())
        self.assertEqual(failure["error_type"], "FileNotFoundError")
        self.assertIn("golden_selfcheck.npz", failure["error"])
        self.assertNotIn("Hashing checkpoint", result.stdout)

    def test_explicit_config_override_and_checkpoint_matching(self):
        root = self.make_checkpoint()
        override = Path(self.tmp.name) / "override.json"
        override.write_text(
            (root / "deployment/engine.json")
            .read_text()
            .replace('".."', json.dumps(str(root)))
        )
        result = self.payload(
            self.invoke(
                "--checkpoint-path",
                str(root),
                "--engine-config",
                str(override),
                "--serialize-actions",
            )
        )
        self.assertIn(str(override), result["argv"])
        self.assertIn("--checkpoint-path", result["argv"])
        args = SimpleNamespace(
            command="show-config",
            config=str(override),
            checkpoint_path=str(root),
            host=None,
            port=None,
            report=None,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            run(args)
        args.checkpoint_path = str(Path(self.tmp.name) / "different")
        with self.assertRaisesRegex(ValueError, "does not match"):
            run(args)

    def test_relative_deployment_survives_copy_and_bad_config_never_falls_back(self):
        root = self.make_checkpoint()
        copied = Path(self.tmp.name) / "copied"
        shutil.copytree(root, copied)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            run(
                SimpleNamespace(
                    command="show-config",
                    config=str(copied / "deployment/engine.json"),
                    checkpoint_path=str(copied),
                    host=None,
                    port=None,
                    report=None,
                )
            )
        config = json.loads(output.getvalue())
        self.assertEqual(config["checkpoint_dir"], str(copied))
        self.assertEqual(
            config["golden_path"], str(copied / "deployment/golden_selfcheck.npz")
        )
        self.assertEqual(config["compile_mode"], "cuda_graph")
        (copied / "deployment/engine.json").write_text("{invalid json")
        report = Path(self.tmp.name) / "invalid-report.json"
        result = self.invoke(
            "--checkpoint-path",
            str(copied),
            "--report",
            str(report),
            env=dict(self.env, PYTHON_BIN=sys.executable),
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(
            json.loads(report.read_text())["error_type"], "JSONDecodeError"
        )
        self.assertNotIn("harrix.serving.launch_serving", result.stdout)

    def test_python_address_overrides_preserve_model_and_asset_configuration(self):
        path = Path(self.tmp.name) / "engine.json"
        path.write_text(
            json.dumps(
                {
                    "checkpoint_dir": "checkpoint",
                    "golden_path": "golden.npz",
                    "norm_key": "x2_normal",
                    "robot_id": "10070",
                    "compile_mode": "cuda_graph",
                    "host": "127.0.0.1",
                    "port": 43806,
                }
            )
        )
        original = WallXEngineConfig.from_file(path)
        for host, port in [(None, None), ("0.0.0.0", 43810)]:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                run(
                    SimpleNamespace(
                        command="show-config",
                        config=str(path),
                        report=None,
                        host=host,
                        port=port,
                    )
                )
            effective = WallXEngineConfig(**json.loads(output.getvalue()))
            self.assertEqual(effective.semantic_config(), original.semantic_config())
            self.assertEqual(effective.checkpoint_dir, original.checkpoint_dir)
            self.assertEqual(effective.golden_path, original.golden_path)
            self.assertEqual(effective.compile_mode, "cuda_graph")
            self.assertEqual(effective.host, host or original.host)
            self.assertEqual(effective.port, port or original.port)
        with self.assertRaisesRegex(ValueError, "port"):
            run(
                SimpleNamespace(
                    command="show-config",
                    config=str(path),
                    host=None,
                    port=70000,
                    report=None,
                )
            )


if __name__ == "__main__":
    unittest.main()
