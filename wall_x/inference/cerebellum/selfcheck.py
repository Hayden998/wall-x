"""Portable fixed-input numerical regression; never auto-refresh a baseline."""

import hashlib
import importlib.metadata
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np

SCHEMA = 1
ATOL = 1e-5
RTOL = 1e-4
OUTPUT_KEYS = {
    "predict_action",
    "predict_action_norm",
    "valid_rows",
    "follow1_pos",
    "follow2_pos",
    "model_valid_rows",
    "action_horizon",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def asset_fingerprint(config):
    root = Path(config.checkpoint_dir)
    required = [
        "config.json",
        "config.yml",
        "model.safetensors",
        "normalizer_action.pth",
        "normalizer_propri.pth",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    for name in required:
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    paths = {root / name for name in required}
    for pattern in ("*.json", "*.jinja", "*.yml", "serving_assets/**/*"):
        paths.update(p for p in root.glob(pattern) if p.is_file())
    result = {str(p.relative_to(root)): sha256(p) for p in sorted(paths)}
    if config.control_context_file:
        result["@control_context"] = sha256(config.control_context_file)
    return result


def runtime_metadata(engine):
    import torch

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(engine.config.device),
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("transformers", "numpy", "safetensors")
        },
        "checkpoint_audit": engine.policy.model_wrapper.checkpoint_load_report,
        "acceleration": engine.acceleration.diagnostics()
        if engine.acceleration
        else {"mode": "off"},
    }


def fixed_requests(config):
    """Synthetic public fixtures; no training data or robot connection required."""
    from wall_x.serving.cerebellum_client import desktop_row26, encode_views

    rng = np.random.default_rng(20261201)
    state = {
        "follow1_pos": [0.3, 0.15, 0.2, 0.08, -0.04, 0.12, 0.5],
        "follow2_pos": [0.3, -0.15, 0.2, -0.06, 0.03, -0.1, 0.45],
        "head_pos": [0.0, -1.0],
        "lift": [0.4],
        "velocity_decomposed_odom": [0, 0, 0],
    }
    views = encode_views(
        {
            key: rng.integers(0, 256, (448, 448, 3), dtype=np.uint8)
            for key in ("camera_front", "camera_left", "camera_right")
        }
    )
    noise = rng.standard_normal((1, 32, 26)).astype(np.float32).tolist()
    cases = []
    for length in (0, 2, 4):
        if length > config.max_history_steps:
            continue
        history = {"init_noise": noise, "ctrl_id": 0}
        if length:
            follow = np.repeat(desktop_row26(state)[None], length, axis=0)
            follow[:, 0] -= np.linspace(0.04, 0.01, length)
            command = follow.copy()
            command[:, 0] += 0.005
            history.update(hist_follow=follow.tolist(), hist_cmd=command.tolist())
        if config.allow_client_control_context:
            history["control_context"] = {
                "left": [
                    0.0,
                    None,
                    -0.6744907594765949,
                    None,
                    None,
                    0.26925778821420965,
                    None,
                ],
                "right": [
                    0.0,
                    None,
                    -0.6744907594765949,
                    None,
                    None,
                    0.21809880845350982,
                    None,
                ],
            }
        cases.append(
            {
                "state": state,
                "views": views,
                "instruction": "Put the spoon into the bowl.",
                "cerebellum": history,
            }
        )
    return cases


def compare(expected, actual):
    if set(expected) != OUTPUT_KEYS or set(actual) != OUTPUT_KEYS:
        raise ValueError("Unexpected numerical output fields")
    report = {}
    for key in sorted(expected):
        ref, value = np.asarray(expected[key]), np.asarray(actual[key])
        if (
            ref.shape != value.shape
            or not np.isfinite(ref).all()
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"{key}: incompatible shape or non-finite output")
        exact = key in ("valid_rows", "model_valid_rows", "action_horizon")
        ok = (
            np.array_equal(ref, value)
            if exact
            else np.allclose(value, ref, atol=ATOL, rtol=RTOL)
        )
        diff = np.abs(value.astype(np.float64) - ref.astype(np.float64))
        report[key] = {
            "passed": bool(ok),
            "max_abs_error": float(diff.max()),
            "mean_abs_error": float(diff.mean()),
        }
    return report


def load_baseline(path, config, assets):
    with np.load(path, allow_pickle=False) as bundle:
        metadata = json.loads(str(bundle["metadata"]))
        if metadata["schema"] != SCHEMA:
            raise ValueError("Unsupported golden schema")
        reference_config = dict(metadata["semantic_config"])
        reference_config.pop("compile_mode", None)
        reference_config.pop("max_graph_buckets", None)
        if reference_config != config.semantic_config():
            raise ValueError(
                "Golden engine configuration mismatch; use the original configuration"
            )
        if metadata["assets"] != assets:
            raise ValueError("Golden checkpoint/calibration fingerprint mismatch")
        requests = json.loads(str(bundle["requests"]))
        lengths = [len(req["cerebellum"].get("hist_follow", [])) for req in requests]
        if lengths != [n for n in (0, 2, 4) if n <= config.max_history_steps]:
            raise ValueError("Incomplete golden history coverage")
        expected_keys = {
            f"case{i}.{k}" for i in range(len(requests)) for k in OUTPUT_KEYS
        }
        if set(bundle.files) != expected_keys | {"metadata", "requests"}:
            raise ValueError("Incomplete or unexpected golden arrays")
        expected = [
            {k: bundle[f"case{i}.{k}"].copy() for k in OUTPUT_KEYS}
            for i in range(len(requests))
        ]
    return metadata, requests, expected


def record_baseline(engine, path, assets):
    if Path(path).exists():
        raise FileExistsError(
            "Golden already exists; recording never overwrites a baseline"
        )
    requests = fixed_requests(engine.config)
    arrays = {}
    for i, request in enumerate(requests):
        output = engine.numerical_outputs(request)
        compare(output, output)  # Shape/finiteness contract, NOT a regression pass.
        arrays.update({f"case{i}.{k}": v for k, v in output.items()})
    metadata = {
        "schema": SCHEMA,
        "provenance": "current_port_regression_baseline",
        "independent_reference_parity": False,
        "synthetic_inputs": True,
        "semantic_config": engine.config.semantic_config(),
        "assets": assets,
        "runtime": runtime_metadata(engine),
        "atol": ATOL,
        "rtol": RTOL,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("xb") as stream:
        np.savez_compressed(
            stream,
            metadata=json.dumps(metadata, sort_keys=True),
            requests=json.dumps(requests, sort_keys=True),
            **arrays,
        )
    return {
        "status": "baseline_recorded",
        "golden_sha256": sha256(path),
        "metadata": metadata,
    }


def check_baseline(engine, baseline, path):
    metadata, requests, expected = baseline
    cases = []
    for request, ref in zip(requests, expected):
        actual = engine.numerical_outputs(request)
        cases.append(
            {
                "history_length": len(request["cerebellum"].get("hist_follow", [])),
                "outputs": compare(ref, actual),
            }
        )
    # Exercise already-captured buckets in a different order before admission.
    # A first capture can pass even when a replay holds a stale buffer pointer.
    replay_cases = []
    if engine.config.compile_mode == "cuda_graph":
        for index in (0, *reversed(range(len(requests))), 0):
            actual = engine.numerical_outputs(requests[index])
            replay_cases.append(
                {
                    "history_length": len(
                        requests[index]["cerebellum"].get("hist_follow", [])
                    ),
                    "outputs": compare(expected[index], actual),
                }
            )
    passed = all(
        v["passed"] for c in cases + replay_cases for v in c["outputs"].values()
    )
    return {
        "status": "passed" if passed else "failed",
        "cases": cases,
        "replay_cases": replay_cases,
        "atol": ATOL,
        "rtol": RTOL,
        "golden_sha256": sha256(path),
        "baseline_provenance": metadata["provenance"],
        "runtime": runtime_metadata(engine),
        "effective_config": asdict(engine.config),
    }
