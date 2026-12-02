"""Export a relocatable model directory without editing its numerical baseline."""

import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from .config import WallXEngineConfig
from .selfcheck import asset_fingerprint, load_baseline, sha256


def export_bundle(config, destination, *, sdk_wheel=None):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    if not config.golden_path:
        raise ValueError("Export requires an existing golden baseline")
    assets = asset_fingerprint(config)
    load_baseline(config.golden_path, config, assets)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=destination.name + ".partial-", dir=destination.parent)
    )
    try:
        source = Path(config.checkpoint_dir)
        for name in assets:
            if name.startswith("@"):
                continue
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target, follow_symlinks=True)
        # Optional informational step; optimizer and training state are excluded.
        if (source / "global_step.pth").is_file():
            shutil.copyfile(source / "global_step.pth", staging / "global_step.pth")
        shutil.copyfile(config.golden_path, staging / "golden_selfcheck.npz")
        deployment = staging / "deployment"
        deployment.mkdir()
        data = asdict(config)
        data.update(checkpoint_dir="..", golden_path="../golden_selfcheck.npz")
        if config.control_context_file:
            shutil.copyfile(
                config.control_context_file, deployment / "control_context.json"
            )
            data["control_context_file"] = "control_context.json"
        (deployment / "engine.json").write_text(json.dumps(data, indent=2) + "\n")
        if sdk_wheel:
            wheel = Path(sdk_wheel).resolve(strict=True)
            if wheel.suffix != ".whl":
                raise ValueError("sdk_wheel must be a wheel")
            shutil.copyfile(wheel, deployment / wheel.name)
        copied = WallXEngineConfig.from_file(deployment / "engine.json")
        if asset_fingerprint(copied) != assets:
            raise ValueError("Exported asset bytes differ from the validated source")
        if sha256(staging / "golden_selfcheck.npz") != sha256(config.golden_path):
            raise ValueError("Golden changed while exporting")
        (deployment / "README.md").write_text(
            "# Wall-X dual-head inference bundle\n\n"
            "This directory includes model weights, processor, normalizers, calibration "
            "assets and an unchanged numerical golden. Copy the entire directory.\n\n"
            "Install the bundled wheel in a compatible CUDA/PyTorch environment; "
            "Python dependencies and the NVIDIA driver are not embedded.\n\n"
            "Validated: Python 3.10; PyTorch 2.10.0+cu128; torchvision 0.25.0+cu128; "
            "FLA 0.5.2; causal-conv1d 1.6.2.post1; flash-attn 2.8.3. "
            "Install PyTorch first. CUDA packages may need a matching wheel or toolkit.\n\n"
            "```sh\npip install deployment/wallx_infer-*.whl\npip install --no-build-isolation causal-conv1d==1.6.2.post1 flash-attn==2.8.3\n"
            "wallx-infer selfcheck . --report deployment/selfcheck-result.json\n"
            "wallx-infer serve . --host 0.0.0.0 --port 43806\n```\n\n"
            "Both entry points validate assets and L=0/2/4 numerical outputs first. "
            "No robot motion is executed. The golden is a port regression baseline, "
            "not independent original-implementation parity or a task-success test.\n"
        )
        files = {
            str(p.relative_to(staging)): sha256(p)
            for p in sorted(staging.rglob("*"))
            if p.is_file()
        }
        manifest = {"schema": 1, "files": files, "symlinks": False}
        (deployment / "bundle_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        staging.rename(destination)
        return {
            "path": str(destination),
            "files": len(files),
            "golden_sha256": files["golden_selfcheck.npz"],
        }
    except Exception:
        # Only remove the private staging directory created by this invocation.
        shutil.rmtree(staging)
        raise


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--sdk-wheel")
    args = parser.parse_args()
    print(
        json.dumps(
            export_bundle(
                WallXEngineConfig.from_file(args.config),
                args.destination,
                sdk_wheel=args.sdk_wheel,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
