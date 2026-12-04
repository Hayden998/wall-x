"""Find checkpoint-owned deployment settings without importing the model runtime."""

import argparse
import json
from pathlib import Path


def checkpoint_root(path):
    path = Path(path).resolve()
    return path.parent if path.is_file() else path


def resolve_engine_config(checkpoint):
    root = checkpoint_root(checkpoint)
    deployment = root / "deployment" / "engine.json"
    if deployment.exists() or deployment.is_symlink():
        if not deployment.is_file():
            raise ValueError(f"Deployment config is not a readable file: {deployment}")
        return deployment
    model_config = root / "config.json"
    if model_config.is_file():
        data = json.loads(model_config.read_text())
        vla = (
            data.get("vla_config")
            or data.get("text_config", {}).get("vla_config")
            or {}
        )
        if (vla.get("cerebellum") or {}).get("enabled"):
            raise ValueError(
                f"Dual-head checkpoint requires {deployment} and its reviewed golden; "
                "use --engine-config to select an explicit deployment config."
            )
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", required=True)
    args = parser.parse_args()
    try:
        result = resolve_engine_config(args.checkpoint_path)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    if result is not None:
        print(result)


if __name__ == "__main__":
    main()
