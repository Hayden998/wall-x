"""Resolve portable checkpoint assets without importing a training dataset."""

import copy
import hashlib
import json
from pathlib import Path


def load_assets(checkpoint_path, effective):
    root = Path(checkpoint_path).resolve()
    manifest_path = root / "PARITY_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    def relocate(value):
        if isinstance(value, dict):
            return {k: relocate(v) for k, v in value.items()}
        if isinstance(value, list):
            return [relocate(v) for v in value]
        if isinstance(value, str) and "/serving_assets/" in value:
            candidate = root / "serving_assets" / value.rsplit("/", 1)[-1]
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Missing checkpoint serving asset: {candidate}"
                )
            return str(candidate)
        return value

    ds = relocate(copy.deepcopy(effective.get("dataset", effective)))
    for key in ("cb_stats", "cb_propri", "master_stats"):
        saved = manifest.get(key + "_path")
        expected = manifest.get(key + "_sha256")
        if saved and expected:
            path = root / "serving_assets" / Path(saved).name
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Checkpoint asset checksum mismatch: {path}")
    return ds, manifest
