"""Optional robot-specific follow-gripper zero calibration.

State grippers are corrected as max(raw - zero, 0). The Cerebellum policy
applies the same correction to explicit follow history; master commands are
unchanged. Values are in raw gripper units.

SERVE_FOLLOW_GRIPPER_ZERO_LEFT / RIGHT select startup offsets (unset side = 0).
SERVE_FOLLOW_GRIPPER_ZERO_CLIENT=1 permits request overrides through
obs["follow_gripper_zero"] = {"left": value, "right": value}.
Request overrides take precedence over startup offsets and are rejected unless
explicitly enabled.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

ENV_LEFT = "SERVE_FOLLOW_GRIPPER_ZERO_LEFT"
ENV_RIGHT = "SERVE_FOLLOW_GRIPPER_ZERO_RIGHT"
ENV_CLIENT = "SERVE_FOLLOW_GRIPPER_ZERO_CLIENT"
REQUEST_KEY = "follow_gripper_zero"
MAX_ABS_ZERO = (
    0.2  # deployment rule: a closed reading off by more than this is a hardware problem
)
ARMS = (("left", "follow1_pos"), ("right", "follow2_pos"))
GRIPPER_INDEX = 6  # [x, y, z, roll, pitch, yaw, gripper]


class GripperZeroError(ValueError):
    code = "gripper_zero_invalid"


@dataclass(frozen=True)
class GripperZero:
    left: float
    right: float
    source: str  # "env" | "request"

    def value(self, side: str) -> float:
        return self.left if side == "left" else self.right


def _parse(value: Any, name: str) -> float:
    try:
        z = float(value)
    except (TypeError, ValueError) as e:
        raise GripperZeroError(f"{name} must be a number, got {value!r}") from e
    if not np.isfinite(z) or abs(z) > MAX_ABS_ZERO:
        raise GripperZeroError(f"{name}={z} outside [-{MAX_ABS_ZERO}, {MAX_ABS_ZERO}]")
    return z


def from_env() -> GripperZero | None:
    left, right = os.environ.get(ENV_LEFT), os.environ.get(ENV_RIGHT)
    if left is None and right is None:
        return None
    return GripperZero(
        _parse(left or 0.0, ENV_LEFT), _parse(right or 0.0, ENV_RIGHT), "env"
    )


def client_override_enabled() -> bool:
    return os.environ.get(ENV_CLIENT, "0") == "1"


def enabled() -> bool:
    return from_env() is not None or client_override_enabled()


def resolve(obs: dict[str, Any]) -> GripperZero | None:
    """The zero of this request (None = no correction)."""
    req = obs.get(REQUEST_KEY) if isinstance(obs, dict) else None
    if req is None:
        return from_env()
    if not client_override_enabled():
        raise GripperZeroError(
            f"obs['{REQUEST_KEY}'] sent but the server does not accept it "
            f"({ENV_CLIENT} is not 1)"
        )
    if not isinstance(req, dict) or "left" not in req or "right" not in req:
        raise GripperZeroError(
            f"obs['{REQUEST_KEY}'] must be {{'left': z, 'right': z}}"
        )
    return GripperZero(
        _parse(req["left"], f"{REQUEST_KEY}.left"),
        _parse(req["right"], f"{REQUEST_KEY}.right"),
        "request",
    )


def _correct_row(
    row: dict[str, Any], z: GripperZero, where: str
) -> tuple[dict[str, Any], dict[str, list]]:
    out = dict(row)
    raw, cor = [], []
    for side, key in ARMS:
        if out.get(key) is None:
            raise GripperZeroError(f"{where} has no {key}")
        v = np.array(out[key], dtype=np.float64).reshape(-1)
        if v.size <= GRIPPER_INDEX or not np.isfinite(v[GRIPPER_INDEX]):
            raise GripperZeroError(f"{where}['{key}'] has no finite gripper value")
        raw.append(float(v[GRIPPER_INDEX]))
        v[GRIPPER_INDEX] = max(v[GRIPPER_INDEX] - z.value(side), 0.0)
        cor.append(float(v[GRIPPER_INDEX]))
        out[key] = v
    return out, {"raw": raw, "corrected": cor}


def correct_obs(
    obs: dict[str, Any], z: GripperZero
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A corrected shallow copy of the request (the client's dicts are never mutated: the recorder writes them)."""
    out = dict(obs)
    out.pop(REQUEST_KEY, None)
    out["state"], st = _correct_row(obs["state"], z, "obs['state']")
    info = {
        "left": z.left,
        "right": z.right,
        "source": z.source,
        "state_raw": st["raw"],
        "state_corrected": st["corrected"],
        "history_rows": 0,
        "output_restored": False,
    }
    cb = obs.get("cb")
    if isinstance(cb, dict) and cb.get("hist_follow") is not None:
        rows = list(cb["hist_follow"])
        new_cb = dict(cb)
        new_cb["hist_follow"] = [
            _correct_row(r, z, f"obs['cb']['hist_follow'][{i}]")[0]
            if isinstance(r, dict)
            else r
            for i, r in enumerate(rows)
        ]
        out["cb"] = new_cb
        info["history_rows"] = len(rows)
    return out, info


def restore_follow_output(
    serialized: dict[str, Any], z: GripperZero, info: dict[str, Any]
) -> None:
    """Task A: the emitted follow targets go back to the robot's raw gripper reading (add the zero)."""
    for side, key in ARMS:
        if key not in serialized:
            raise GripperZeroError(f"Task A output has no {key}")
        a = np.array(serialized[key], dtype=np.float64)
        if a.ndim != 2 or a.shape[1] <= GRIPPER_INDEX:
            raise GripperZeroError(
                f"Task A output {key} has shape {a.shape}, expected [T, 7]"
            )
        a[:, GRIPPER_INDEX] += z.value(side)
        serialized[key] = a.tolist()
    info["output_restored"] = True
