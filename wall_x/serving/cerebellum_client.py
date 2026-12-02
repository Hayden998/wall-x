"""Synchronous-flow desktop client with explicit acknowledged control history.

This module only talks to a policy WebSocket. It has no robot-controller
transport and never executes a returned trajectory.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import inspect
from collections import deque
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import numpy as np

CAMERAS = ("camera_front", "camera_left", "camera_right")


def _arm(value: Any) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (7,) or not np.isfinite(result).all():
        raise ValueError(
            "Each arm must be finite pos3 + Euler roll/pitch/yaw3 + gripper1"
        )
    return result


def desktop_row26(state: dict) -> np.ndarray:
    """Convert absolute controller poses to model history coordinates only.

    Follow grippers remain uncorrected. Calibration belongs to the server.
    This is a desktop contract: the six mobile/head channels are masked there.
    """
    from wall_x.inference.cerebellum.data.se3 import R_to_row6d, euler_zyx_to_R

    row = np.zeros(26, dtype=np.float64)
    for side, offset in (("follow1_pos", 0), ("follow2_pos", 10)):
        arm = _arm(state[side])
        row[offset : offset + 3] = arm[:3]
        row[offset + 3 : offset + 9] = R_to_row6d(euler_zyx_to_R(arm[3:6]))
        row[offset + 9] = arm[6]
    return row


class ControlHistory:
    """Paired measured state / acknowledged command at each controller tick.

    Timestamps share the observation clock. A gap starts a new contiguous
    segment. Incomplete, stale, or future history is never padded or repeated.
    """

    def __init__(self, length: int = 4, sample_period_s: float = 0.05):
        if length not in (0, 2, 4):
            raise ValueError("History length must be 0, 2, or 4")
        if not np.isfinite(sample_period_s) or sample_period_s <= 0:
            raise ValueError("sample_period_s must be positive")
        self.length = length
        self.period = float(sample_period_s)
        self._rows: deque = deque(maxlen=max(length, 1))

    def reset(self) -> None:
        self._rows.clear()

    def record(
        self, timestamp: float, state: dict, command: dict, *, acknowledged: bool
    ) -> None:
        if not acknowledged:
            return
        if not np.isfinite(timestamp):
            raise ValueError("Control timestamp must be finite")
        follow, master = desktop_row26(state), desktop_row26(command)
        if self._rows:
            dt = timestamp - self._rows[-1][0]
            if dt <= 0:
                self.reset()
                raise ValueError(
                    "Control ticks must arrive in strictly increasing order"
                )
            if not 0.5 * self.period <= dt <= 1.5 * self.period:
                self.reset()
        self._rows.append((float(timestamp), follow, master))

    def snapshot(self, timestamp: float) -> dict:
        if not np.isfinite(timestamp):
            raise ValueError("Observation timestamp must be finite")
        if not self.length:
            return {}
        past = [row for row in self._rows if row[0] < timestamp]
        if len(past) < self.length:
            return {}
        selected = past[-self.length :]
        age = timestamp - selected[-1][0]
        if not 0.5 * self.period <= age <= 1.5 * self.period:
            return {}
        return {
            "hist_follow": np.stack([row[1] for row in selected]),
            "hist_cmd": np.stack([row[2] for row in selected]),
        }


def serialized_contract(config: Any, serialized: dict, valid_rows: int) -> dict:
    """Describe existing serializer output; do not alter or reserialize actions."""
    joint = bool(config.robot_use_joint_angle_control)
    key = "follow1_joints" if joint else "follow1_pos"
    rows = len(serialized[key])
    has_anchor = config.robot_type in ("desktop", "turtle")
    original_rows = valid_rows + int(has_anchor)
    start = int(config.robot_action_start_ratio * original_rows)
    return {
        "version": 1,
        "robot_type": config.robot_type,
        "representation": "joint" if joint else "absolute_euler_zyx",
        "serialized_rows": rows,
        "state_anchor_rows": int(has_anchor and start == 0 and rows > 0),
        "model_valid_rows": int(valid_rows),
    }


@dataclass(frozen=True)
class DesktopTrajectory:
    """Validated controller-format response, including its explicit anchor."""

    left: np.ndarray
    right: np.ndarray
    anchor_rows: int
    model_valid_rows: int
    response: dict

    @classmethod
    def from_response(cls, response: dict) -> DesktopTrajectory:
        contract = response.get("cerebellum_protocol", {})
        if (
            contract.get("version") != 1
            or contract.get("robot_type") != "desktop"
            or contract.get("representation") != "absolute_euler_zyx"
        ):
            raise ValueError(
                "A version-1 serialized Cerebellum desktop server is required"
            )
        left = np.asarray(response.get("follow1_pos"), dtype=np.float64)
        right = np.asarray(response.get("follow2_pos"), dtype=np.float64)
        rows = contract.get("serialized_rows")
        anchor = contract.get("state_anchor_rows")
        valid = contract.get("model_valid_rows")
        if (
            left.ndim != 2
            or left.shape[1] != 7
            or right.shape != left.shape
            or len(left) != rows
            or anchor not in (0, 1)
            or not isinstance(valid, int)
            or valid <= 0
            or not 0 < len(left) - anchor <= valid
            or response.get("model_valid_rows") != valid
            or not np.isfinite(left).all()
            or not np.isfinite(right).all()
        ):
            raise ValueError("Invalid serialized arms, anchor, or valid-row metadata")
        return cls(left.copy(), right.copy(), anchor, valid, response)

    def command_at(self, index: int) -> dict:
        """One future command, unchanged from the existing server serializer."""
        if not 0 <= index < len(self.left) - self.anchor_rows:
            raise IndexError("Future command index outside returned trajectory")
        row = index + self.anchor_rows
        return {
            "follow1_pos": self.left[row].tolist(),
            "follow2_pos": self.right[row].tolist(),
        }


def encode_views(views: dict) -> dict:
    import cv2

    encoded = {}
    for name in CAMERAS:
        rgb = np.asarray(views[name])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"{name} must be RGB uint8 [H,W,3]")
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError(f"Could not encode {name}")
        encoded[name] = base64.b64encode(data).decode("ascii")
    return encoded


class CerebellumDesktopClient:
    """One in-flight request; no automatic retry of ambiguous inference calls.

    Call connect before accumulating feedback. After timeout/disconnect the
    socket and cache are discarded; reconnect explicitly starts cold. Call
    record_control_tick only after a controller acknowledgement (or a recorded
    acknowledgement in replay). Receiving a prediction never updates history.
    """

    def __init__(
        self,
        uri: str,
        *,
        history_length: int = 4,
        sample_period_s: float = 0.05,
        ctrl_id: int = 0,
        control_context: dict | None = None,
        timeout_s: float = 120,
    ):
        if ctrl_id not in (0, 1, 2) or not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Invalid controller ID or timeout")
        self.uri, self.timeout_s = uri, timeout_s
        self.history = ControlHistory(history_length, sample_period_s)
        self.ctrl_id, self.control_context = ctrl_id, copy.deepcopy(control_context)
        self._ws = None
        self._lock = asyncio.Lock()
        self.metadata: dict = {}
        self.reset()

    def reset(self) -> None:
        self.history.reset()
        self.session_id = uuid4().hex
        self._last_observation = None
        self._instruction = None
        self.last_request_history_length = 0

    async def connect(self) -> None:
        import msgpack
        import msgpack_numpy
        import websockets

        if self._ws is not None:
            return
        self.reset()
        options = {"max_size": None, "ping_interval": None, "close_timeout": 5}
        if "proxy" in inspect.signature(websockets.connect).parameters:
            options["proxy"] = None
        try:
            self._ws = await asyncio.wait_for(
                websockets.connect(self.uri, **options), self.timeout_s
            )
            raw = await asyncio.wait_for(self._ws.recv(), self.timeout_s)
            self.metadata = msgpack.unpackb(
                raw, raw=False, object_hook=msgpack_numpy.decode
            )
            if not isinstance(self.metadata, dict):
                raise TypeError("Policy handshake must be a mapping")
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        self.reset()
        if ws is not None:
            await ws.close()

    def record_control_tick(
        self, timestamp: float, state: dict, command: dict, *, acknowledged: bool
    ) -> None:
        self.history.record(timestamp, state, command, acknowledged=acknowledged)

    async def infer(
        self,
        *,
        timestamp: float,
        state: dict,
        views: dict,
        instruction: str,
        init_noise: np.ndarray | None = None,
    ) -> DesktopTrajectory:
        import msgpack
        import msgpack_numpy

        async with self._lock:
            if self._ws is None:
                raise RuntimeError(
                    "Call connect() before inference or after a transport failure"
                )
            desktop_row26(state)
            if not np.isfinite(timestamp):
                raise ValueError("Observation timestamp must be finite")
            if self._instruction is not None and instruction != self._instruction:
                self.reset()
            if (
                self._last_observation is not None
                and timestamp <= self._last_observation
            ):
                raise ValueError(
                    "Observation timestamps must increase; reset at episode boundaries"
                )
            self._instruction = instruction
            cb = {"ctrl_id": self.ctrl_id, **self.history.snapshot(timestamp)}
            if self.control_context is not None:
                cb["control_context"] = copy.deepcopy(self.control_context)
            if init_noise is not None:
                cb["init_noise"] = np.asarray(init_noise, dtype=np.float32).copy()
            payload = {
                "state": copy.deepcopy(state),
                "views": encode_views(views),
                "instruction": instruction,
                "cerebellum": cb,
            }
            session = self.session_id
            self.last_request_history_length = len(cb.get("hist_follow", []))
            try:
                packed = msgpack.packb(
                    payload, use_bin_type=True, default=msgpack_numpy.encode
                )

                async def exchange():
                    await self._ws.send(packed)
                    return await self._ws.recv()

                raw = await asyncio.wait_for(exchange(), self.timeout_s)
                if isinstance(raw, str):
                    raise RuntimeError(f"Policy returned an error: {raw[:500]}")  # noqa: TRY004 - server error text
                response = msgpack.unpackb(
                    raw, raw=False, object_hook=msgpack_numpy.decode
                )
                if self.session_id != session:
                    raise RuntimeError(
                        "Session reset while inference was in flight; response discarded"
                    )
                result = DesktopTrajectory.from_response(response)
                self._last_observation = timestamp
                return result
            except BaseException:
                await self.close()
                raise
