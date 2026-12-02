"""Typed, portable configuration for the synchronous Cerebellum inference port."""

import json
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class WallXEngineConfig:
    checkpoint_dir: str
    norm_key: str
    robot_id: str
    schema_version: int = 1
    device: str = "cuda:0"
    precision: str = "mixed_bfloat16"
    robot_type: str = "desktop"
    end_effector_type: str | None = None
    action_horizon: int = 32
    num_inference_timesteps: int = 10
    max_history_steps: int = 4
    follow_gripper_zero_left: float = 0.0
    follow_gripper_zero_right: float = 0.0
    allow_client_gripper_zero: bool = False
    allow_client_control_context: bool = False
    control_context_file: str | None = None
    control_context_sha256: str | None = None
    vision_attention: str = "sdpa"
    compile_mode: str = "off"
    max_graph_buckets: int = 6
    rtc_enabled: bool = False
    golden_path: str | None = None
    host: str = "127.0.0.1"
    port: int = 43806

    def __post_init__(self):
        # Reject YAML string booleans and accidental numeric coercion.
        for name in (
            "schema_version",
            "action_horizon",
            "num_inference_timesteps",
            "max_history_steps",
            "max_graph_buckets",
            "port",
        ):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        for name in (
            "allow_client_gripper_zero",
            "allow_client_control_context",
            "rtc_enabled",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        for name in ("checkpoint_dir", "norm_key", "robot_id", "host", "device"):
            if (
                not isinstance(getattr(self, name), str)
                or not getattr(self, name).strip()
            ):
                raise ValueError(f"{name} must be a nonempty string")
        if self.schema_version != 1 or self.robot_type != "desktop":
            raise ValueError(
                "Only schema v1 / desktop is validated by this inference entry point"
            )
        if (
            self.precision != "mixed_bfloat16"
            or self.compile_mode not in ("off", "prepared", "cuda_graph")
            or self.rtc_enabled
        ):
            raise ValueError("Only mixed_bfloat16 synchronous Flow is supported")
        if not re.fullmatch(r"cuda(?::\d+)?", self.device):
            raise ValueError("This validated engine requires a CUDA device")
        if self.action_horizon != 32 or not 1 <= self.num_inference_timesteps <= 100:
            raise ValueError("Expected horizon 32 and 1..100 denoising steps")
        if not 0 <= self.max_history_steps <= 4 or not 1 <= self.port <= 65535:
            raise ValueError("Invalid history limit or port")
        for value in (self.follow_gripper_zero_left, self.follow_gripper_zero_right):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or abs(value) > 0.2
            ):
                raise ValueError(
                    "Follow gripper zeros must be finite numbers within +/-0.2"
                )
        if not 3 <= self.max_graph_buckets <= 32:
            raise ValueError("max_graph_buckets must be between 3 and 32")
        if self.vision_attention not in ("sdpa", "flash_attention_2"):
            raise ValueError("Unsupported vision attention backend")
        if self.control_context_sha256 and (
            not self.control_context_file
            or not re.fullmatch(r"[0-9a-f]{64}", self.control_context_sha256)
        ):
            raise ValueError(
                "Control context SHA256 requires a file and 64 lowercase hex digits"
            )

    @classmethod
    def from_file(cls, filename):
        path = Path(filename).resolve()
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text())
        else:
            import yaml

            data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict):
            raise TypeError("Engine configuration must be a mapping")
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown engine configuration fields: {sorted(unknown)}")
        for key in ("checkpoint_dir", "golden_path", "control_context_file"):
            if data.get(key) is not None:
                data[key] = str((path.parent / data[key]).resolve())
        return cls(**data)

    def semantic_config(self):
        """Exclude deployment addresses; asset bytes are fingerprinted separately."""
        result = asdict(self)
        for key in (
            "compile_mode",
            "max_graph_buckets",
            "checkpoint_dir",
            "golden_path",
            "control_context_file",
            "device",
            "host",
            "port",
        ):
            result.pop(key)
        return result

    def environment(self):
        """Explicit adapter for legacy env readers; applied before their imports."""
        return {
            "ENABLE_FAST_PREPROCESS": "false",
            "ENABLE_GPU_RESIZE": "false",
            "WALLX_VISION_ATTN_IMPLEMENTATION": self.vision_attention,
            "WALLX_INFERENCE_AUTOCAST": "1",
            "SERVE_FOLLOW_GRIPPER_ZERO_LEFT": str(self.follow_gripper_zero_left),
            "SERVE_FOLLOW_GRIPPER_ZERO_RIGHT": str(self.follow_gripper_zero_right),
            "SERVE_FOLLOW_GRIPPER_ZERO_CLIENT": str(
                int(self.allow_client_gripper_zero)
            ),
            "SERVE_CONTROL_CONTEXT_FILE": self.control_context_file or "",
            "SERVE_CONTROL_CONTEXT_SHA256": self.control_context_sha256 or "",
            "SERVE_CONTROL_CONTEXT_CLIENT": str(int(self.allow_client_control_context)),
            "SERVE_CONTROL_CONTEXT_KEPT_PARAMS": "eff_delay_ms,grip_delay_ms,z_offset_mm",
            "SERVE_RECORD_DIR": "",
            "RTC_WARMUP_DELAYS": "",
            "WALLX_USE_CHUNK_STATE": "0",
            "WALLX_SLIM_FA3": "0",
            "WALLX_DISABLE_FLASH_QLA": "0",
            "WALLX_GATED_RMSNORM_WARPS": "8",
            "WALLX_GATED_RMSNORM_FWD_WARPS": "8",
            "WALLX_GATED_RMSNORM_BWD_WARPS": "16",
            "WALLX_GATED_RMSNORM_BLOCKS_PER_SM": "10",
        }
