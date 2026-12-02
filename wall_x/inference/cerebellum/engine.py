"""One synchronous inference engine per process; no robot transport is opened."""

import copy
import os
import sys
import threading

from .config import WallXEngineConfig

_ACTIVE = False


class WallXEngine:
    def __init__(self, config: WallXEngineConfig):
        global _ACTIVE
        if _ACTIVE or "wall_x._vendor.harrix.infer.model_wrapper" in sys.modules:
            raise RuntimeError(
                "Create the unified engine in a fresh process before legacy model imports"
            )
        _ACTIVE = True
        self.config = config
        self._lock = threading.Lock()
        self._environment = config.environment()
        os.environ.update(self._environment)
        from wall_x._vendor.harrix.infer.infer_config import InferConfig
        from wall_x._vendor.harrix.serving.policy.wall_x_policy import WallXPolicy

        infer_config = InferConfig(
            checkpoint_path=config.checkpoint_dir,
            model_device=config.device,
            robot_type=config.robot_type,
            norm_key=config.norm_key,
            robot_id=config.robot_id,
            end_effector_type=config.end_effector_type,
            action_horizon=config.action_horizon,
            num_inference_timesteps=config.num_inference_timesteps,
            robot_action_start_ratio=0.0,
            robot_action_end_ratio=1.0,
            robot_action_interpolate_multiplier=1,
        )
        self.policy = WallXPolicy(
            infer_config, image_passing_mode="base64", serialize_actions=True
        )
        from .acceleration import PreparedSampler

        self.acceleration = None
        if config.compile_mode != "off":
            self.acceleration = PreparedSampler(
                self.policy.model_wrapper.model,
                config.compile_mode,
                config.max_graph_buckets,
            )
            self.policy.model_wrapper.cb.gen.sampler = self.acceleration
        if self.policy.model_wrapper.cb is None:
            raise ValueError("This engine requires a Cerebellum dual-head checkpoint")

    @property
    def metadata(self):
        return dict(
            self.policy.metadata,
            engine_schema=1,
            engine_config=self.config.semantic_config(),
            acceleration=self.acceleration.diagnostics()
            if self.acceleration
            else {"mode": "off"},
        )

    def _validate(self, obs):
        if any(os.environ.get(k) != v for k, v in self._environment.items()):
            raise RuntimeError(
                "Inference environment changed after engine initialization"
            )
        if obs.get("infer_mode", "flow") != "flow":
            raise ValueError("Only synchronous flow requests are supported")
        if any(
            k in obs
            for k in (
                "rtc",
                "use_rtc",
                "rtc_mode",
                "prev_action_chunk",
                "inference_delay",
                "cb",
                "instruction_override",
                "robot_action_start_ratio",
                "robot_action_end_ratio",
                "robot_action_interpolate_multiplier",
            )
        ):
            raise ValueError(
                "Request overrides of engine mode, prompt, or action layout are unsupported"
            )
        history = obs.get("cerebellum") or {}
        follow, command = history.get("hist_follow"), history.get("hist_cmd")
        if (follow is None) != (command is None):
            raise ValueError("Both follow and command history must be provided")
        if follow is not None and len(follow) > self.config.max_history_steps:
            raise ValueError("Request exceeds max_history_steps")

    def infer(self, obs):
        with self._lock:
            self._validate(obs)
            return self.policy.infer(copy.deepcopy(obs))

    def numerical_outputs(self, obs):
        """Exercise both public output paths with identical fixed input/noise."""
        import numpy as np

        with self._lock:
            self._validate(obs)
            self.policy.serialize_actions = False
            try:
                raw = self.policy.infer(copy.deepcopy(obs))
            finally:
                self.policy.serialize_actions = True
            wire = self.policy.infer(copy.deepcopy(obs))
            result = {
                key: np.asarray(raw[key])
                for key in ("predict_action", "predict_action_norm", "valid_rows")
            }
            result.update(
                {
                    key: np.asarray(wire[key])
                    for key in (
                        "follow1_pos",
                        "follow2_pos",
                        "model_valid_rows",
                        "action_horizon",
                    )
                }
            )
            if result["predict_action"].shape != (1, 32, 26) or result[
                "valid_rows"
            ].tolist() != [31]:
                raise ValueError("Invalid model output contract")
            if any(result[k].shape != (32, 7) for k in ("follow1_pos", "follow2_pos")):
                raise ValueError("Invalid serialized output contract")
            from wall_x._vendor.harrix.serving.websocket_policy_server import msgpack

            roundtrip = msgpack.unpackb(msgpack.packb(wire))
            for key in ("follow1_pos", "follow2_pos"):
                np.testing.assert_array_equal(roundtrip[key], wire[key])
            return result

    def reset(self):
        with self._lock:
            self.policy.reset()
