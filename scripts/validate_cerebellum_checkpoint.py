"""Validate loading and offline inference for a Cerebellum checkpoint.

No robot connection is opened. Synthetic inputs test execution, not task quality.
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-path", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--norm-key", default="ex_normal")
    ap.add_argument("--end-effector-type", default="gripper-G")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    import numpy as np
    import torch

    from wall_x._vendor.harrix.infer.base_dataclass import RobotStateActionData
    from wall_x._vendor.harrix.infer.infer_config import InferConfig
    from wall_x._vendor.harrix.infer.model_wrapper import WallxModelWrapper

    if args.device.startswith("cuda"):
        device = torch.device(args.device)
        free, total = torch.cuda.mem_get_info(device)
        if free < 16 * 1024**3:
            raise RuntimeError("Validation needs at least 16 GiB of free GPU memory")
        torch.cuda.set_per_process_memory_fraction(
            min(0.25, free / total * 0.75), device
        )
    config = InferConfig(
        checkpoint_path=args.checkpoint_path,
        robot_type="desktop",
        norm_key=args.norm_key,
        end_effector_type=args.end_effector_type,
        model_device=args.device,
        action_horizon=32,
        robot_action_start_ratio=0.0,
        robot_action_end_ratio=1.0,
    )
    print("CONFIG_READY", flush=True)
    wrapper = WallxModelWrapper(config)
    print("MODEL_LOADED", flush=True)
    state = RobotStateActionData(config=config)
    for side, y in (("left", 0.15), ("right", -0.15)):
        state.save_state_data_with_key(
            np.array([0.3, y, 0.2]), f"{side}_ee_cartesian_pos"
        )
        state.save_state_data_with_key(np.zeros(3), f"{side}_ee_rotation")
        state.save_state_data_with_key(np.array([0.5]), f"{side}_gripper")
    state.save_state_data_with_key(np.zeros(3), "velocity_decomposed")
    state.save_state_data_with_key(np.array([0.4]), "height")
    state.save_state_data_with_key(np.array([0.0, -1.0]), "head_actions")
    state.dof_mask = np.ones(26, dtype=np.float32)
    observation = {"robot_state_action_data": state}
    rng = np.random.default_rng(7)
    for camera in config.cam_names:
        observation[camera] = rng.integers(0, 256, (448, 448, 3), dtype=np.uint8)
    noise = torch.randn((1, 32, 26), generator=torch.Generator().manual_seed(1234))
    cases = []
    for history_length in (0, 4):
        history = {"init_noise": noise}
        if history_length:
            follow = np.repeat(state.agent_pos.reshape(1, -1), history_length, axis=0)
            follow[:, 0] -= np.linspace(0.04, 0.01, history_length)
            command = follow.copy()
            command[:, 0] += 0.005
            history.update(hist_follow=follow, hist_cmd=command)
        observation["cerebellum"] = history
        output = wrapper.infer_flow_action(
            observation, "Place the balls into the tube."
        )
        pred = output["predict_action"].detach().float().cpu()
        case = {
            "history_length": history_length,
            "shape": list(pred.shape),
            "valid_rows": output["valid_rows"].tolist(),
            "finite": bool(torch.isfinite(pred).all()),
        }
        print(json.dumps(case), flush=True)
        if (
            case["shape"] != [1, 32, 26]
            or not case["finite"]
            or case["valid_rows"] != [31]
        ):
            raise RuntimeError(f"Invalid Cerebellum output: {case}")
        cases.append(case)

    # Reuse the loaded model while exercising the actual wire preprocessing,
    # dispatch and serialization. Preprocessors do not open a robot connection.
    from wall_x._vendor.harrix.infer.robot import DesktopRobotPreprocessor
    from wall_x._vendor.harrix.serving.policy.wall_x_policy import WallXPolicy

    policy = WallXPolicy.__new__(WallXPolicy)
    policy.config = config
    policy.model_wrapper = wrapper
    policy.robot_preprocessor = DesktopRobotPreprocessor(config)
    policy.image_passing_mode = "numpy"
    policy.default_infer_mode = "flow"
    policy.serialize_actions = True
    policy.instruction_override = None
    policy.ar_do_sample = False
    policy.ar_temperature = 1.0
    wire_state = {
        "follow1_pos": [0.3, 0.15, 0.2, 0, 0, 0, 0.5],
        "follow2_pos": [0.3, -0.15, 0.2, 0, 0, 0, 0.5],
        "head_pos": [0, -1],
        "lift": [0.4],
        "velocity_decomposed_odom": [0, 0, 0],
    }
    wire = {
        "state": wire_state,
        "views": {
            wire_key: observation[model_key].copy()
            for wire_key, model_key in (
                ("camera_front", "face_view"),
                ("camera_left", "left_wrist_view"),
                ("camera_right", "right_wrist_view"),
            )
        },
        "instruction": "Place the balls into the tube.",
        "cerebellum": {"init_noise": noise.numpy()},
    }
    serialized = policy.infer(wire)
    lengths = {key: len(serialized[key]) for key in ("follow1_pos", "follow2_pos")}
    assert lengths == {"follow1_pos": 32, "follow2_pos": 32}, lengths
    assert serialized["model_valid_rows"] == 31
    assert all(np.isfinite(serialized[key]).all() for key in lengths)
    from wall_x._vendor.harrix.serving.websocket_policy_server import msgpack

    restored = msgpack.unpackb(msgpack.packb(serialized))
    assert restored["model_valid_rows"] == 31
    for key in lengths:
        np.testing.assert_array_equal(restored[key], serialized[key])
    # Direct InferConfig construction defaults to 80% trimming; the server CLI
    # defaults to the full window. Exercise both contracts.
    trimmed = policy.robot_preprocessor.get_serialized_actions(
        {"robot_state_action_data": policy.robot_preprocessor.current_robot_state_action},
        robot_action_interpolate_multiplier=1,
        robot_action_start_ratio=0.0,
        robot_action_end_ratio=0.8,
    )
    trimmed_lengths = {key: len(trimmed[key]) for key in lengths}
    assert trimmed_lengths == {"follow1_pos": 25, "follow2_pos": 25}
    for key in lengths:
        np.testing.assert_allclose(trimmed[key], serialized[key][:25])
    msgpack.unpackb(msgpack.packb(trimmed))
    report = {
        "checkpoint": args.checkpoint_path,
        "device": args.device,
        "checkpoint_audit": wrapper.checkpoint_load_report,
        "cases": cases,
        "serialized_lengths_including_anchor": lengths,
        "model_valid_rows": serialized["model_valid_rows"],
        "serialized_lengths_at_end_ratio_0_8": trimmed_lengths,
        "msgpack_roundtrip": True,
        "synthetic_input": True,
        "nfe": config.num_inference_timesteps,
    }
    if args.device.startswith("cuda"):
        report["peak_allocated_gib"] = (
            torch.cuda.max_memory_allocated(args.device) / 1024**3
        )
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
