"""Open-loop Cerebellum evaluation on a local 20D LeRobot v3 export.

Observations are always recorded states/images, never previous predictions.
The source audit verifies state[t]=follow[t] and action[t]=master[t+1].
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

from wall_x._vendor.harrix.infer.base_dataclass import RobotStateActionData
from wall_x._vendor.harrix.infer.infer_config import InferConfig
from wall_x._vendor.harrix.infer.model_wrapper import WallxModelWrapper
from wall_x._vendor.harrix.infer.robot import DesktopRobotPreprocessor
from wall_x._vendor.x2robot_utils.geometry import so3_to_euler_zyx_batch_nb
from wall_x.inference.cerebellum.control_context import ControlContext
from wall_x.inference.cerebellum.data.codec import legacy_master_relative_body
from wall_x.inference.cerebellum.data.se3 import (
    R_to_row6d,
    euler_zyx_to_R,
    rotation_angle_deg,
    row6d_to_R,
    transpose,
)

CAMS = {
    "observation.images.faceImg": "face_view",
    "observation.images.leftImg": "left_wrist_view",
    "observation.images.rightImg": "right_wrist_view",
}


def rotation(rows, offset):
    mat, valid = row6d_to_R(rows[..., offset + 3 : offset + 9])
    if not valid.all():
        raise ValueError("Degenerate input/output rotation")
    return mat


def to_absolute(relative, anchor):
    absolute = np.array(relative, dtype=np.float64, copy=True)
    for c in (0, 10):
        r0 = rotation(anchor, c)
        absolute[:, c : c + 3] = anchor[c : c + 3] + np.einsum(
            "ij,nj->ni", r0, relative[:, c : c + 3]
        )
        absolute[:, c + 3 : c + 9] = R_to_row6d(r0 @ rotation(relative, c))
    return absolute


def to_relative(absolute, anchor):
    arms = []
    for c in (0, 10):
        arms.append(
            legacy_master_relative_body(
                anchor[c : c + 3],
                rotation(anchor, c),
                absolute[:, c : c + 3],
                rotation(absolute, c),
                absolute[:, c + 9],
            )
        )
    return np.concatenate(arms, axis=-1)


def serialized_to_20(serialized):
    result = []
    for key in ("follow1_pos", "follow2_pos"):
        a = np.asarray(serialized[key])[1:]  # Drop only the current-state anchor.
        result.append(
            np.concatenate(
                [a[:, :3], R_to_row6d(euler_zyx_to_R(a[:, 3:6])), a[:, 6:7]], -1
            )
        )
    return np.concatenate(result, -1)


def error_metrics(pred, gt):
    out = {}
    for side, c in (("left", 0), ("right", 10)):
        dpos = np.linalg.norm(pred[..., c : c + 3] - gt[..., c : c + 3], axis=-1)
        deg = rotation_angle_deg(transpose(rotation(gt, c)) @ rotation(pred, c))
        grip = np.abs(pred[..., c + 9] - gt[..., c + 9])
        out[side] = {
            "position_l2_cm": float(dpos.mean() * 100),
            "position_p95_cm": float(np.quantile(dpos, 0.95) * 100),
            "rotation_deg": float(deg.mean()),
            "rotation_p95_deg": float(np.quantile(deg, 0.95)),
            "gripper_mae_native": float(grip.mean()),
        }
    return out


def source_audit(root, episodes):
    raw = []
    for ep in sorted(p for p in root.iterdir() if p.is_dir()):
        paths = list(ep.glob("*.npy"))
        if not paths:
            continue
        path = paths[0]
        meta = json.loads(Path(str(path) + ".meta.json").read_text())
        cols = {x["raw_key"]: slice(x["start"], x["end"]) for x in meta["columns"]}
        data = np.load(path)
        follow, master = [], []
        for side in ("left", "right"):
            for role, target in (("follow", follow), ("master", master)):
                target.append(
                    np.concatenate(
                        [
                            data[:, cols[f"{role}_{side}_position"]],
                            R_to_row6d(
                                euler_zyx_to_R(data[:, cols[f"{role}_{side}_rotation"]])
                            ),
                            data[:, cols[f"{role}_{side}_gripper"]],
                        ],
                        -1,
                    )
                )
        raw.append((ep, np.concatenate(follow, -1), np.concatenate(master, -1)))
    report = []
    for eid, states, actions in episodes:
        candidate = min(raw, key=lambda x: np.square(x[1][0] - states[0]).sum())
        ep, sf, ma = candidate
        if len(sf) != len(states) + 1:
            raise ValueError(f"Episode {eid}: source length mismatch")
        se = float(np.max(np.abs(sf[:-1] - states)))
        ae = float(np.max(np.abs(ma[1:] - actions)))
        if se > 3e-6 or ae > 3e-6:
            raise ValueError(f"Episode {eid}: source alignment failed: {se}, {ae}")
        report.append(
            {
                "episode": eid,
                "source": str(ep),
                "frames": len(states),
                "state_max_abs_error": se,
                "action_next_frame_max_abs_error": ae,
                "diagnostics_available": (ep / "diagnostics.json").exists(),
            }
        )
    return report


def calibration(ckpt, robot_id, date):
    assets = ckpt / "serving_assets"
    zeros = json.loads((assets / "robot_gripper_zero_v23.json").read_text())
    matches = []

    def visit(value):
        if isinstance(value, dict):
            if (
                str(value.get("robot_id")) == robot_id
                and str(value.get("start_date", ""))
                <= date
                <= str(value.get("end_date", ""))
                and value.get("channel") == "follow"
            ):
                matches.append(value)
            for v in value.values():
                visit(v)
        elif isinstance(value, list):
            for v in value:
                visit(v)

    visit(zeros)
    offsets = []
    for side in ("left", "right"):
        rows = [
            x
            for x in matches
            if x["side"] == side and x["confidence"] in ("medium", "high")
        ]
        if len(rows) != 1:
            raise ValueError(
                f"Need unique calibrated follow zero for {robot_id}/{side}/{date}"
            )
        value = float(rows[0]["zero"])
        offsets.append(value if abs(value) >= 0.03 else 0.0)
    ctrl = json.loads((assets / "ctrl_param_table_v3_S3.json").read_text())
    month = date[:4] + "-" + date[4:6]
    entries = [
        ctrl["entries"][f"{robot_id}|{side}|{month}"] for side in ("left", "right")
    ]
    context = ControlContext(
        z=tuple(tuple(x["z"]) for x in entries),
        source="checkpoint_table",
        robot_id=robot_id,
        embodiment=entries[0]["embodiment"],
    )
    return offsets, context


class Videos:
    def __init__(self, root, meta, fps):
        self.root, self.meta, self.fps = root, meta, fps
        self.caps = {}
        self.decoded = 0

    def get(self, episode, frame):
        images = {}
        for key, model_key in CAMS.items():
            prefix = "videos/" + key
            path = self.root / self.meta["video_path"].format(
                video_key=key,
                chunk_index=int(episode[prefix + "/chunk_index"]),
                file_index=int(episode[prefix + "/file_index"]),
            )
            if path not in self.caps:
                cap = cv2.VideoCapture(str(path))
                if (
                    not cap.isOpened()
                    or abs(cap.get(cv2.CAP_PROP_FPS) - self.fps) > 0.01
                ):
                    raise RuntimeError(f"Invalid video: {path}")
                self.caps[path] = cap
            cap = self.caps[path]
            idx = round(float(episode[prefix + "/from_timestamp"]) * self.fps) + frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != idx + 1:
                raise RuntimeError(f"Video frame unavailable: {path}, {idx}")
            images[model_key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self.decoded += 1
        return images

    def close(self):
        for cap in self.caps.values():
            cap.release()


def observation(config, states, actions, t, history, images, noise):
    rs = RobotStateActionData(config=config)
    for side, c in (("left", 0), ("right", 10)):
        for suffix, value in [
            ("ee_cartesian_pos", states[t, c : c + 3]),
            ("ee_rotation_6D", states[t, c + 3 : c + 9]),
            (
                "ee_rotation",
                so3_to_euler_zyx_batch_nb(states[t : t + 1, c + 3 : c + 9])[0],
            ),
            ("gripper", states[t, c + 9 : c + 10]),
        ]:
            rs.save_state_data_with_key(value, f"{side}_{suffix}")
    rs.dof_mask = np.r_[np.ones(20), np.zeros(6)]
    cb = {"init_noise": noise, "ctrl_id": 0}
    if history:
        # Export action[j] is M[j+1]. For history times t-L..t-1,
        # use export rows t-L-1..t-2, never current/future commands.
        cb["hist_follow"] = np.pad(states[t - history : t], ((0, 0), (0, 6)))
        cb["hist_cmd"] = np.pad(actions[t - history - 1 : t - 1], ((0, 0), (0, 6)))
    return dict(images, robot_state_action_data=rs, cerebellum=cb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--norm-key", default="x2_normal")
    parser.add_argument("--robot-id", required=True)
    parser.add_argument("--recording-date", required=True)
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--stride", type=int, default=31)
    args = parser.parse_args()
    if args.stride != 31 or args.history_length not in (0, 2, 4):
        raise ValueError(
            "This full-coverage evaluation uses stride=31 and L in {0,2,4}"
        )
    root, ckpt, outdir = Path(args.dataset), Path(args.checkpoint), Path(args.output)
    outdir.mkdir(parents=True, exist_ok=False)
    info = json.loads((root / "meta/info.json").read_text())
    if info["features"]["observation.state"]["shape"] != [20] or info["features"][
        "action"
    ]["shape"] != [20]:
        raise ValueError("This evaluator requires the 20D dual-arm export")
    if abs(float(info["fps"]) - 20) > 1e-6:
        raise ValueError("This checkpoint evaluation expects 20 Hz")
    frame_table = pq.read_table(sorted((root / "data").rglob("*.parquet"))).to_pandas()
    ep_table = pq.read_table(
        sorted((root / "meta/episodes").rglob("*.parquet"))
    ).to_pandas()
    episodes = []
    for eid in sorted(frame_table.episode_index.unique()):
        if args.episodes and len(episodes) >= args.episodes:
            break
        frame = frame_table[frame_table.episode_index == eid].sort_values("frame_index")
        np.testing.assert_array_equal(
            frame.frame_index.to_numpy(), np.arange(len(frame))
        )
        np.testing.assert_allclose(
            frame.timestamp, np.arange(len(frame)) / 20, atol=3e-5, rtol=0
        )
        states, actions = np.stack(frame["observation.state"]), np.stack(frame.action)
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError("Non-finite dataset values")
        for c in (0, 10):
            rotation(states, c)
            rotation(actions, c)
        episodes.append(
            (int(eid), states.astype(np.float64), actions.astype(np.float64))
        )
    audit = source_audit(Path(args.source_root), episodes)
    offsets, context = calibration(ckpt, args.robot_id, args.recording_date)
    (outdir / "data_audit.json").write_text(
        json.dumps(
            {
                "dataset": str(root),
                "fps": 20,
                "source_alignment": audit,
                "target": "prediction[k] vs LeRobot action[t+k] = original master[t+k+1]",
                "norm_key": args.norm_key,
                "follow_gripper_zero": offsets,
                "control_context": context.info(),
                "tail": "unobserved and masked",
                "controller_id": 0,
            },
            indent=2,
        )
    )
    print("DATA_AUDIT_PASSED", len(episodes), flush=True)
    dev = torch.device(args.device)
    free, total = torch.cuda.mem_get_info(dev)
    if free < 16 * 1024**3:
        raise RuntimeError("Need at least 16 GiB free GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(0.25, free / total * 0.75), dev)
    config = InferConfig(
        checkpoint_path=str(ckpt),
        robot_type="desktop",
        robot_id=args.robot_id,
        norm_key=args.norm_key,
        end_effector_type=None,
        model_device=args.device,
        action_horizon=32,
        num_inference_timesteps=10,
        robot_action_start_ratio=0.0,
        robot_action_end_ratio=1.0,
    )
    wrapper = WallxModelWrapper(config)
    wrapper._cb_control_context = context
    serializer = DesktopRobotPreprocessor(config)
    videos = Videos(root, info, 20)
    summaries, all_pred, all_gt, all_hold, all_cmd, all_horizons = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    oracle_error, wire_error = 0.0, 0.0
    start_time = time.perf_counter()
    for eid, raw_states, actions in episodes:
        states = raw_states.copy()
        states[:, 9] = np.maximum(states[:, 9] - offsets[0], 0.0)
        states[:, 19] = np.maximum(states[:, 19] - offsets[1], 0.0)
        meta = ep_table[ep_table.episode_index == eid].iloc[0]
        instruction = str(meta.tasks[0])
        N = len(states)
        pred = np.full((N, 20), np.nan)
        hold = np.full_like(pred, np.nan)
        last_command = np.full_like(pred, np.nan)
        horizons = np.empty(N, dtype=np.int16)
        anchors, latencies, history_lengths = [], [], []
        for t in range(0, N, 31):
            L = args.history_length if t >= args.history_length + 1 else 0
            images = videos.get(meta, t)
            if eid < 3 and t in (0, (N // 2 // 31) * 31):
                from PIL import Image

                canvas = np.concatenate(
                    [
                        cv2.resize(images[k], (448, 336))
                        for k in ("face_view", "left_wrist_view", "right_wrist_view")
                    ],
                    1,
                )
                Image.fromarray(canvas).save(
                    outdir / f"ep{eid:02d}_frame{t:04d}_views.jpg"
                )
            noise = torch.randn(
                (1, 32, 26),
                generator=torch.Generator().manual_seed(20261130 + eid * 10000 + t),
            )
            obs = observation(config, states, actions, t, L, images, noise)
            # No ground-truth current/future action enters infer_flow_action.
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            output = wrapper.infer_flow_action(obs, instruction)
            torch.cuda.synchronize(dev)
            elapsed = time.perf_counter() - t0
            relative = output["predict_action"][0, :31, :20].float().cpu().numpy()
            if output["valid_rows"].tolist() != [31] or not np.isfinite(relative).all():
                raise RuntimeError("Invalid prediction")
            absolute = to_absolute(relative, states[t])
            serialized = serializer.get_serialized_actions(
                output, robot_action_interpolate_multiplier=1
            )
            wire20 = serialized_to_20(serialized)
            wire_error = max(wire_error, float(abs(wire20 - absolute).max()))
            np.testing.assert_allclose(wire20, absolute, atol=2e-5, rtol=2e-5)
            n = min(31, N - t)
            pred[t : t + n] = absolute[:n]
            hold[t : t + n] = states[t]
            last_command[t : t + n] = actions[t - 2] if t >= 2 else states[t]
            horizons[t : t + n] = np.arange(1, n + 1)
            # Independently send the exact GT through relative->serializer->absolute.
            if t == 0:
                rel_gt = to_relative(actions[t : t + n], states[t])
                rs = observation(config, states, actions, t, 0, {}, noise)[
                    "robot_state_action_data"
                ]
                rs.save_action_data(np.pad(rel_gt, ((0, 0), (0, 6))))
                reconstructed = serialized_to_20(
                    serializer.get_serialized_actions(
                        {"robot_state_action_data": rs},
                        robot_action_interpolate_multiplier=1,
                    )
                )
                oracle_error = max(
                    oracle_error, float(abs(reconstructed - actions[t : t + n]).max())
                )
                np.testing.assert_allclose(
                    reconstructed, actions[t : t + n], atol=2e-5, rtol=2e-5
                )
            anchors.append(t)
            latencies.append(elapsed)
            history_lengths.append(L)
            print(
                json.dumps(
                    {
                        "episode": eid,
                        "anchor": t,
                        "history": L,
                        "seconds": round(elapsed, 3),
                        "window_position_cm": error_metrics(
                            absolute[:n], actions[t : t + n]
                        )["left"]["position_l2_cm"],
                    }
                ),
                flush=True,
            )
        np.savez_compressed(
            outdir / f"episode_{eid:02d}.npz",
            states_raw=raw_states,
            states_corrected=states,
            actions=actions,
            prediction=pred,
            hold_state=hold,
            hold_last_command=last_command,
            horizon=horizons,
            anchors=anchors,
            history_lengths=history_lengths,
            latency_sec=latencies,
        )
        result = {
            "episode": eid,
            "frames": N,
            "instruction": instruction,
            "inferences": len(anchors),
            "model": error_metrics(pred, actions),
            "hold_state": error_metrics(hold, actions),
            "hold_last_command": error_metrics(last_command, actions),
        }
        summaries.append(result)
        (outdir / "episodes.json").write_text(json.dumps(summaries, indent=2))
        all_pred.append(pred)
        all_gt.append(actions)
        all_hold.append(hold)
        all_cmd.append(last_command)
        all_horizons.append(horizons)
        print("EPISODE_DONE", json.dumps(result), flush=True)
    videos.close()
    gt = np.concatenate(all_gt)
    predictions = np.concatenate(all_pred)
    hz = np.concatenate(all_horizons)
    report = {
        "checkpoint": str(ckpt),
        "dataset": str(root),
        "episodes": len(episodes),
        "frames": len(gt),
        "inferences": sum(x["inferences"] for x in summaries),
        "nfe": 10,
        "stride": 31,
        "history_length": args.history_length,
        "norm_key": wrapper.norm_dataset_key,
        "embodiment_prompt": config.embodiment_type,
        "model": error_metrics(predictions, gt),
        "hold_state": error_metrics(np.concatenate(all_hold), gt),
        "hold_last_command": error_metrics(np.concatenate(all_cmd), gt),
        "horizon_groups": {
            f"{lo}-{hi}": error_metrics(
                predictions[(hz >= lo) & (hz <= hi)], gt[(hz >= lo) & (hz <= hi)]
            )
            for lo, hi in [(1, 5), (6, 15), (16, 31)]
        },
        "oracle_roundtrip_max_abs_error": oracle_error,
        "prediction_wire_max_abs_error": wire_error,
        "checkpoint_audit": wrapper.checkpoint_load_report,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(dev) / 1024**3,
        "eval_seconds": time.perf_counter() - start_time,
        "decoded_camera_frames": videos.decoded,
        "limitations": [
            "Recorded-observation open loop, not closed-loop task success",
            "No assurance this pretraining dataset is held out",
            "Legacy export normalization identity taken from its conversion config",
        ],
    }
    (outdir / "summary.json").write_text(json.dumps(report, indent=2))
    print("EVALUATION_COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
