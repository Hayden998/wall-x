"""Replay recorded control ticks through the desktop policy client; no actuation.

Uses the repository's LeRobot reader/state adapter. Historical master commands
come only from past recording rows, never from future labels or unexecuted
predictions. This validates transport/serialization, not closed-loop dynamics.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

from scripts.draw_openloop_plot import (
    build_camera_ws_mapping,
    build_cerebellum_request,
    build_state_payload,
    load_episode_arrays,
    load_lerobot_metadata,
    load_train_config,
)
from wall_x.inference.cerebellum.data.se3 import (
    euler_zyx_to_R,
    row6d_to_R,
)
from wall_x.serving.cerebellum_client import CerebellumDesktopClient, desktop_row26


def verify_serialization(
    trajectory, audit_path: Path, expected_history: dict, zero_offsets
):
    """Independent SE(3) arithmetic checks the real server's existing serializer."""
    with np.load(audit_path) as audit:
        pred = audit["prediction"][0]
        anchor = audit["state26"].reshape(-1)
        valid = int(audit["valid_rows"].reshape(-1)[0])
        assert valid == 31 and trajectory.model_valid_rows == valid
        assert trajectory.anchor_rows == 1 and len(trajectory.left) == valid + 1
        expected_follow = np.asarray(expected_history.get("hist_follow", [])).copy()
        expected_cmd = np.asarray(expected_history.get("hist_cmd", []))
        if len(expected_follow):
            for offset, zero in zip((9, 19), zero_offsets, strict=True):
                expected_follow[:, offset] = np.maximum(
                    expected_follow[:, offset] - zero, 0
                )
        np.testing.assert_allclose(
            audit["hist_follow"], expected_follow, atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(audit["hist_cmd"], expected_cmd, atol=1e-6, rtol=0)
        maxima = {"position": 0.0, "rotation_matrix": 0.0, "gripper": 0.0}
        for actual, offset in ((trajectory.left, 0), (trajectory.right, 10)):
            base_R, ok = row6d_to_R(anchor[offset + 3 : offset + 9])
            delta_R, oks = row6d_to_R(pred[:valid, offset + 3 : offset + 9])
            assert ok and oks.all()
            expected_pos = (
                anchor[offset : offset + 3]
                + pred[:valid, offset : offset + 3] @ base_R.T
            )
            expected_R = base_R @ delta_R
            expected_grip = pred[:valid, offset + 9]
            full_pos = np.concatenate([anchor[None, offset : offset + 3], expected_pos])
            full_R = np.concatenate([base_R[None], expected_R])
            full_grip = np.concatenate([anchor[None, offset + 9], expected_grip])
            actual_R = euler_zyx_to_R(actual[:, 3:6])
            for name, expected, observed in (
                ("position", full_pos, actual[:, :3]),
                ("rotation_matrix", full_R, actual_R),
                ("gripper", full_grip, actual[:, 6]),
            ):
                error = float(np.max(np.abs(expected - observed)))
                maxima[name] = max(maxima[name], error)
                np.testing.assert_allclose(
                    observed, expected, atol=2e-5, rtol=0, err_msg=name
                )
        return maxima, anchor


async def replay(args):
    config = load_train_config(args.client_config)
    settings = config["openloop"]["cerebellum"]
    if int(settings["action_time_offset"]) != 1:
        raise ValueError(
            "This replay adapter requires verified action[t] = command[t+1]"
        )
    mapping = build_camera_ws_mapping(config)
    meta = load_lerobot_metadata(args.dataset_root)
    fps = float(meta.fps)
    episodes = (
        list(range(meta.total_episodes))
        if args.episodes == "all"
        else [int(v) for v in args.episodes.split(",")]
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    client = CerebellumDesktopClient(
        args.uri,
        history_length=int(settings["history_length"]),
        sample_period_s=1 / fps,
        ctrl_id=int(settings.get("ctrl_id", 0)),
        control_context=settings.get("control_context"),
    )
    records = []
    request_index = 0
    reconnects = 0
    await client.connect()
    try:
        for ep_index in episodes:
            client.reset()
            episode = load_episode_arrays(
                args.dataset_root,
                ep_index,
                "observation.state",
                "action",
                list(mapping),
            )
            assert episode.states.shape[1] == episode.actions.shape[1] == 20
            count = len(episode.states)
            points = list(range(0, count - 32, 31))
            # Exercise incomplete history and the first fully populated cache.
            if ep_index == episodes[0]:
                points = sorted(set(points + [2, 5]))
            next_tick = 1  # command at t=0 is unavailable in a +1 shifted export.
            for index in points:
                while next_tick < index:
                    client.record_control_tick(
                        next_tick / fps,
                        build_state_payload(episode.states[next_tick], config),
                        build_state_payload(episode.actions[next_tick - 1], config),
                        acknowledged=True,
                    )
                    next_tick += 1
                expected = build_cerebellum_request(episode, index, config)
                snapshot = client.history.snapshot(index / fps)
                assert set(snapshot) == {
                    key for key in expected if key.startswith("hist_")
                }
                for key, array in snapshot.items():
                    np.testing.assert_allclose(array, expected[key], atol=1e-6, rtol=0)
                images = episode.get_frame_images(index)
                wire_state = build_state_payload(episode.states[index], config)
                started = time.perf_counter()
                trajectory = await client.infer(
                    timestamp=index / fps,
                    state=wire_state,
                    views={wire: images[key] for key, wire in mapping.items()},
                    instruction=episode.instruction,
                    init_noise=expected.get("init_noise"),
                )
                duration = time.perf_counter() - started
                request_index += 1
                history_length = client.last_request_history_length
                assert history_length == (4 if index >= 5 else 0)
                for key, array in snapshot.items():
                    np.testing.assert_array_equal(
                        client.history.snapshot(index / fps)[key], array
                    )
                # A recorder accepts data for inspection only. No controller is imported.
                np.savez_compressed(
                    out / f"request_{request_index:05d}.npz",
                    left=trajectory.left,
                    right=trajectory.right,
                    state26=desktop_row26(wire_state),
                    hist_follow=snapshot.get("hist_follow", np.empty((0, 26))),
                    hist_cmd=snapshot.get("hist_cmd", np.empty((0, 26))),
                )
                checks = {}
                if args.audit_dir:
                    checks, anchor = verify_serialization(
                        trajectory,
                        Path(args.audit_dir) / f"request_{request_index:05d}.npz",
                        snapshot,
                        args.follow_gripper_zeros,
                    )
                    raw_state = desktop_row26(wire_state)
                    for offset, zero in zip(
                        (9, 19), args.follow_gripper_zeros, strict=True
                    ):
                        raw_state[offset] = max(raw_state[offset] - zero, 0)
                    np.testing.assert_allclose(anchor, raw_state, atol=1e-6, rtol=0)
                record = {
                    "request": request_index,
                    "episode": ep_index,
                    "observation_frame": index,
                    "observation_timestamp": index / fps,
                    "history_length": history_length,
                    "past_control_frames": list(range(index - history_length, index))
                    if history_length
                    else [],
                    "command_export_frames": list(
                        range(index - history_length - 1, index - 1)
                    )
                    if history_length
                    else [],
                    "serialized_rows": len(trajectory.left),
                    "state_anchor_rows": trajectory.anchor_rows,
                    "future_commands": len(trajectory.left) - trajectory.anchor_rows,
                    "model_valid_rows": trajectory.model_valid_rows,
                    "latency_s": duration,
                    "parity_max_abs": checks,
                }
                records.append(record)
                with (out / "requests.jsonl").open("a") as log:
                    log.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
            if ep_index == episodes[0]:
                # Real socket teardown/reconnect; following episode must be cold.
                old_session = client.session_id
                await client.close()
                await client.connect()
                assert (
                    client.session_id != old_session
                    and client.history.snapshot(0) == {}
                )
                reconnects += 1
    finally:
        await client.close()
    summary = {
        "episodes": episodes,
        "requests": len(records),
        "cold_requests": sum(r["history_length"] == 0 for r in records),
        "warm_requests": sum(r["history_length"] == 4 for r in records),
        "reconnects": reconnects,
        "history_source": "past recorded acknowledged controller commands; no predictions committed",
        "robot_commands_sent": 0,
        "model_horizon": 32,
        "valid_future_commands": 31,
        "all_history_checks_passed": True,
        "serialization_audited": bool(args.audit_dir),
        "parity_max_abs": {
            k: max(r["parity_max_abs"].get(k, 0) for r in records)
            for k in ("position", "rotation_matrix", "gripper")
        },
        "latency_median_s": float(np.median([r["latency_s"] for r in records])),
        "latency_p95_s": float(np.percentile([r["latency_s"] for r in records], 95)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--client-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", default="all")
    parser.add_argument(
        "--audit-dir",
        help="Optional same-run server raw-output capture for independent serializer verification",
    )
    parser.add_argument("--follow-gripper-zeros", type=float, nargs=2, default=(0, 0))
    asyncio.run(replay(parser.parse_args()))


if __name__ == "__main__":
    main()
