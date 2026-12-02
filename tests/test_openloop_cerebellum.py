import numpy as np

from scripts.draw_openloop_plot import (
    EpisodeArrays,
    build_cerebellum_request,
    chunk_to_training_relative,
    extract_action_chunk_from_response,
)

CFG = {}
for side in ("left", "right"):
    for part, dim in [
        ("ee_cartesian_pos_relative", 3),
        ("ee_rotation_6D_relative", 6),
        ("gripper", 1),
    ]:
        CFG[f"follow_{side}_{part}"] = dim
CFG["action_padding"] = 6


def test_body_position_and_rotation_are_not_base_frame():
    # Anchor is yaw=90 degrees. A +world-X displacement is -body-Y.
    row = np.array([2.0, 3.0, 4.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.2] * 2)
    action = row[None].copy()
    action[:, 0] += 1.0
    action[:, 10] += 1.0
    action[:, 9] = 0.7
    action[:, 19] = 0.8
    body = chunk_to_training_relative(action, row, CFG, "body")
    np.testing.assert_allclose(body[0, :3], [0, -1, 0], atol=1e-6)
    np.testing.assert_allclose(body[0, 3:9], [1, 0, 0, 0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(body[0, [9, 19]], [0.7, 0.8])
    base = chunk_to_training_relative(action, row, CFG)
    np.testing.assert_allclose(base[0, :3], [1, 0, 0], atol=1e-6)


def test_shifted_export_history_uses_only_past_commands():
    states = np.repeat(np.arange(12)[:, None], 20, axis=1).astype(float)
    actions = states + 1
    ep = EpisodeArrays(0, "task", states, actions, [])
    cfg = {"openloop": {"cerebellum": {"history_length": 4, "action_time_offset": 1}}}
    cb = build_cerebellum_request(ep, 8, cfg)
    np.testing.assert_array_equal(cb["hist_follow"][:, 0], [4, 5, 6, 7])
    np.testing.assert_array_equal(cb["hist_cmd"][:, 0], [4, 5, 6, 7])
    assert "hist_cmd" not in build_cerebellum_request(ep, 0, cfg)
    assert np.all(cb["hist_follow"][:, 20:] == 0)


def test_invalid_last_model_row_is_excluded():
    output = {"predict_action": np.ones((1, 32, 26)), "valid_rows": [31]}
    output["predict_action"][:, 31] = 999.0
    result = extract_action_chunk_from_response(output, {"dof_config": CFG})
    assert result.shape == (31, 20)
    assert np.all(result == 1.0)
