"""Cerebellum inference contracts independent of a model checkpoint."""

import hashlib
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wall_x.inference.cerebellum.assets import load_assets
from wall_x.inference.cerebellum.decode import CerebellumDecoder
from wall_x.inference.cerebellum.serving import CerebellumServing
from wall_x.model.cerebellum.forward import layout_args
from wall_x.model.cerebellum.layout import (
    dense_from_startend,
    flow_positions,
    flow_startend,
)


def test_known_rows_cannot_see_generated_rows_or_other_blocks():
    # Two prompt keys followed by two blocks with one known and one open row.
    se = torch.zeros((1, 1, 6, 2), dtype=torch.int32)
    se[..., 0] = 6
    result = flow_startend(
        se,
        torch.tensor([2]),
        torch.tensor([0]),
        torch.tensor([[0, 0, 1, 1]]),
        torch.tensor([[True, False, True, False]]),
        torch.zeros((1, 4), dtype=torch.bool),
        torch.ones((1, 4), dtype=torch.bool),
        2,
    )
    mask = dense_from_startend(result)[0]
    assert mask[2].tolist() == [True, True, True, False, False, False]
    assert mask[3].tolist() == [True, True, True, True, False, False]
    assert mask[4].tolist() == [True, True, False, False, True, False]
    assert mask[5].tolist() == [True, True, False, False, True, True]


def test_dual_tokens_share_positions_and_absent_r_keys_are_hidden():
    cb = {
        "cb_block_id": torch.tensor([[0, 0, 0]]),
        "cb_known": torch.tensor([[True, True, False]]),
        "cb_key_hidden": torch.zeros((1, 3), dtype=torch.bool),
        "cb_row_valid": torch.ones((1, 3), dtype=torch.bool),
        "cb_pos": torch.tensor([[0, 1, 2]]),
        "cb_block_tau": torch.zeros((1, 1)),
        "cb_kind": torch.tensor([[0, 2, 3]]),
        "cb_role": torch.tensor([[[1, 0], [1, 0], [2, 2]]]),
    }
    layout = layout_args(cb, dual=True)
    assert layout["row_valid"].tolist() == [[True, False, True, False, True, True]]
    pos = torch.arange(8).expand(3, 1, 8)
    result = flow_positions(pos, torch.tensor([2]), torch.tensor([0]), layout["pos"])
    assert result[0, 0].tolist() == [0, 1, 2, 2, 3, 3, 4, 4]


def test_sampling_preserves_known_and_absent_fields(monkeypatch):
    sampler = importlib.import_module("wall_x.model.cerebellum.sample")
    monkeypatch.setattr(sampler, "layout_args", lambda cb, dual: {})
    monkeypatch.setattr(sampler, "embed", lambda ap, cb, z, tau, dev: (z, tau))
    monkeypatch.setattr(
        sampler,
        "output_heads",
        lambda ap, h: (torch.full_like(h[:, :, 0], 2), torch.full_like(h[:, :, 1], 3)),
    )

    class Inner:
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(action_embeds=kwargs["cb_action_embeds"])

        __call__ = forward

    ap = SimpleNamespace(
        cb_dual=True, get_inference_times=lambda n, d, t: torch.linspace(0, 1, n + 1)
    )
    model = SimpleNamespace(
        model=Inner(),
        action_preprocessor=ap,
        config=SimpleNamespace(
            vla_config=SimpleNamespace(cerebellum={"s_param": "x", "r_param": "x"})
        ),
    )
    values = torch.full((1, 3, 2, 26), 7.0)
    role = torch.tensor([[[1, 0], [2, 2], [0, 1]]])
    valid = torch.ones_like(values, dtype=torch.bool)
    valid[..., 25] = False
    batch = {
        "input_ids": torch.zeros((1, 6), dtype=torch.long),
        "cb_values": values,
        "cb_role": role,
        "cb_dim_valid": valid,
    }
    result = sampler.sample(model, batch, nfe=10, noise=torch.zeros_like(values))
    assert torch.all(result[0, 0, 0, :25] == 7)
    assert torch.all(result[0, 2, 1, :25] == 7)
    assert torch.all(result[0, 0, 1] == 0)
    assert torch.all(result[0, 2, 0] == 0)
    assert torch.all(result[..., 25] == 0)
    torch.testing.assert_close(result[0, 1, 0, :25], torch.full((25,), 2.0))
    torch.testing.assert_close(result[0, 1, 1, :25], torch.full((25,), 3.0))


def test_task_b_exports_master_arms_follow_tail_and_h_minus_one_commands():
    decoder = CerebellumDecoder.__new__(CerebellumDecoder)
    norm = SimpleNamespace(
        r_master=True, unnormalize_S=lambda x, off: x, unnormalize_R=lambda x, off: x
    )
    decoder._norm = lambda *args: norm
    values = np.zeros((1, 33, 2, 26))
    values[:, :, 0] = 2
    values[:, :, 1] = 3
    cb = {
        "cb_block_id": np.zeros((1, 33)),
        "cb_kind": np.full((1, 33), 3),
        "cb_row_valid": np.ones((1, 33), dtype=bool),
        "cb_offset": np.arange(33)[None],
        "cb_task": np.ones((1, 33)),
        "cb_dim_valid": np.ones_like(values, dtype=bool),
    }
    pred, valid = decoder._decode_main(
        values, cb, ["ex_normal/gripper-G"], [None], 32, 26
    )
    assert valid.tolist() == [31]
    np.testing.assert_array_equal(pred[0, :31, :20], 3)
    np.testing.assert_array_equal(pred[0, :31, 20:], 2)
    assert np.isnan(pred[0, 31, :20]).all()


def test_assets_relocate_without_mutating_saved_config_and_verify_hash(tmp_path):
    assets = tmp_path / "serving_assets"
    assets.mkdir()
    asset = assets / "stats.json"
    asset.write_text("{}")
    manifest = {
        "cb_stats_path": "/old/serving_assets/stats.json",
        "cb_stats_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
    }
    (tmp_path / "PARITY_MANIFEST.json").write_text(json.dumps(manifest))
    config = {"dataset": {"path": "/old/serving_assets/stats.json"}}
    relocated, _ = load_assets(tmp_path, config)
    assert relocated["path"] == str(asset)
    assert config["dataset"]["path"].startswith("/old/")
    asset.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="checksum"):
        load_assets(tmp_path, config)


def test_empty_think_block_is_hidden_but_action_tokens_are_not():
    class Tokenizer:
        pad_token_id = 0

        def __call__(self, text, **kwargs):
            return {"input_ids": [3, 4, 5]}

    serving = CerebellumServing.__new__(CerebellumServing)
    serving.think_mask, serving.visible_ar = True, 0.0
    ids = torch.tensor([[1, 2, 3, 4, 5, 0, 9, 9]])
    masks = serving.training_positional_masks(ids, Tokenizer(), 9)
    assert masks["ar_predict_token_positions"].tolist() == [
        [False, False, True, True, True, False, False, False]
    ]
    assert masks["padding_positions"][0, 5]


def test_unsupported_rtc_is_rejected_before_building_inputs():
    serving = CerebellumServing.__new__(CerebellumServing)
    with pytest.raises(NotImplementedError, match="RTC"):
        serving.build(np.zeros(26), "ex_normal", np.ones(26), d=1)


def test_checkpoint_audit_accepts_tied_head_and_verifies_active_statistics():
    from wall_x.inference.cerebellum.checkpoint import verify_checkpoint

    emb = torch.nn.Embedding(4, 2)
    model = SimpleNamespace(
        get_output_embeddings=lambda: emb, get_input_embeddings=lambda: emb
    )
    stats = {
        "min.ex_normal/gripper-G": torch.zeros(26),
        "delta.ex_normal/gripper-G": torch.ones(26),
    }
    normalizers = {
        kind: SimpleNamespace(state_dict=lambda: stats) for kind in ("action", "propri")
    }
    weights = {
        f"model.action_processor.normalizer_{kind}.{key}": value.clone()
        for kind in normalizers
        for key, value in stats.items()
    }
    result = SimpleNamespace(
        missing_keys=["lm_head.weight"], unexpected_keys=list(weights)
    )
    audit = verify_checkpoint(
        model, weights, result, normalizers, "ex_normal/gripper-G"
    )
    assert audit["normalizer_tensors_verified"] == 4
    weights["model.action_processor.normalizer_action.min.ex_normal/gripper-G"][0] = 1
    with pytest.raises(RuntimeError, match="disagrees"):
        verify_checkpoint(model, weights, result, normalizers, "ex_normal/gripper-G")


def test_checkpoint_audit_rejects_missing_dual_head():
    from wall_x.inference.cerebellum.checkpoint import verify_checkpoint

    emb = torch.nn.Embedding(4, 2)
    model = SimpleNamespace(
        get_output_embeddings=lambda: emb, get_input_embeddings=lambda: emb
    )
    result = SimpleNamespace(
        missing_keys=["model.action_processor.cb_out_R.weight"], unexpected_keys=[]
    )
    with pytest.raises(RuntimeError, match="cb_out_R"):
        verify_checkpoint(model, {}, result, {}, "ex_normal/gripper-G")


@pytest.mark.parametrize("shape", [(26,), (1, 26), (32, 26), (1, 32, 26)])
def test_serving_broadcast_dof_mask_is_collapsed_without_losing_disabled_axes(shape):
    from wall_x.inference.cerebellum.runtime import static_dof_mask

    row = np.ones(26, dtype=np.float32)
    row[20:] = 0
    mask = np.broadcast_to(row, shape)
    result = static_dof_mask(mask)
    np.testing.assert_array_equal(result, row.astype(bool))
    result[0] = False
    assert mask.reshape(-1, 26)[0, 0] == 1


def test_serving_dof_mask_rejects_horizon_changes_and_multiple_observations():
    from wall_x.inference.cerebellum.runtime import static_dof_mask

    mask = np.ones((1, 32, 26))
    mask[0, 1, 0] = 0
    with pytest.raises(ValueError, match="constant"):
        static_dof_mask(mask)
    with pytest.raises(ValueError, match="one observation"):
        static_dof_mask(np.ones((2, 32, 26)))


def test_plain_flow_dispatch_is_preserved_but_dual_head_cannot_use_it(monkeypatch):
    from wall_x.model.qact.qwen3_5 import modeling_qwen3_5_act as module

    cls = module.Qwen3_5_VLAForConditionalGeneration
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(vla_config=SimpleNamespace(cerebellum=None))
    monkeypatch.setattr(
        module.Qwen3_5VLAInferenceMixin,
        "generate_flow_action",
        lambda self, *args, **kwargs: ("plain", args, kwargs),
    )
    assert model.generate_flow_action(7, nfe=10) == ("plain", (7,), {"nfe": 10})
    model.config.vla_config.cerebellum = {"enabled": True}
    with pytest.raises(NotImplementedError, match="WallxModelWrapper"):
        model.generate_flow_action(7, nfe=10)
