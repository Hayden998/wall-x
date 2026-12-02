"""Synchronous dual-head inference using the standard Wall-X model wrapper."""

import numpy as np
import torch


def static_dof_mask(value):
    """Collapse a single observation's broadcast horizon mask to one DOF row."""
    mask = np.asarray(value, dtype=bool)
    if (
        mask.ndim not in (1, 2, 3)
        or mask.shape[-1] != 26
        or mask.size == 0
        or (mask.ndim == 3 and mask.shape[0] != 1)
    ):
        raise ValueError("Cerebellum requires a 26D DOF mask for one observation")
    rows = mask.reshape(-1, 26)
    if not np.all(rows == rows[0]):
        raise ValueError("Cerebellum requires a constant DOF mask across the horizon")
    return rows[0].copy()


@torch.inference_mode()
def infer_cerebellum(wrapper, observation, instruction):
    cb = wrapper.cb
    rs = observation["robot_state_action_data"]
    state = np.asarray(rs.agent_pos, dtype=np.float64).reshape(-1).copy()
    masks = static_dof_mask(rs.dof_mask)
    if state.shape != (26,) or masks.shape != (26,):
        raise ValueError("Cerebellum requires 26D state and DOF mask")
    if not np.isfinite(state[masks]).all():
        raise ValueError("Cerebellum state contains non-finite values on a valid DOF")
    if wrapper.norm_key.split("/")[0] == "ex_normal":
        masks[21] = False
        state[21] = 0.0
        rs.save_state_data_with_key(state[20:23], "velocity_decomposed")
    rs.dof_mask = masks.astype(np.float32)
    history = observation.get("cerebellum", {}) or {}
    if not isinstance(history, dict):
        raise TypeError("cerebellum must be a mapping")
    allowed = {"hist_follow", "hist_cmd", "ctrl_id", "init_noise", "control_context"}
    unknown = set(history) - allowed
    if unknown:
        raise ValueError(f"Unknown Cerebellum request fields: {sorted(unknown)}")
    hf, hm = history.get("hist_follow"), history.get("hist_cmd")
    if hf is not None:
        hf, hm = np.asarray(hf, dtype=np.float64), np.asarray(hm, dtype=np.float64)
        if hf.ndim != 2 or hm.shape != hf.shape or hf.shape[1] != 26:
            raise ValueError("hist_follow and hist_cmd must be [L,26] model-space rows")
    L = 0 if hf is None else len(hf)
    prefix, postfix = wrapper._action_prompt(observation, instruction)
    prefix, postfix = cb.expand_prompt(prefix, postfix, L)
    model_input = wrapper.construct_model_input([observation], [prefix], [postfix])
    token_id = wrapper.processor.tokenizer.convert_tokens_to_ids("<|action|>")
    model_input["positional_masks"] = cb.training_positional_masks(
        model_input["input_ids"], wrapper.processor.tokenizer, token_id
    )
    from . import control_context

    default_context = getattr(wrapper, "_cb_control_context", None)
    context = control_context.resolve(
        {"control_context": history["control_context"]}
        if "control_context" in history
        else {},
        default_context,
    )

    tensors = cb.build(
        state,
        wrapper.norm_dataset_key,
        masks,
        hist_follow=hf,
        hist_cmd=hm,
        ctrl_id=history.get("ctrl_id"),
        control_context=context,
    )
    shape = (1, wrapper.config.action_horizon, wrapper.config.action_dim)
    if history.get("init_noise") is not None:
        noise = torch.as_tensor(history["init_noise"], dtype=torch.float32)
        if tuple(noise.shape) != shape or not torch.isfinite(noise).all():
            raise ValueError(f"init_noise must be finite with shape {shape}")
    else:
        noise = torch.randn(shape, dtype=torch.float32)
    with wrapper._inference_autocast():
        out = cb.gen(
            model_input,
            tensors,
            noise,
            wrapper.config.action_horizon,
            wrapper.config.action_dim,
        )
    out["robot_state_action_data"] = rs
    # Only valid command rows enter interpolation / robot serialization.
    valid = int(out["valid_rows"][0])
    rs.save_action_data(out["predict_action"][:, :valid])
    return out
