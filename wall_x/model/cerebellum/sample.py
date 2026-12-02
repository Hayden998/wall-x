"""Cerebellum ODE sampling on the Qwen3.5 VLA (open-loop evaluation and E1).

Same field roles as training: generated fields integrate from tau = 0 to the last scheduler
time, known fields stay clean (tau = 1), absent fields stay zero (tau = 0).  Every step reruns
the model on the full sequence with the block layout of the batch (no prefix KV cache: this is
the baseline inference path).  Row embeddings come from ``forward.embed``, the function
the training forward uses, so positions / masks / conditions are the training ones.

Parameterisation (midtrain 09-30 / 10-01): each field follows its ``s_param`` / ``r_param``
(``forward.s_param`` / ``forward.r_param``): 'v' integrates the head output, 'x' means the head
outputs x_hat and the velocity is (x_hat - z) / clamp(1 - t, 0.05).  E1 (midtrain, NFE10) is the reference setting; with
more steps the clamp leaves the last stretch unconverged, so by default a run with more than
10 steps replaces its last Euler step by the direct estimate x_hat (``last_step_xhat``).
The midtrain 2602 sampler integrates plain Euler at every NFE: compare the two stacks at
NFE > 10 with ``last_step_xhat=False``.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch

from wall_x.model.cerebellum.forward import (
    ROLE_GEN,
    ROLE_KNOWN,
    embed,
    layout_args,
    pop_cb,
    r_param,
    s_param,
)
from wall_x.model.cerebellum.rows import output_heads

X_PRED_CLAMP = 0.05
# batch keys the inner model reads through **kwargs (FlashMask / position builders)
_INNER_KWARGS = ("positional_masks",)
# the action-chunk inputs are replaced by the cb_* rows (the outer forward sets them to None)
_DROP = (
    "labels",
    "action_chunk",
    "dof_mask",
    "sample_time",
    "flow_loss_mask",
    "logits_to_keep",
)


def _inner_batch(model, batch: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(model.model.forward).parameters
    named = {
        k for k, p in params.items() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    }
    return {
        k: v
        for k, v in batch.items()
        if k not in _DROP and (k in named or k in _INNER_KWARGS)
    }


@torch.no_grad()
def sample(
    model,
    batch: dict[str, Any],
    nfe: int = 10,
    generator: torch.Generator | None = None,
    last_step_xhat: bool | None = None,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sampled rows [n_action_rows, R_max, 2, 26] in the normalized field space.

    ``model``: Qwen3_5_VLAForConditionalGeneration with the Cerebellum parameters attached;
    ``batch``: a training-format batch (cb_* tensors from the dataset_v2 epilogue).  Values of
    generated fields in ``cb_values`` are ignored (replaced by noise); known fields are kept.
    ``noise``: optional initial noise shaped like ``cb_values`` (overrides ``generator``), e.g. to
    compare batch layouts on identical noise.
    """
    batch = dict(batch)
    cb = pop_cb(batch)
    if not cb:
        raise ValueError("cerebellum sample: the batch carries no cb_* tensors")
    ap = model.action_preprocessor
    dev = batch["input_ids"].device
    x = cb["cb_values"].to(dev).float()
    dv = cb["cb_dim_valid"].to(dev).bool()
    role = cb["cb_role"].to(dev).long()
    gen = (role == ROLE_GEN).unsqueeze(-1) & dv
    known = (role == ROLE_KNOWN).unsqueeze(-1) & dv
    eps = (
        noise.to(device=dev, dtype=x.dtype)
        if noise is not None
        else torch.randn(x.shape, device=dev, dtype=x.dtype, generator=generator)
    )
    z = torch.where(gen, eps, torch.where(known, x, torch.zeros_like(x)))
    times = ap.get_inference_times(nfe, dev, torch.float32)  # nfe + 1 points, 0 .. s
    xhat_last = (nfe > 10) if last_step_xhat is None else bool(last_step_xhat)
    rp = r_param(model.config.vla_config)
    sp = s_param(model.config.vla_config)
    layout = layout_args(cb, dual=getattr(ap, "cb_dual", False))
    inner = _inner_batch(model, batch)
    for k in range(nfe):
        t = times[k]
        tau = torch.where(
            role == ROLE_KNOWN,
            torch.ones_like(role, dtype=torch.float32),
            torch.where(
                role == ROLE_GEN,
                t.expand(role.shape).float(),
                torch.zeros_like(role, dtype=torch.float32),
            ),
        )
        h, cond = embed(ap, cb, z, tau, dev)
        out = model.model(
            **inner, cb_action_embeds=h, cb_adarms_cond=cond, cb_layout=layout
        )
        v_S, out_R = output_heads(ap, out.action_embeds)
        z_S, z_R = z[:, :, 0], z[:, :, 1]
        if sp == "x":
            x_S = v_S
            v_S = (x_S - z_S) / torch.clamp(1.0 - t, min=X_PRED_CLAMP)
        else:
            x_S = z_S + (1.0 - t) * v_S
        if rp == "x":
            x_R = out_R
            v_R = (out_R - z_R) / torch.clamp(1.0 - t, min=X_PRED_CLAMP)
        else:
            x_R = z_R + (1.0 - t) * out_R
            v_R = out_R
        if k == nfe - 1 and xhat_last:
            step = torch.stack([x_S, x_R], dim=2)
        else:
            step = z + (times[k + 1] - t) * torch.stack([v_S, v_R], dim=2)
        z = torch.where(gen, step, z)
    return z
