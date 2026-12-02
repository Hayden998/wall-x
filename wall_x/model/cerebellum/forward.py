"""Cerebellum row embeddings, masks and positions for inference."""

from typing import Any

import torch

from .layout import action_spans, check, flow_positions, flow_startend
from .rows import KIND_G, embed_rows

ROLE_ABSENT, ROLE_KNOWN, ROLE_GEN = 0, 1, 2


def r_param(vla_config) -> str:
    """R-field parameterisation: ``cerebellum.r_param`` ('x' default, as midtrain; 'v' keeps the
    v-prediction head).  The flat ``cerebellum_r_param`` attribute is still honoured."""
    cfg = getattr(vla_config, "cerebellum", None)
    if isinstance(cfg, dict) and "r_param" in cfg:
        return str(cfg["r_param"])
    return str(getattr(vla_config, "cerebellum_r_param", "x"))


def s_param(vla_config) -> str:
    """S-field parameterisation: ``cerebellum.s_param`` ('x' / 'v').  Unset, S follows the model's
    ``use_x_pred`` (S is the pretrained action head: an x-pred checkpoint keeps an x-pred S head)."""
    cfg = getattr(vla_config, "cerebellum", None)
    if isinstance(cfg, dict) and "s_param" in cfg:
        return str(cfg["s_param"])
    return "x" if getattr(vla_config, "use_x_pred", False) else "v"


def pop_cb(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {k: kwargs.pop(k) for k in list(kwargs) if k.startswith("cb_")}


def embed(ap, cb: dict[str, torch.Tensor], z: torch.Tensor, tau: torch.Tensor, device):
    """Row embeddings / AdaRMS conditions for given row values ``z`` [n, R, 2, 26] and per-row
    field times ``tau`` [n, R, 2].  Shared by training (``prepare``) and sampling (``sample``)."""
    dv = cb["cb_dim_valid"].to(device).bool()
    role = cb["cb_role"].to(device).long()
    bid = cb["cb_block_id"].to(device).long().clamp(min=0)
    ctrl = cb["cb_ctrl"].to(device).long().gather(1, bid)
    return embed_rows(
        ap,
        z,
        dv,
        tau,
        role,
        cb["cb_kind"].to(device),
        cb["cb_offset"].to(device),
        cb["cb_task"].to(device),
        cb["cb_G"].to(device).float(),
        cb["cb_G_mask"].to(device),
        ctrl,
    )


def layout_args(cb: dict[str, torch.Tensor], dual: bool = False) -> dict[str, Any]:
    """Per action-token layout for the mask / position rewrite.  token_layout='dual' (rows.py): every row
    becomes two tokens with the row's block, known / hidden flags and position, so the block bounds come
    out in token units ([2s, 2e), known prefix [2s, 2u)); the R token is valid only on valid non-G rows
    whose R role is not ABSENT."""
    lay = {
        "block_id": cb["cb_block_id"],
        "known": cb["cb_known"],
        "key_hidden": cb["cb_key_hidden"],
        "row_valid": cb["cb_row_valid"],
        "pos": cb["cb_pos"],
        "n_blocks": int(cb["cb_block_tau"].shape[1]),
    }
    if dual:
        rv = cb["cb_row_valid"].bool()
        has_r = (
            rv
            & (cb["cb_kind"] != KIND_G)
            & (cb["cb_role"][..., 1].long() != ROLE_ABSENT)
        )
        for k in ("block_id", "known", "key_hidden", "pos"):
            lay[k] = lay[k].repeat_interleave(2, dim=1)
        lay["row_valid"] = torch.stack([rv, has_r], dim=-1).flatten(1)
    return lay


def _action_rows(action_mask: torch.Tensor, n_rows: int) -> torch.Tensor:
    """Batch rows carrying action tokens, in order.  Their number (the cb rows) is known on the host,
    so a stable sort yields them without the dynamic-size nonzero and its host sync: the mask and
    position rewrites run after the vision tower is queued, where a sync stalls the launch queue."""
    has = action_mask.any(dim=1)
    check(
        has.sum() == n_rows,
        "cerebellum: the batch rows carrying action tokens do not match the cb rows",
    )
    return torch.argsort((~has).to(torch.int8), stable=True)[:n_rows]


def apply_mask(
    startend: torch.Tensor, action_mask: torch.Tensor, lay: dict[str, Any]
) -> torch.Tensor:
    dev = startend.device
    rows = _action_rows(action_mask, int(lay["block_id"].shape[0]))
    R = int(lay["block_id"].shape[1])
    starts = action_spans(action_mask, rows, R)
    return flow_startend(
        startend,
        starts,
        rows,
        lay["block_id"].to(dev),
        lay["known"].to(dev),
        lay["key_hidden"].to(dev),
        lay["row_valid"].to(dev),
        lay["n_blocks"],
    )


def apply_positions(
    position_ids: torch.Tensor, action_mask: torch.Tensor, lay: dict[str, Any]
) -> torch.Tensor:
    dev = position_ids.device
    rows = _action_rows(action_mask, int(lay["block_id"].shape[0]))
    R = int(lay["block_id"].shape[1])
    starts = action_spans(action_mask, rows, R)
    return flow_positions(position_ids, starts, rows, lay["pos"].to(dev))
