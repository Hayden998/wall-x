"""Positions and FlashMask columns of the Cerebellum flow rows (Qwen3.5 path).

The data side (dataset_v2 wallx epilogue, cerebellum_layout) gives every action row exactly
R_max ``<|action|>`` tokens, one contiguous span; flow row j of an action row is its j-th action
token, described by the compact ``cb_*`` tensors ([n_action, R_max]).  The existing mask builder
still produces the prefix part (causal prefix, hidden AR / state tokens, padding); these helpers
only rewrite the flow rows:

* positions: flow row j of action row b sits at ``base_b + cb_pos[b, j]`` on all three mrope lanes,
  base_b = the position the builder gave the first flow token (after its AR shift), so blocks
  share positions and the per-block RTC gap is already inside ``cb_pos``;
* FlashMask (key j visible to query i iff UTE[j] <= i < LTS[j]): for a block spanning rows [s, e)
  with fully known prefix [s, u)
      known key         UTE = s, LTS = e   (u when the key is hidden by the random prefix drop)
      open key          UTE = u, LTS = e
      padding row       UTE = S, LTS = 0   (invisible)
  offset by the row's first action index.  Blocks never see each other; known rows never see
  open rows.  Prefix keys keep their columns (visible to every later query).
"""

from __future__ import annotations

import torch


def check(cond: torch.Tensor, msg: str) -> None:
    """Assert a 0-dim bool tensor without a host sync on CUDA (the error surfaces asynchronously);
    on CPU it raises ValueError at once."""
    if cond.is_cuda:
        torch._assert_async(cond, msg)
    elif not bool(cond):
        raise ValueError(msg)


def action_spans(
    action_mask: torch.Tensor, action_rows: torch.Tensor, n_rows: int
) -> torch.Tensor:
    """First action index of each action row; checks one contiguous span of ``n_rows`` tokens."""
    am = action_mask[action_rows].bool()
    counts = am.sum(dim=1)
    check(
        (counts == n_rows).all(),
        f"cerebellum: action rows do not carry {n_rows} action tokens each",
    )
    S = am.shape[1]
    ar = torch.arange(S, device=am.device).expand_as(am)
    first = torch.where(am, ar, torch.full_like(ar, S)).min(dim=1).values
    last = torch.where(am, ar, torch.full_like(ar, -1)).max(dim=1).values
    check(
        ((last - first + 1) == n_rows).all(),
        "cerebellum: action tokens of a row are not one contiguous span",
    )
    return first


def flow_positions(
    position_ids: torch.Tensor,
    starts: torch.Tensor,
    action_rows: torch.Tensor,
    cb_pos: torch.Tensor,
) -> torch.Tensor:
    """position_ids [L, B, S] (mrope lanes) -> copy with flow rows at base + cb_pos."""
    out = position_ids.clone()
    n, R = cb_pos.shape
    idx = starts[:, None] + torch.arange(R, device=starts.device)[None, :]  # [n, R]
    rows = action_rows[:, None].expand(n, R)
    base = position_ids[:, action_rows, starts]  # [L, n]
    out[:, rows, idx] = base[:, :, None] + cb_pos.to(position_ids.dtype)[None]
    return out


def block_bounds(block_id: torch.Tensor, known: torch.Tensor, n_blocks: int):
    """Per-row block start s, end e and known end u (relative row indices), [n, R] each."""
    n, R = block_id.shape
    dev = block_id.device
    r = torch.arange(R, device=dev).unsqueeze(0).expand(n, R)
    safe = block_id.clamp(min=0).long()
    big = torch.full((n, n_blocks), R, device=dev, dtype=torch.long)
    valid = block_id >= 0
    s_blk = big.clone().scatter_reduce(1, safe, torch.where(valid, r, R), reduce="amin")
    e_blk = torch.zeros((n, n_blocks), device=dev, dtype=torch.long).scatter_reduce(
        1, safe, torch.where(valid, r + 1, 0), reduce="amax"
    )
    open_row = valid & ~known
    u_blk = big.clone().scatter_reduce(
        1, safe, torch.where(open_row, r, R), reduce="amin"
    )
    u_blk = torch.minimum(u_blk, e_blk)
    return s_blk.gather(1, safe), e_blk.gather(1, safe), u_blk.gather(1, safe)


def flow_startend(
    startend: torch.Tensor,
    starts: torch.Tensor,
    action_rows: torch.Tensor,
    block_id: torch.Tensor,
    known: torch.Tensor,
    key_hidden: torch.Tensor,
    row_valid: torch.Tensor,
    n_blocks: int,
) -> torch.Tensor:
    """startend [B, 1, S, 2] = (LTS, UTE) -> copy with the flow-row columns rewritten."""
    out = startend.clone()
    S = startend.shape[2]
    n, R = block_id.shape
    s, e, u = block_bounds(block_id, known.bool(), n_blocks)
    off = starts[:, None].long()
    kn = known.bool()
    lts = torch.where(kn, torch.where(key_hidden.bool(), u, e), e) + off
    ute = torch.where(kn, s, u) + off
    rv = row_valid.bool() & (block_id >= 0)
    lts = torch.where(rv, lts, torch.zeros_like(lts))
    ute = torch.where(rv, ute, torch.full_like(ute, S))
    cols = off + torch.arange(R, device=starts.device)[None, :]
    rows = action_rows[:, None].expand(n, R)
    out[rows, 0, cols, 0] = lts.to(out.dtype)
    out[rows, 0, cols, 1] = ute.to(out.dtype)
    return out


def dense_from_startend(startend: torch.Tensor) -> torch.Tensor:
    """[B, 1, S, 2] -> dense visibility [B, S(query), S(key)] bool (tests)."""
    LTS = startend[:, 0, :, 0].long()
    UTE = startend[:, 0, :, 1].long()
    S = LTS.shape[1]
    q = torch.arange(S, device=LTS.device).view(1, S, 1)
    return (q >= UTE.unsqueeze(1)) & (q < LTS.unsqueeze(1))
