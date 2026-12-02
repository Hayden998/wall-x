"""Batch the Cerebellum rows of several samples into padded tensors (CPU, collate time).

Ported from x2robot_dataset (v1) ``cerebellum/collate.py`` at 1e03b53 (wallx_2602_sf_pushi).
Changes for 2609: element validity comes from the per-channel ``s_dim_ok`` / ``r_dim_ok``
masks of ``fetch.build_base_arrays`` (a known residual row keeps its valid channels, an
unlabeled generated element is simply unsupervised instead of raising in the worker); the
block count K is the batch maximum (adaptive K); a sample without blocks is all padding.

Per sample the processor provides (see fetch.build_base_arrays / build_g):
    S [B_rows,26], R [B_rows,26] raw physical values, row_valid, r_ok,
    n_hist, n_fut, G [39], G_mask [39], ctrl_id, anchor raw arm poses.
Here we sample blocks, lay out rows, normalize, and stack.

Output keys (all prefixed cb_), R_max = max rows in the batch, K = blocks per sample:
    cb_values     [B, R_max, 2, 26] float32  clean normalized values (0 where absent/pad)
    cb_role       [B, R_max, 2]     int8     ROLE_* per field (ABSENT for pad rows)
    cb_dim_valid  [B, R_max, 2, 26] bool     supported & valid per element
    cb_label      [B, R_max, 2, 26] bool     label available (for generated elements)
    cb_row_valid  [B, R_max]        bool     real row (not padding)
    cb_block_id   [B, R_max]        int16    block index (-1 pad)
    cb_kind       [B, R_max]        int8     KIND_*
    cb_offset     [B, R_max]        int16    physical offset i
    cb_pos        [B, R_max]        int16    position offset in the flow range
    cb_known      [B, R_max]        bool     row in the block's fully known prefix
    cb_key_hidden [B, R_max]        bool     random prefix drop
    cb_task       [B, R_max]        int8
    cb_block_tau  [B, K] float32 ; cb_block_weight [B, K] float32 ; cb_block_task/H/L/d/pin [B, K] int8
    cb_G          [B, 39] float32 normalized ; cb_G_mask [B, 39] bool ; cb_ctrl [B, K] int8
    cb_S_raw / cb_R_raw [B, B_rows, 26] float32 ; cb_base_valid/cb_base_r_ok [B, B_rows] bool
    cb_base_s_dim_ok / cb_base_r_dim_ok [B, B_rows, 26] bool   per-channel validity of the base rows
    cb_anchor     [B, 2, 10] float32   raw anchor follow pose per arm (pos3, rot6 rows, grip1)
"""

from dataclasses import replace

import numpy as np
import torch

from wall_x.inference.cerebellum.data.blocks import (
    KIND_G,
    PIN_NONE,
    ROLE_ABSENT,
    ROLE_GEN,
    ROLE_KNOWN,
    TASK_B,
    BlockSpec,
    CerebellumBlockConfig,
    gather_values,
    layout_rows,
    sample_blocks,
)
from wall_x.inference.cerebellum.data.codec import ARM_SLICES, FIELD_DIM, TAIL_SLICE
from wall_x.inference.cerebellum.data.fetch import CTRL_IDS

CB_OUTPUT_KEYS = frozenset(
    {
        "cb_values",
        "cb_role",
        "cb_dim_valid",
        "cb_label",
        "cb_row_valid",
        "cb_block_id",
        "cb_kind",
        "cb_offset",
        "cb_pos",
        "cb_known",
        "cb_key_hidden",
        "cb_task",
        "cb_block_tau",
        "cb_block_weight",
        "cb_block_task",
        "cb_block_H",
        "cb_block_L",
        "cb_block_d",
        "cb_block_pin",
        "cb_G",
        "cb_G_mask",
        "cb_G_raw",
        "cb_ctrl_id",
        "cb_ctrl",
        "cb_S_raw",
        "cb_R_raw",
        "cb_base_valid",
        "cb_base_r_ok",
        "cb_base_s_dim_ok",
        "cb_base_r_dim_ok",
        "cb_anchor",
    }
)


def _arm_dim_mask():
    m = np.zeros(FIELD_DIM, dtype=bool)
    m[ARM_SLICES["left"]] = True
    m[ARM_SLICES["right"]] = True
    return m


ARM_DIMS = _arm_dim_mask()
TAIL_DIMS = np.zeros(FIELD_DIM, dtype=bool)
TAIL_DIMS[TAIL_SLICE] = True
# S: arms + the absolute tail (cerebellum.tail; a payload's s_dim_ok is False on the tail when the tail
# is off or has no statistics); R: arms only (the tail R is off, user 09-30)
S_DIMS = ARM_DIMS | TAIL_DIMS


def eval_block_spec(
    cfg: CerebellumBlockConfig, sample, task=TASK_B, H=16, L=None, d=0, pin=PIN_NONE
):
    """Deterministic single block for evaluation / E1 (no random sampling).

    L defaults to the available history (capped at L_max); H is capped at the
    available future rows; d counts committed rows from row 0.
    """
    L = min(cfg.L_max if L is None else L, sample["n_hist"])
    H = min(H, sample["n_fut"])
    if H < 1:
        return []  # no valid future row: the sample carries no block
    return [
        BlockSpec(task=task, H=H, L=L, d=min(d, H - 1), pin=pin, tau=0.0, weight=1.0)
    ]


def _master_only_roles(layout_role, offset, valid_row):
    """Role of the S slot under r_repr=master_only, where it carries M = S composed with R.

    M is an input only where BOTH S and R are inputs of the block layout; it is generated wherever either one is
    generated, and a current / future row whose R is absent (task A, the last row) is generated too, since the
    command there is not observable.  History rows with R absent stay absent: the dual-head arms see only S there,
    so giving M would hand the single head the residual history as well.  Taking the S role alone (f32b487) leaked
    the current command M_0 as a known input (task A / B / C row 0, task C rows i >= d), found by the 2602 midtrain
    10-02 for the same port (ad3792a).
    """
    rs, rr = layout_role[:, 0], layout_role[:, 1]
    m = np.full(len(rs), ROLE_ABSENT, dtype=layout_role.dtype)
    m[(rs == ROLE_KNOWN) & (rr == ROLE_KNOWN)] = ROLE_KNOWN
    m[(rs == ROLE_KNOWN) & (rr == ROLE_ABSENT) & (offset >= 0)] = ROLE_GEN
    m[(rs == ROLE_GEN) | (rr == ROLE_GEN)] = ROLE_GEN
    m[rs == ROLE_ABSENT] = ROLE_ABSENT
    m[~valid_row] = ROLE_ABSENT
    return m


def _normalized(s, normalizer, offsets):
    """Per-sample normalized S / R: precomputed by ``sample_payload`` (mixed embodiments)
    or, for single-normalizer batches, computed here."""
    if "S_n" in s:
        return s["S_n"], s["R_n"]
    if normalizer is None:
        raise ValueError(
            "cerebellum: payload is not normalized and no batch normalizer was given"
        )
    return normalizer.normalize_S(s["S"], offsets), normalizer.normalize_R(s["R"])


def collate_cerebellum(
    samples,
    normalizer,
    cfg: CerebellumBlockConfig,
    rng,
    s_dim_valid=None,
    fixed_specs=None,
    specs_are_eval=True,
):
    """samples: list of dicts from the processor (see module doc).

    s_dim_valid: optional [B, 26] per-sample S dim validity from the 2602 dof_mask.  The S tail
        (dims 20..25) is labeled / fed only where the payload's per-channel s_dim_ok vouches for it;
        the R tail is always excluded.
    fixed_specs: optional list (per sample) of BlockSpec lists to use instead of
        random sampling.  ``specs_are_eval=True`` (evaluation / E1) disables the random
        prefix drop; ``False`` keeps it (training specs drawn earlier, e.g. by the epilogue
        before tokenization so the text carries the right number of action tokens).
    """
    Bn = len(samples)
    offsets = np.arange(-cfg.L_max, cfg.H_max + 1)
    per = []
    for b, s in enumerate(samples):
        if fixed_specs is not None:
            specs = fixed_specs[b]
            if specs_are_eval:
                rows = layout_rows(
                    np.random.default_rng(0),
                    replace(cfg, random_prefix_drop_prob=0.0),
                    specs,
                )
            else:
                rows = layout_rows(rng, cfg, specs)
            S_n, R_n = _normalized(s, normalizer, offsets)
            per.append((specs, rows, gather_values(rows, S_n, R_n)))
            continue
        n_r = int(
            s["r_ok"][cfg.L_max :].cumprod().sum()
        )  # contiguous R labels from row 0
        specs = sample_blocks(rng, cfg, s["n_hist"], s["n_fut"], n_r)
        rows = layout_rows(rng, cfg, specs)
        S_n, R_n = _normalized(s, normalizer, offsets)
        vals = gather_values(rows, S_n, R_n)
        per.append((specs, rows, vals))
    K = max([1] + [len(sp) for sp, _, _ in per])
    R_max = max([1] + [len(r.block_id) for _, r, _ in per])

    out = {
        "cb_values": np.zeros((Bn, R_max, 2, FIELD_DIM), np.float32),
        "cb_role": np.zeros((Bn, R_max, 2), np.int8),
        "cb_dim_valid": np.zeros((Bn, R_max, 2, FIELD_DIM), bool),
        "cb_label": np.zeros((Bn, R_max, 2, FIELD_DIM), bool),
        "cb_row_valid": np.zeros((Bn, R_max), bool),
        "cb_block_id": np.full((Bn, R_max), -1, np.int16),
        "cb_kind": np.zeros((Bn, R_max), np.int8),
        "cb_offset": np.zeros((Bn, R_max), np.int16),
        "cb_pos": np.zeros((Bn, R_max), np.int16),
        "cb_known": np.zeros((Bn, R_max), bool),
        "cb_key_hidden": np.zeros((Bn, R_max), bool),
        "cb_task": np.zeros((Bn, R_max), np.int8),
        "cb_block_tau": np.zeros((Bn, K), np.float32),
        "cb_block_weight": np.zeros((Bn, K), np.float32),
        "cb_block_task": np.zeros((Bn, K), np.int8),
        "cb_block_H": np.zeros((Bn, K), np.int8),
        "cb_block_L": np.zeros((Bn, K), np.int8),
        "cb_block_d": np.zeros((Bn, K), np.int8),
        "cb_block_pin": np.zeros((Bn, K), np.int8),
        "cb_G": np.zeros((Bn, 39), np.float32),
        "cb_G_mask": np.zeros((Bn, 39), bool),
        "cb_G_raw": np.zeros((Bn, 39), np.float32),
        "cb_ctrl_id": np.zeros((Bn,), np.int8),
        "cb_ctrl": np.zeros((Bn, K), np.int8),
        "cb_S_raw": np.zeros((Bn, cfg.base_rows, FIELD_DIM), np.float32),
        "cb_R_raw": np.zeros((Bn, cfg.base_rows, FIELD_DIM), np.float32),
        "cb_base_valid": np.zeros((Bn, cfg.base_rows), bool),
        "cb_base_r_ok": np.zeros((Bn, cfg.base_rows), bool),
        "cb_base_s_dim_ok": np.zeros((Bn, cfg.base_rows, FIELD_DIM), bool),
        "cb_base_r_dim_ok": np.zeros((Bn, cfg.base_rows, FIELD_DIM), bool),
        "cb_anchor": np.zeros((Bn, 2, 10), np.float32),
    }
    for b, ((specs, rows, vals), s) in enumerate(zip(per, samples)):
        n = len(rows.block_id)
        base = rows.base_row
        is_sr = rows.kind != KIND_G
        role = rows.role.copy()
        # per-element validity of the base rows (row-level flags for payloads without them)
        s_el = np.zeros((n, FIELD_DIM), bool)
        r_el = np.zeros((n, FIELD_DIM), bool)
        if "s_dim_ok" in s:
            s_el[is_sr] = s["s_dim_ok"][base[is_sr]]
            r_el[is_sr] = s["r_dim_ok"][base[is_sr]]
        else:  # row-level flags: arms only (no tail vouching)
            s_el[is_sr] = s["row_valid"][base[is_sr]][:, None] & ARM_DIMS[None, :]
            r_el[is_sr] = s["r_ok"][base[is_sr]][:, None]
        # rows whose frame is invalid can never be inputs or targets
        valid_row = np.ones(n, bool)
        valid_row[is_sr] = s["row_valid"][base[is_sr]]
        role[~valid_row] = ROLE_ABSENT
        # a residual without any genuine channel is never an input: known -> absent
        r_any = (r_el & ARM_DIMS[None, :]).any(-1)
        role[(role[:, 1] != ROLE_GEN) & ~r_any, 1] = ROLE_ABSENT
        drop = bool(
            s.get("drop_residual", False)
        )  # r_repr=master_only: no R field in any row
        if drop:
            role[:, 0] = _master_only_roles(rows.role, rows.offset, valid_row)
            role[:, 1] = ROLE_ABSENT
        sdv = S_DIMS if s_dim_valid is None else (S_DIMS & s_dim_valid[b].astype(bool))
        label = np.zeros((n, 2, FIELD_DIM), bool)
        label[:, 0] = s_el & sdv[None, :]
        label[:, 1] = (r_el & ARM_DIMS[None, :]) & (not drop)
        # an element is an input (known) or a target (generate) only where it has a value;
        # generated elements without a label are left unsupervised
        dim_valid = label & (role != ROLE_ABSENT)[:, :, None]
        vals = np.where(dim_valid, vals, 0.0)
        out["cb_values"][b, :n] = vals
        out["cb_role"][b, :n] = role
        out["cb_dim_valid"][b, :n] = dim_valid
        out["cb_label"][b, :n] = label
        out["cb_row_valid"][b, :n] = True
        out["cb_block_id"][b, :n] = rows.block_id
        out["cb_kind"][b, :n] = rows.kind
        out["cb_offset"][b, :n] = rows.offset
        out["cb_pos"][b, :n] = rows.pos
        if drop:  # known prefix as if R had been absent from the start: rows before the first generated element
            gen = (role == ROLE_GEN).any(-1)
            known = np.zeros(n, bool)
            for k in np.unique(rows.block_id[rows.block_id >= 0]):
                idx = np.nonzero(rows.block_id == k)[0]
                known[idx] = np.cumsum(gen[idx]) == 0
            out["cb_known"][b, :n] = known
        else:
            out["cb_known"][b, :n] = rows.known_prefix
        out["cb_key_hidden"][b, :n] = rows.key_hidden
        out["cb_task"][b, :n] = rows.task
        for k, sp in enumerate(specs):
            out["cb_block_tau"][b, k] = sp.tau
            out["cb_block_weight"][b, k] = sp.weight
            out["cb_block_task"][b, k] = sp.task
            out["cb_block_H"][b, k] = sp.H
            out["cb_block_L"][b, k] = sp.L
            out["cb_block_d"][b, k] = sp.d
            out["cb_block_pin"][b, k] = sp.pin
            out["cb_ctrl"][b, k] = (
                CTRL_IDS["unknown"] if sp.ctrl_unknown else s["ctrl_id"]
            )
        out["cb_G"][b] = (
            s["G_n"]
            if "G_n" in s
            else np.where(s["G_mask"], normalizer.normalize_G(s["G"]), 0.0)
        )
        out["cb_G_mask"][b] = s["G_mask"]
        out["cb_G_raw"][b] = s["G"]
        out["cb_ctrl_id"][b] = s["ctrl_id"]
        out["cb_S_raw"][b] = s["S"]
        out["cb_R_raw"][b] = s["R"]
        out["cb_base_valid"][b] = s["row_valid"]
        out["cb_base_r_ok"][b] = s["r_ok"]
        if "s_dim_ok" in s:  # per-channel validity (E1 rebuilds blocks from it)
            out["cb_base_s_dim_ok"][b] = s["s_dim_ok"]
            out["cb_base_r_dim_ok"][b] = s["r_dim_ok"]
        out["cb_anchor"][b] = s["anchor"]
    return {k: torch.from_numpy(v) for k, v in out.items()}
