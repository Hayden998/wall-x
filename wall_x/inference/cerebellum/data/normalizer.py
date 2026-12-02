"""ControlNormalizer: per-field normalization for the Cerebellum layer (numpy).

Ported from x2robot_dataset (v1) ``cerebellum/normalizer.py`` at 1e03b53 (wallx_2602_sf_pushi).
Change: the span floors are a constructor argument (``floors``); the default keeps the 2602
values so the two stacks agree bit for bit, and 2609 configs set the decided floors (the
+1-step row-6D diagonal spans only 0.003-0.018, so a 1e-3 floor barely acts there).

    N(x)    = 2 (x - lo) / max(span, floor) - 1        (never clamped)
    N^-1(z) = (z + 1) / 2 * max(span, floor) + lo

* ΔS (Follow): one statistics row per SIGNED offset (history -4..-1, future
  1..32). Offset 0 (the anchor itself, always the identity pose) reuses the +1
  row: it is a known condition with a constant value, never a generation target.
* R (Residual): ONE fixed row shared by every offset (history/committed/future).
* History rows (``history="mirror"``, 2609 decision 09-30): the -k row is derived from the +k
  row instead of its own statistics, assuming ΔS(-k) is distributed like ΔS(+k)^-1:
  position and gripper delta negate (lo' = -(lo + span)); row-6D of R^T = [R00, R10, R20, R01,
  R11, R21], so elements 0 / 4 are kept, 1 <-> 3 swap (exact) and 2 / 5 negate (small-angle
  R20 ~ -R02, R21 ~ -R12).  ``"independent"`` (default) uses the -k rows of the file.
* Gripper columns under ``grip_repr != "delta"`` (codec.GRIP_REPRS): an absolute column (S in
  s_abs_*, R in s_abs_r_abs) uses the absolute gripper statistics of the proprioception
  normalizer for every offset (``master_{side}_gripper``, else ``follow_{side}_gripper`` for
  data without a master such as UMI) -- the scale of the old head's gripper column.
* Tail S (mobile embodiments, ``tail_stats``): absolute velocity / height / head, one row
  for every offset (the values are absolute, their distribution does not depend on the
  offset); without tail statistics the tail stays masked (``S_has_stats``).
* G (context): absolute follow anchors of both arms use the global follow
  absolute statistics (same source as the proprioception string); model_dt has
  a fixed range; uncalibrated slots are masked by the caller.

Container layout (26): left pos3 | left rot6 | left grip1 | right pos3 |
right rot6 | right grip1 | tail 6 (vel/height/head: lo 0, span 1, always masked).
"""

import json

import numpy as np

from wall_x.inference.cerebellum.data.codec import TAIL_SLICE, grip_flags
from wall_x.inference.cerebellum.data.tail import DEFAULT_TAIL_KEYS, tail_statistics

S_KEYS = [
    (slice(0, 3), "cerebellum_follow_left_ee_pos_body"),
    (slice(3, 9), "cerebellum_follow_left_ee_rot6d_body"),
    (slice(9, 10), "cerebellum_follow_left_gripper_delta"),
    (slice(10, 13), "cerebellum_follow_right_ee_pos_body"),
    (slice(13, 19), "cerebellum_follow_right_ee_rot6d_body"),
    (slice(19, 20), "cerebellum_follow_right_gripper_delta"),
]
R_KEYS = [
    (slice(0, 3), "cerebellum_residual_left_ee_pos_tool"),
    (slice(3, 9), "cerebellum_residual_left_ee_rot6d_tool"),
    (slice(9, 10), "cerebellum_residual_left_gripper"),
    (slice(10, 13), "cerebellum_residual_right_ee_pos_tool"),
    (slice(13, 19), "cerebellum_residual_right_ee_rot6d_tool"),
    (slice(19, 20), "cerebellum_residual_right_gripper"),
]
# G: 39 = left anchor 10 | right anchor 10 | dual-arm relation 9 | base extrinsic 9 | model_dt 1
G_DIM = 39
G_ANCHOR_KEYS = [
    (slice(0, 3), "follow_left_ee_cartesian_pos"),
    (slice(3, 9), "follow_left_ee_rotation_6D"),
    (slice(9, 10), "follow_left_gripper"),
    (slice(10, 13), "follow_right_ee_cartesian_pos"),
    (slice(13, 19), "follow_right_ee_rotation_6D"),
    (slice(19, 20), "follow_right_gripper"),
]
G_DT_SLICE = slice(38, 39)
G_UNCALIBRATED_SLICE = slice(20, 38)

# Default span floors per value type (physical units: m, rot6d element, gripper unit).
FLOOR = {"pos": 1e-3, "rot": 1e-3, "grip": 1e-3}
HISTORY_MODES = ("independent", "mirror")
# row-6D of R^T from row-6D of R: (source element, negate?)
_ROT6D_INVERSE = ((0, False), (3, False), (2, True), (1, False), (4, False), (5, True))


def _neg(lo, span):
    return -(lo + span), span


def _mirror_block(lo, span, width, grip_delta=True):
    """Statistics of ΔS(+k)^-1 for one field block, from the +k row (lo, span: [width])."""
    lo, span = np.array(lo, dtype=np.float64), np.array(span, dtype=np.float64)
    if width == 6:
        out_lo, out_span = np.empty(6), np.empty(6)
        for j, (src, neg) in enumerate(_ROT6D_INVERSE):
            a, b = _neg(lo[src], span[src]) if neg else (lo[src], span[src])
            out_lo[j], out_span[j] = a, b
        return out_lo, out_span
    if width == 1 and not grip_delta:
        return lo, span
    return _neg(lo, span)


def _floor_for(sl, floors=None):
    f = FLOOR if floors is None else {**FLOOR, **floors}
    width = sl.stop - sl.start
    return f["pos"] if width == 3 else f["rot"] if width == 6 else f["grip"]


def _pava_nondecreasing(y):
    """Pool Adjacent Violators Algorithm (L2 isotonic regression) for a 1D array (non-decreasing)."""
    blocks = [[float(v), 1] for v in np.asarray(y, dtype=np.float64).reshape(-1)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] / blocks[i][1] > blocks[i + 1][0] / blocks[i + 1][1]:
            blocks[i][0] += blocks[i + 1][0]
            blocks[i][1] += blocks[i + 1][1]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(len(y), dtype=np.float64)
    idx = 0
    for s, c in blocks:
        out[idx : idx + c] = s / c
        idx += c
    return out


def _smooth_monotone_1d(y, n_passes=4):
    """Monotone non-decreasing smoothing via PAVA + zero-phase [0.25, 0.5, 0.25] filtering."""
    hm = _pava_nondecreasing(y)
    for _ in range(int(n_passes)):
        if len(hm) < 3:
            break
        nxt = hm.copy()
        nxt[1:-1] = 0.25 * hm[:-2] + 0.5 * hm[1:-1] + 0.25 * hm[2:]
        hm = _pava_nondecreasing(nxt)
    return hm


def _smooth_1d(y, n_passes=2):
    """Zero-phase [0.25, 0.5, 0.25] interior smoothing without directional monotonicity constraint."""
    hm = np.asarray(y, dtype=np.float64).reshape(-1).copy()
    for _ in range(int(n_passes)):
        if len(hm) < 3:
            break
        nxt = hm.copy()
        nxt[1:-1] = 0.25 * hm[:-2] + 0.5 * hm[1:-1] + 0.25 * hm[2:]
        hm = nxt
    return hm


def _smooth_along_offsets(
    vals, offsets, min_val, monotone_from_zero=True, smooth_passes=4
):
    """Smooth per-offset positive scale array ``vals`` [N, D] along signed ``offsets`` [N]."""
    out = np.maximum(np.asarray(vals, dtype=np.float64).copy(), min_val)
    if offsets is None or len(offsets) <= 1 or int(smooth_passes) <= 0:
        return out
    offs = np.asarray(offsets, dtype=np.int64).reshape(-1)
    # Future / anchor branch (o >= 0): strictly non-decreasing as offset grows 0 -> 1 -> ... -> H_max
    pos_idx = np.nonzero(offs >= 0)[0]
    if len(pos_idx) > 1:
        order = pos_idx[np.argsort(offs[pos_idx])]
        for d in range(out.shape[1]):
            out[order, d] = np.maximum(
                _smooth_monotone_1d(out[order, d], n_passes=smooth_passes), min_val
            )
    # History branch (o < 0)
    neg_idx = np.nonzero(offs < 0)[0]
    if len(neg_idx) > 1:
        if monotone_from_zero:
            # S: anchor is 0, so amplitude grows monotonically with |o| (-1 -> -2 -> -3 -> -4)
            order = neg_idx[np.argsort(np.abs(offs[neg_idx]))]
            for d in range(out.shape[1]):
                out[order, d] = np.maximum(
                    _smooth_monotone_1d(out[order, d], n_passes=smooth_passes), min_val
                )
        else:
            # M: servo tracking lag minimum lies inside history (-2/-3), smooth without forcing monotone sign
            order = neg_idx[np.argsort(offs[neg_idx])]
            for d in range(out.shape[1]):
                out[order, d] = np.maximum(
                    _smooth_1d(out[order, d], n_passes=min(int(smooth_passes), 2)),
                    min_val,
                )
    return out


def _zero_center_pose_rows(
    lo, span, width, floor, offsets=None, monotone_from_zero=True, smooth_passes=4
):
    """Zero-centered symmetric normalization for relative pos [0:3] and rot6d off-diagonals [1,2,3,5],
    and +1.0 upper-anchored normalization for rot6d diagonals [0,4], with cross-offset monotone smoothing."""
    lo = np.asarray(lo, dtype=np.float64)
    span = np.asarray(span, dtype=np.float64)
    hi = lo + span
    floor = float(floor)
    if width == 3:
        half = np.maximum(np.maximum(np.abs(lo), np.abs(hi)), 0.5 * floor)
        half = _smooth_along_offsets(
            half,
            offsets,
            0.5 * floor,
            monotone_from_zero=monotone_from_zero,
            smooth_passes=smooth_passes,
        )
        return -half, 2.0 * half
    if width == 6:
        out_lo = np.empty_like(lo)
        out_span = np.empty_like(span)
        off_cols = [1, 2, 3, 5]
        diag_cols = [0, 4]
        half_off = np.maximum(
            np.maximum(np.abs(lo[:, off_cols]), np.abs(hi[:, off_cols])), 0.5 * floor
        )
        half_off = _smooth_along_offsets(
            half_off,
            offsets,
            0.5 * floor,
            monotone_from_zero=monotone_from_zero,
            smooth_passes=smooth_passes,
        )
        out_lo[:, off_cols] = -half_off
        out_span[:, off_cols] = 2.0 * half_off
        span_diag = np.maximum(1.0 - lo[:, diag_cols], floor)
        span_diag = _smooth_along_offsets(
            span_diag,
            offsets,
            floor,
            monotone_from_zero=monotone_from_zero,
            smooth_passes=smooth_passes,
        )
        out_lo[:, diag_cols] = 1.0 - span_diag
        out_span[:, diag_cols] = span_diag
        return out_lo, out_span
    return lo, np.maximum(span, floor)


# Marker of an (embodiment, end effector) table exported without any residual value (UMI / open source:
# no master arm).  Such a table serves its S; R is unsupervised there (collate: no genuine residual
# channel -> never an input, generated R unlabeled), so it gets the identity normalisation.
R_UNLABELED_KEY = "_r_unlabeled"


def _rows(entry, key):
    arr = np.asarray(entry[key], dtype=np.float64)
    return arr if arr.ndim == 2 else arr[None, :]


def _ee_overlay(table, end_effector):
    """One embodiment's flat propri table overlaid with its end-effector table (``table[end_effector]``) when that
    exists.  In the 2609 normalizer files the end-effector tables differ from the flat table only in the gripper
    keys (gripper-G: (0, 1.89); flat and gripper-H: the H range), so this picks the gripper statistics by type."""
    sub = (
        table.get(end_effector)
        if (isinstance(table, dict) and end_effector is not None)
        else None
    )
    return {**table, **sub} if isinstance(sub, dict) else table


class ControlNormalizer:
    def __init__(
        self,
        sr_stats,
        propri_stats=None,
        embodiment="ex_normal",
        lo_key="q001",
        span_key="delta_001",
        dt_range=(0.0, 0.1),
        floor=None,
        end_effector=None,
        floors=None,
        grip_repr="delta",
        history="independent",
        tail_stats=None,
        tail_keys=None,
        tail_floor=None,
        propri_by_end_effector=False,
        zero_center_smooth=False,
        smooth_passes=8,
    ):
        """sr_stats: dict or path to cerebellum stats JSON; propri_stats: dict or
        path to the global statistics JSON (for G anchors), optional.
        floor: optional {"pos"|"rot"|"grip": float} minimum spans (midtrain name, config
            ``cerebellum.norm_floor``); ``floors`` is accepted as an alias.
        end_effector: required when the statistics keep an end-effector level
            (``{embodiment: {end_effector: {cerebellum_*: ...}}}``, the SoT export);
            the flat midtrain layout ``{embodiment: {cerebellum_*: ...}}`` ignores it.
        grip_repr: gripper representation (config ``cerebellum.grip_repr``); absolute columns
            need ``propri_stats``.
        history: ``"independent"`` or ``"mirror"`` statistics for the history rows (module doc).
        tail_stats: proprioception-style statistics of the absolute tail channels
            ``{embodiment: {velocity_decomposed|height|head_actions: {lo_key, span_key}}}``;
            tail_keys maps velocity / height / head to those model keys; tail_floor is the
            minimum span per tail field (widened around the centre).
        propri_by_end_effector: read the absolute gripper columns and the G anchors from the propri
            end-effector table (``propri_stats[embodiment][end_effector]`` overlaid on the flat table) when it
            exists, as the plain ActionProcessor normalizer does (config ``cerebellum.propri_by_end_effector``,
            10-05).  Off (default): the flat table only -- e.g. UMI (gripper-G, 0..1.89) is normalised with the
            flat H range (-0.062..5.485), about 2.9x coarser.
        zero_center_smooth: zero-center relative pose channels (pos [0:3] and rot6d off-diagonals [1,2,3,5]),
            anchor rot6d diagonals [0,4] at +1.0, and apply cross-offset monotone smoothing (PAVA + zero-phase)."""
        if history not in HISTORY_MODES:
            raise ValueError(f"history must be one of {HISTORY_MODES}, got {history!r}")
        s_abs, r_abs = grip_flags(grip_repr)
        self.grip_repr, self.history = grip_repr, history
        self.zero_center_smooth = bool(zero_center_smooth)
        self.smooth_passes = int(smooth_passes)
        if floor is not None and floors is not None and dict(floor) != dict(floors):
            raise ValueError("pass either floor= or its alias floors=, not both")
        self.floors = {**FLOOR, **((floor if floor is not None else floors) or {})}
        if isinstance(sr_stats, str):
            with open(sr_stats) as f:
                sr_stats = json.load(f)
        if isinstance(propri_stats, str):
            with open(propri_stats) as f:
                propri_stats = json.load(f)
        emb = sr_stats[embodiment]
        if S_KEYS[0][1] not in emb:
            if end_effector is None or end_effector not in emb:
                raise KeyError(
                    f"{embodiment}: statistics are per end effector {sorted(emb)}; "
                    f"got end_effector={end_effector!r}"
                )
            emb = emb[end_effector]
        meta = sr_stats.get(
            "meta", sr_stats.get("metadata", sr_stats.get("_metadata", {}))
        )

        # ---- S: rows by signed offset ----
        offsets = None
        for _, key in S_KEYS:
            off = emb[key].get("offsets", meta.get("offsets"))
            if off is None:
                raise KeyError(f"no offsets for {key}")
            off = [int(o) for o in off]
            if offsets is None:
                offsets = off
            elif off != offsets:
                raise ValueError(f"offset list mismatch for {key}")
        if 0 in offsets:
            raise ValueError("offset 0 must not have its own statistics row")
        self.offsets = np.asarray(offsets, dtype=np.int64)
        n = len(offsets)
        self.S_lo = np.zeros((n, 26))
        self.S_span = np.ones((n, 26))
        for sl, key in S_KEYS:
            lo, span = _rows(emb[key], lo_key), _rows(emb[key], span_key)
            width = sl.stop - sl.start
            if lo.shape != (n, width):
                raise ValueError(f"{key}: expected {(n, width)}, got {lo.shape}")
            fl = _floor_for(sl, self.floors)
            if self.zero_center_smooth and width in (3, 6):
                lo, span = _zero_center_pose_rows(
                    lo,
                    span,
                    width,
                    fl,
                    offsets=self.offsets,
                    monotone_from_zero=True,
                    smooth_passes=self.smooth_passes,
                )
            if history == "mirror":
                lo, span = lo.copy(), span.copy()
                for r, o in enumerate(offsets):
                    if o < 0 and -o in offsets:
                        src = offsets.index(-o)
                        lo[r], span[r] = _mirror_block(
                            lo[src], span[src], width, grip_delta=not s_abs
                        )
            self.S_lo[:, sl] = lo
            self.S_span[:, sl] = np.maximum(span, fl)
        # offset -> row lookup; offset 0 reuses +1
        self._off_min, self._off_max = int(self.offsets.min()), int(self.offsets.max())
        self._row_of = np.full(self._off_max - self._off_min + 1, -1, dtype=np.int64)
        for r, o in enumerate(offsets):
            self._row_of[o - self._off_min] = r
        if 1 not in offsets:
            raise ValueError("offset +1 row is required (offset 0 reuses it)")
        self._row_of[0 - self._off_min] = offsets.index(1)

        # ---- R: one fixed row ----
        self.R_lo = np.zeros(26)
        self.R_span = np.ones(26)
        self.R_available = True
        if emb.get(R_UNLABELED_KEY) and not any(key in emb for _, key in R_KEYS):
            self.R_available = False  # identity: 2 (x + 1) / 2 - 1 = x
            self.R_lo = np.full(26, -1.0)
            self.R_span = np.full(26, 2.0)
        for sl, key in R_KEYS if self.R_available else ():
            lo, span = _rows(emb[key], lo_key), _rows(emb[key], span_key)
            width = sl.stop - sl.start
            if lo.shape[0] != 1:
                raise ValueError(
                    f"{key}: residual statistics must be one fixed row, got {lo.shape}"
                )
            fl = _floor_for(sl, self.floors)
            if self.zero_center_smooth and width in (3, 6):
                lo, span = _zero_center_pose_rows(
                    lo, span, width, fl, offsets=None, smooth_passes=0
                )
            self.R_lo[sl] = lo[0]
            self.R_span[sl] = np.maximum(span[0], fl)

        # ---- tail S (absolute, same row for every offset) ----
        self.S_has_stats = np.ones(26, dtype=bool)
        if isinstance(tail_stats, str):
            with open(tail_stats) as f:
                tail_stats = json.load(f)
        t_lo, t_span, t_has = tail_statistics(
            tail_stats,
            embodiment,
            {**DEFAULT_TAIL_KEYS, **(tail_keys or {})},
            lo_key,
            span_key,
            {"velocity": 0.05, "height": 0.01, "head": 0.02, **(tail_floor or {})},
        )
        self.S_lo[:, TAIL_SLICE] = t_lo
        self.S_span[:, TAIL_SLICE] = t_span
        self.S_has_stats[TAIL_SLICE] = t_has

        # ---- absolute gripper columns (grip_repr) ----
        if s_abs or r_abs:
            if propri_stats is None:
                raise ValueError(
                    f"grip_repr={grip_repr!r} needs propri_stats (absolute gripper statistics)"
                )
            pemb = propri_stats[embodiment]
            if propri_by_end_effector:
                pemb = _ee_overlay(pemb, end_effector)
            for col, side in ((9, "left"), (19, "right")):
                key = next(
                    (
                        k
                        for k in (f"master_{side}_gripper", f"follow_{side}_gripper")
                        if k in pemb
                    ),
                    None,
                )
                if key is None:
                    raise KeyError(
                        f"{embodiment}: no absolute gripper statistics for the {side} arm"
                    )
                glo = float(
                    np.asarray(pemb[key][lo_key], dtype=np.float64).reshape(-1)[0]
                )
                gspan = max(
                    float(
                        np.asarray(pemb[key][span_key], dtype=np.float64).reshape(-1)[0]
                    ),
                    self.floors["grip"],
                )
                if s_abs:
                    self.S_lo[:, col], self.S_span[:, col] = glo, gspan
                if r_abs:
                    self.R_lo[col], self.R_span[col] = glo, gspan

        # ---- G ----
        self.G_lo = np.zeros(G_DIM)
        self.G_span = np.ones(G_DIM)
        # G slots whose statistics are known; the caller masks the others (no raw values in G).
        # Without propri_stats at all the anchors pass through unnormalized (midtrain v1 behaviour).
        self.G_has_stats = np.full(G_DIM, propri_stats is None, dtype=bool)
        pemb = (propri_stats or {}).get(embodiment) or {}
        if propri_by_end_effector:
            pemb = _ee_overlay(pemb, end_effector)
        for sl, key in G_ANCHOR_KEYS:
            if key not in pemb:
                continue
            lo = np.asarray(pemb[key][lo_key], dtype=np.float64).reshape(-1)
            span = np.asarray(pemb[key][span_key], dtype=np.float64).reshape(-1)
            self.G_lo[sl] = lo
            self.G_span[sl] = np.maximum(span, _floor_for(sl, self.floors))
            self.G_has_stats[sl] = True
        self.G_lo[G_DT_SLICE] = dt_range[0]
        self.G_span[G_DT_SLICE] = dt_range[1] - dt_range[0]
        self.G_has_stats[G_DT_SLICE] = True

    # ------------------------------------------------------------------ S
    def S_rows(self, offsets):
        offsets = np.asarray(offsets, dtype=np.int64)
        if offsets.min() < self._off_min or offsets.max() > self._off_max:
            raise ValueError(
                f"offsets {offsets.min()}..{offsets.max()} outside statistics "
                f"range {self._off_min}..{self._off_max}"
            )
        rows = self._row_of[offsets - self._off_min]
        if (rows < 0).any():
            raise ValueError(f"missing statistics rows for offsets {offsets[rows < 0]}")
        return rows

    def normalize_S(self, x, offsets):
        """x [..., N, 26] with signed offsets [N]."""
        r = self.S_rows(offsets)
        return 2.0 * (x - self.S_lo[r]) / self.S_span[r] - 1.0

    def unnormalize_S(self, z, offsets):
        r = self.S_rows(offsets)
        return (z + 1.0) / 2.0 * self.S_span[r] + self.S_lo[r]

    # ------------------------------------------------------------------ R
    def normalize_R(self, x):
        return 2.0 * (x - self.R_lo) / self.R_span - 1.0

    def unnormalize_R(self, z):
        return (z + 1.0) / 2.0 * self.R_span + self.R_lo

    # ------------------------------------------------------------------ G
    def normalize_G(self, x):
        return 2.0 * (x - self.G_lo) / self.G_span - 1.0

    def unnormalize_G(self, z):
        return (z + 1.0) / 2.0 * self.G_span + self.G_lo

    def state_dict(self):
        """Plain arrays for model-side buffers (torch) and checkpoint sidecars."""
        out = {
            "offsets": self.offsets.copy(),
            "S_lo": self.S_lo.copy(),
            "S_span": self.S_span.copy(),
            "R_lo": self.R_lo.copy(),
            "R_span": self.R_span.copy(),
            "G_lo": self.G_lo.copy(),
            "G_span": self.G_span.copy(),
            "floors": dict(self.floors),
            "grip_repr": self.grip_repr,
            "history": self.history,
        }
        if self.zero_center_smooth:
            out["zero_center_smooth"] = True
            out["smooth_passes"] = self.smooth_passes
        return out


class MasterNormalizer:
    """cerebellum.r_repr=master (dualM): the second field (master pose in the anchor follow frame, codec.master_fields)
    is normalised with the per-offset S statistics of its row, as in the E1 bench and the 2602 midtrain (no statistics
    of its own).  Everything else is delegated to the wrapped ControlNormalizer.  normalize_R / unnormalize_R take the
    row offsets; without them the rows must be the full base rows (-L_max..H_max)."""

    r_master = True

    def __init__(self, base, offsets_full):
        self.base = base
        self.full = np.asarray(offsets_full, dtype=np.int64)

    def __getattr__(self, k):
        if k in ("base", "full"):  # not set yet (e.g. during unpickling): no recursion
            raise AttributeError(k)
        return getattr(self.base, k)

    def _off(self, x, offsets):
        if offsets is not None:
            return np.asarray(offsets, dtype=np.int64)
        if np.shape(x)[-2] == len(self.full):
            return self.full
        raise ValueError(
            "cerebellum r_repr=master needs the row offsets of the second field"
        )

    def normalize_R(self, x, offsets=None):
        return self.base.normalize_S(x, self._off(x, offsets))

    def unnormalize_R(self, z, offsets=None):
        return self.base.unnormalize_S(z, self._off(z, offsets))


# M (master pose in the anchor follow frame) statistics keys: one row per signed offset INCLUDING 0 (M at the anchor
# is the master-follow residual there, not an identity), layout of export_master_statistics (stats_tool --master-out)
M_KEYS = [
    (slice(0, 3), "cerebellum_master_left_ee_pos_body"),
    (slice(3, 9), "cerebellum_master_left_ee_rot6d_body"),
    (slice(9, 10), "cerebellum_master_left_gripper"),
    (slice(10, 13), "cerebellum_master_right_ee_pos_body"),
    (slice(13, 19), "cerebellum_master_right_ee_rot6d_body"),
    (slice(19, 20), "cerebellum_master_right_gripper"),
]
M_SCALE_MODES = ("own", "floor_max", "union")


class MasterStatsNormalizer(MasterNormalizer):
    """cerebellum.r_repr=master with a scale of its own for M (B7 option, 10-04; not validated on 2602 or 4B yet).

    Series c (10-04): M borrows the per-offset S statistics, whose offset -1 / 0 / +1 rows only span one frame of
    follow motion, so normal M rows there reach |z| p99.9 7.1 / 7.3 / 8.1 (S <= 2.6 everywhere).  Modes, per offset
    row and dimension (S row of offset 0 = the +1 row, as before):

    * ``own``: M's own statistics (stats_tool --master-out), offset 0 included;
    * ``floor_max``: the S row widened to span max(S span, M span) around the S centre;
    * ``union``: the S row widened to cover both ranges, [min(lo), max(hi)].

    ``pose_only`` (default) keeps the gripper columns on the S statistics (under s_abs_* they are already the absolute
    gripper statistics).  M spans get the S floors.  Tail columns are never M (masked) and keep the S rows."""

    def __init__(
        self,
        base,
        offsets_full,
        m_stats,
        embodiment,
        end_effector=None,
        mode="own",
        pose_only=True,
        lo_key="q001",
        span_key="delta_001",
        zero_center_smooth=None,
        smooth_passes=None,
    ):
        super().__init__(base, offsets_full)
        if mode not in M_SCALE_MODES:
            raise ValueError(
                f"master statistics mode must be one of {M_SCALE_MODES}, got {mode!r}"
            )
        if isinstance(m_stats, str):
            with open(m_stats) as f:
                m_stats = json.load(f)
        emb = m_stats[embodiment]
        if M_KEYS[0][1] not in emb:
            if end_effector is None or end_effector not in emb:
                raise KeyError(
                    f"{embodiment}: master statistics are per end effector {sorted(emb)}; "
                    f"got end_effector={end_effector!r}"
                )
            emb = emb[end_effector]
        zc_smooth = (
            getattr(base, "zero_center_smooth", False)
            if zero_center_smooth is None
            else bool(zero_center_smooth)
        )
        sm_passes = (
            getattr(base, "smooth_passes", 4)
            if smooth_passes is None
            else int(smooth_passes)
        )
        self.zero_center_smooth = zc_smooth
        self.smooth_passes = sm_passes
        full = [int(o) for o in self.full]
        S_lo = base.S_lo[base.S_rows(self.full)]
        S_span = base.S_span[base.S_rows(self.full)]
        lo, span = S_lo.copy(), S_span.copy()
        for sl, key in M_KEYS:
            width = sl.stop - sl.start
            if pose_only and width == 1:
                continue
            ent = emb[key]
            offs = [int(o) for o in ent["offsets"]]
            missing = sorted(set(full) - set(offs))
            if missing:
                raise ValueError(
                    f"{key}: no master statistics rows for offsets {missing}"
                )
            rows = [offs.index(o) for o in full]
            fl = _floor_for(sl, base.floors)
            m_lo = _rows(ent, lo_key)[rows]
            m_span = np.maximum(_rows(ent, span_key)[rows], fl)
            if zc_smooth and width in (3, 6):
                if mode == "own":
                    lo[:, sl], span[:, sl] = _zero_center_pose_rows(
                        m_lo,
                        m_span,
                        width,
                        fl,
                        offsets=self.full,
                        monotone_from_zero=False,
                        smooth_passes=sm_passes,
                    )
                else:
                    a = np.minimum(S_lo[:, sl], m_lo)
                    b = np.maximum(S_lo[:, sl] + S_span[:, sl], m_lo + m_span)
                    lo[:, sl], span[:, sl] = _zero_center_pose_rows(
                        a,
                        b - a,
                        width,
                        fl,
                        offsets=self.full,
                        monotone_from_zero=False,
                        smooth_passes=sm_passes,
                    )
            elif mode == "own":
                lo[:, sl], span[:, sl] = m_lo, m_span
            elif mode == "floor_max":
                wide = np.maximum(S_span[:, sl], m_span)
                lo[:, sl] = S_lo[:, sl] + 0.5 * (S_span[:, sl] - wide)
                span[:, sl] = wide
            else:
                a = np.minimum(S_lo[:, sl], m_lo)
                b = np.maximum(S_lo[:, sl] + S_span[:, sl], m_lo + m_span)
                lo[:, sl], span[:, sl] = a, b - a
        self.mode, self.pose_only = mode, bool(pose_only)
        self.M_lo, self.M_span = lo, span
        self._full_min = full[0]
        if full != list(range(full[0], full[0] + len(full))):
            raise ValueError("offsets_full must be consecutive")

    def _rows_full(self, offsets):
        r = np.asarray(offsets, dtype=np.int64) - self._full_min
        if r.min() < 0 or r.max() >= len(self.full):
            raise ValueError(
                f"offsets {int(np.min(offsets))}..{int(np.max(offsets))} outside the master statistics "
                f"rows {self._full_min}..{self._full_min + len(self.full) - 1}"
            )
        return r

    def normalize_R(self, x, offsets=None):
        r = self._rows_full(self._off(x, offsets))
        return 2.0 * (x - self.M_lo[r]) / self.M_span[r] - 1.0

    def unnormalize_R(self, z, offsets=None):
        r = self._rows_full(self._off(z, offsets))
        return (z + 1.0) / 2.0 * self.M_span[r] + self.M_lo[r]

    def state_dict(self):
        out = self.base.state_dict()
        out.update(
            {
                "M_offsets": self.full.copy(),
                "M_lo": self.M_lo.copy(),
                "M_span": self.M_span.copy(),
                "M_mode": self.mode,
                "M_pose_only": self.pose_only,
            }
        )
        return out
