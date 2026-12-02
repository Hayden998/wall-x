from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

TAIL_FIELD_SLICES = {
    "velocity": slice(0, 3),
    "height": slice(3, 4),
    "head": slice(4, 6),
}  # inside the tail [T, 6]

OUTLIER_DEFAULTS: dict[str, Any] = {
    "grip_range_margin": None,
    "grip_abs_max": None,
    "pos_jump": None,
    "rot_jump_deg": None,
    "excursion_max_len": 5,
    "steps": "arm",
    "jump_roles": ("follow", "master"),
    "master_frozen": None,
    "master_follow_rot_median_deg": None,
    "height_limits": None,
    "height_jump": None,
    "vel_fault": None,
    "mirror_action_masks": False,
    "master_label_fix": "auto",
}

FROZEN_DEFAULTS = {"min_frames": 10, "follow_move": 0.02, "follow_turn_deg": 5.0}

VEL_FAULT_DEFAULTS = {"limits": (1.0, 1.0, 2.0), "dilate": 15}

GUARD_DEFAULTS: dict[str, Any] = {
    "z_max": 8.0,
    "z_net": 20.0,
    "log_every": 5000,
    "events_path": None,
}

RULE_NAMES = (
    "A_grip",
    "F_pos",
    "CI_rot",
    "step",
    "H_frozen",
    "D_offset",
    "B_height",
    "E_vel",
    "mirror",
)


def outlier_config(cfg: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Resolved ``cerebellum.outliers`` block, or None when it is absent / not enabled (default)."""
    if not cfg or not cfg.get("enabled", False):
        return None
    unknown = set(cfg) - set(OUTLIER_DEFAULTS) - {"enabled"}
    if unknown:
        raise ValueError(f"cerebellum.outliers: unknown keys {sorted(unknown)}")
    out = dict(OUTLIER_DEFAULTS)
    out.update({k: v for k, v in cfg.items() if k != "enabled"})
    if out["steps"] not in ("arm", "ignore"):
        raise ValueError(
            f"cerebellum.outliers.steps must be 'arm' or 'ignore', got {out['steps']!r}"
        )
    roles = tuple(out["jump_roles"] or ())
    if set(roles) - {"follow", "master"}:
        raise ValueError(
            f"cerebellum.outliers.jump_roles: unknown roles {sorted(set(roles) - {'follow', 'master'})}"
        )
    out["jump_roles"] = roles
    if out["master_frozen"]:
        mf = (
            dict(out["master_frozen"])
            if isinstance(out["master_frozen"], Mapping)
            else {}
        )
        bad = set(mf) - set(FROZEN_DEFAULTS)
        if bad:
            raise ValueError(
                f"cerebellum.outliers.master_frozen: unknown keys {sorted(bad)}"
            )
        out["master_frozen"] = {**FROZEN_DEFAULTS, **mf}
    if out["vel_fault"]:
        vf = dict(out["vel_fault"]) if isinstance(out["vel_fault"], Mapping) else {}
        bad = set(vf) - set(VEL_FAULT_DEFAULTS)
        if bad:
            raise ValueError(
                f"cerebellum.outliers.vel_fault: unknown keys {sorted(bad)}"
            )
        out["vel_fault"] = {**VEL_FAULT_DEFAULTS, **vf}
        out["vel_fault"]["limits"] = tuple(float(x) for x in out["vel_fault"]["limits"])
    if out["height_limits"] is not None:
        lo, hi = (float(x) for x in out["height_limits"])
        out["height_limits"] = (lo, hi)
    fix = out["master_label_fix"]
    if fix == "auto":
        fix = bool(master_side_rules(out))
    out["master_label_fix"] = bool(fix)
    return out


def master_side_rules(cfg: Mapping[str, Any]) -> list[str]:
    """Enabled rules that can blank one arm's master (and so need the per-arm M rows)."""
    on = []
    if cfg.get("grip_range_margin") is not None or cfg.get("grip_abs_max") is not None:
        on.append("A_grip")
    if "master" in tuple(cfg.get("jump_roles") or ()) and (
        cfg.get("pos_jump") or cfg.get("rot_jump_deg")
    ):
        on.append("jumps")
    if cfg.get("master_frozen"):
        on.append("H_frozen")
    if cfg.get("master_follow_rot_median_deg") is not None:
        on.append("D_offset")
    return on


def mirror_masks(action_masks: Mapping[str, Any] | None, tail_keys: Mapping[str, str]):
    """{episode_type: ([T]-independent dim mask [6] bool, {tail dim: |v| threshold})} from the ActionProcessor's
    ``mask_action_dims`` / ``nan_abs_ge`` (keyed by prediction model key)."""
    out: dict[str, tuple[np.ndarray, dict[int, float]]] = {}
    if not action_masks:
        return out
    field_of = {v: k for k, v in (tail_keys or {}).items()}
    for etype, spec in (action_masks.get("mask_action_dims") or {}).items():
        dims, thr = out.setdefault(str(etype), (np.zeros(6, dtype=bool), {}))
        for key, idx in (spec or {}).items():
            f = field_of.get(key)
            if f is None:
                continue
            sl = TAIL_FIELD_SLICES[f]
            for d in idx:
                if 0 <= int(d) < sl.stop - sl.start:
                    dims[sl.start + int(d)] = True
    for etype, spec in (action_masks.get("nan_abs_ge") or {}).items():
        dims, thr = out.setdefault(str(etype), (np.zeros(6, dtype=bool), {}))
        for key, t in (spec or {}).items():
            f = field_of.get(key)
            if f is None:
                continue
            sl = TAIL_FIELD_SLICES[f]
            for d in range(sl.start, sl.stop):
                thr[d] = min(float(t), thr.get(d, np.inf))
    return out


GUARD_GROUPS = (
    ("left", slice(0, 10)),
    ("right", slice(10, 20)),
    ("tail", slice(20, 26)),
)

G_GROUPS = (("left", slice(0, 10)), ("right", slice(10, 20)))
