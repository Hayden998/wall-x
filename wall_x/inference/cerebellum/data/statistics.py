"""Checkpoint-owned statistics for deterministic online inference."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

from .codec import R_REPRS
from .normalizer import (
    M_SCALE_MODES,
    S_KEYS,
    ControlNormalizer,
    MasterNormalizer,
    MasterStatsNormalizer,
)
from .outliers import mirror_masks, outlier_config
from .pipeline import block_config_from_dict
from .tail import tail_config

logger = logging.getLogger(__name__)


def master_stats_config(cfg: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Resolved ``cerebellum.master_stats`` block (r_repr master only), or None when absent / disabled."""
    if not cfg or not cfg.get("enabled", False):
        return None
    unknown = set(cfg) - {"enabled", "path", "mode", "pose_only"}
    if unknown:
        raise ValueError(f"cerebellum.master_stats: unknown keys {sorted(unknown)}")
    mode = str(cfg.get("mode", "own"))
    if mode not in M_SCALE_MODES:
        raise ValueError(
            f"cerebellum.master_stats.mode must be one of {M_SCALE_MODES}, got {mode!r}"
        )
    if not cfg.get("path"):
        raise ValueError("cerebellum.master_stats.path is required")
    return {
        "path": str(cfg["path"]),
        "mode": mode,
        "pose_only": bool(cfg.get("pose_only", True)),
    }


class CerebellumStatistics:
    """Resolve per-embodiment and per-end-effector field normalizers."""

    def __init__(
        self,
        config,
        default_propri_stats=None,
        action_masks=None,
        zero_center_smooth=None,
    ):
        self.config = dict(config)
        self.block_cfg = block_config_from_dict(self.config.get("blocks"))
        self.floors = dict(
            self.config.get("norm_floor") or self.config.get("floors") or {}
        )
        self.grip_repr = str(self.config.get("grip_repr", "delta"))
        self.r_repr = str(self.config.get("r_repr", "residual"))
        if self.r_repr not in R_REPRS:
            raise ValueError(f"Unsupported r_repr: {self.r_repr}")
        self.history = str(self.config.get("history_stats", "independent"))
        self.pose_cmd_keys = dict(self.config.get("pose_cmd_keys") or {})
        self.tail_cfg = tail_config(self.config.get("tail"))

        def read(path):
            if not path:
                return None
            with open(path, encoding="utf-8") as stream:
                return json.load(stream)

        self._tail_stats = read((self.config.get("tail") or {}).get("stats_path"))
        self._propri = read(
            self.config.get("propri_stats_path") or default_propri_stats
        )
        self.propri_by_end_effector = bool(
            self.config.get("propri_by_end_effector", False)
        )
        zc = self.config.get("zero_center_smooth", zero_center_smooth)
        if zc is None:
            raise ValueError(
                "Cerebellum zero_center_smooth must be declared by config or parity manifest"
            )
        self.zero_center_smooth = bool(zc)
        self.smooth_passes = int(self.config.get("smooth_passes", 8))
        self._stats = read(self.config.get("stats_file"))
        if not self._stats:
            raise ValueError("cerebellum.stats_file is required")
        for emb in self._stats.values():
            if isinstance(emb, dict):
                for sub in (emb, *emb.values()):
                    if isinstance(sub, dict):
                        for key in list(sub):
                            if key.startswith("cerebellum_follow_right_"):
                                sub.setdefault(
                                    key.replace(
                                        "cerebellum_follow_right_",
                                        "cerebellum_follow_left_",
                                        1,
                                    ),
                                    sub[key],
                                )
        self._check_stats_command_side()
        self._normalizers = {}
        self.outliers = outlier_config(self.config.get("outliers"))
        self.master_stats = master_stats_config(self.config.get("master_stats"))
        if self.master_stats and self.r_repr != "master":
            raise ValueError("master_stats requires r_repr=master")
        self._m_stats = read(self.master_stats["path"]) if self.master_stats else None
        self._mirror = {}
        if self.outliers and self.outliers["mirror_action_masks"] and self.tail_cfg:
            self._mirror = mirror_masks(action_masks, self.tail_cfg["keys"])

    def _check_stats_command_side(self) -> None:
        """The R statistics must come from the same command side as training: the SoT export
        records ``command_override`` (pose_cmd preferred) in its metadata; training prefers the
        pose_cmd only when ``pose_cmd_keys`` is set.  ``stats_consistency: warn`` downgrades the
        error (e.g. an older statistics file in a smoke test)."""
        meta = (self._stats.get("_metadata") or self._stats.get("metadata") or {}).get(
            "source_meta"
        ) or {}
        metas = (
            [meta]
            if "sr" in meta
            else [m for m in meta.values() if isinstance(m, dict) and "sr" in m]
        )
        for m in metas:
            sr = m.get("sr") or {}
            if "command_override" not in sr or bool(sr["command_override"]) == bool(
                self.pose_cmd_keys
            ):
                continue
            msg = (
                f"cerebellum: statistics were computed with command_override={sr['command_override']} "
                f"but pose_cmd_keys is {'set' if self.pose_cmd_keys else 'empty'}: the R command side "
                f"differs between the statistics and training"
            )
            if str(self.config.get("stats_consistency", "raise")) == "warn":
                logger.warning(msg)
            else:
                raise ValueError(msg)

    def normalizer_for(
        self, episode_type: str, end_effector_type: str | None
    ) -> ControlNormalizer | None:
        key = (episode_type, end_effector_type or "")
        if key in self._normalizers:
            return self._normalizers[key]
        norm = None
        emb = self._stats.get(episode_type)
        if isinstance(emb, dict):
            ee = None
            if S_KEYS[0][1] not in emb:  # SoT export: end-effector level
                eet = end_effector_type or ""
                if len(emb) == 1:
                    ee = next(iter(emb))
                elif eet in emb:
                    ee = eet
                elif not eet and "gripper" in emb:
                    ee = "gripper"
                elif not eet and "gripper-H" in emb:
                    ee = "gripper-H"
            if S_KEYS[0][1] in emb or ee is not None:
                try:
                    norm = ControlNormalizer(
                        self._stats,
                        propri_stats=self._propri,
                        embodiment=episode_type,
                        end_effector=ee,
                        floor=self.floors,
                        grip_repr=self.grip_repr,
                        history=self.history,
                        tail_stats=self._tail_stats,
                        tail_keys=(self.tail_cfg or {}).get("keys"),
                        tail_floor=(self.config.get("tail") or {}).get("floor"),
                        propri_by_end_effector=self.propri_by_end_effector,
                        zero_center_smooth=self.zero_center_smooth,
                        smooth_passes=self.smooth_passes,
                    )
                except (
                    KeyError,
                    ValueError,
                ) as exc:  # reject mismatched serving statistics
                    raise ValueError(
                        f"Invalid Cerebellum statistics for {key}"
                    ) from exc
        if norm is not None and self.r_repr == "master":
            full = np.arange(-self.block_cfg.L_max, self.block_cfg.H_max + 1)
            m_norm = None
            if self._m_stats is not None:
                # B7 option (master_stats): M with a scale of its own; an (embodiment, end effector) without master
                # statistics (no master arm: UMI / open source, M never valid) keeps the S statistics
                emb_m = self._m_stats.get(episode_type)
                if isinstance(emb_m, dict) and emb_m:
                    eet = end_effector_type or ""
                    ee = (
                        next(iter(emb_m))
                        if len(emb_m) == 1
                        else eet
                        if eet in emb_m
                        else "gripper-H"
                        if not eet and "gripper-H" in emb_m
                        else None
                    )
                    try:
                        m_norm = MasterStatsNormalizer(
                            norm,
                            full,
                            self._m_stats,
                            episode_type,
                            end_effector=ee,
                            mode=self.master_stats["mode"],
                            pose_only=self.master_stats["pose_only"],
                            zero_center_smooth=self.zero_center_smooth,
                            smooth_passes=self.smooth_passes,
                        )
                    except (KeyError, ValueError) as exc:
                        raise ValueError(
                            f"Invalid master statistics for {key}"
                        ) from exc
            # dualM: the second field is normalised with the per-offset S statistics (no statistics of its own)
            norm = m_norm if m_norm is not None else MasterNormalizer(norm, full)
        if norm is None:
            logger.warning(
                "cerebellum: no statistics for embodiment=%r end_effector=%r; "
                "samples of this kind carry no Cerebellum payload",
                episode_type,
                end_effector_type,
            )
        self._normalizers[key] = norm
        return norm
