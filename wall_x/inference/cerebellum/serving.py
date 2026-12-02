"""Deterministic online Cerebellum input construction."""

from typing import ClassVar

import numpy as np
import torch

from .decode import CerebellumDecoder

ACTION_TOKEN = "<|action|>"
SIDES = ("left", "right")
OBS_KEYS = [
    f"follow_{s}_{k}"
    for s in SIDES
    for k in ("ee_cartesian_pos", "ee_rotation_6D", "gripper")
]
PRED_KEYS = [
    f"master_{s}_{k}"
    for s in SIDES
    for k in ("ee_cartesian_pos", "ee_rotation_6D", "gripper")
]
USE_SERVER_CONTEXT = object()


class CerebellumServing:
    def __init__(self, model, dataset, manifest, nfe=10, H=32):
        self.gen = CerebellumDecoder(model, dataset, manifest, nfe)
        self.hook = self.gen.hook
        self.cfg = self.hook.block_cfg
        self.H = int(H)
        if self.H not in self.cfg.horizons or self.H > self.cfg.H_max:
            raise ValueError(
                f"H={self.H} is outside trained horizons {self.cfg.horizons}"
            )
        self.cb_g_dim = model.action_preprocessor.cb_g.in_features // 2
        if self.cb_g_dim != 39:
            raise NotImplementedError(
                "This inference path supports the 39D control context"
            )
        self.task_name, self.task_id = "B", 1
        self.ctrl_id = 1
        self.control_context = None
        ep = dataset["processors"]["epilogue"]["params"]
        self.T = {"shared": 1, "dual": 2}[
            ep["cerebellum"].get("token_layout", "shared")
        ]
        if self.T != (2 if model.action_preprocessor.cb_dual else 1):
            raise ValueError("Model/data Cerebellum token_layout mismatch")
        self.visible_ar = float(ep.get("visible_predict_ar_ratio", 0.0))
        if self.visible_ar not in (0.0, 1.0):
            raise ValueError(
                "Serving requires deterministic visible_predict_ar_ratio 0 or 1"
            )
        self.think_mask = True

    THINK_BLOCK = "<think>\n\n</think>\n\n"
    _THINK_IDS_CACHE: ClassVar[dict] = {}

    def training_positional_masks(
        self,
        input_ids: torch.Tensor,
        tokenizer,
        action_token_id: int,
        host_ids: torch.Tensor | None = None,
    ):
        """Match the training mask for the empty assistant think block.

        With visible_predict_ar_ratio=0, action rows cannot attend to labelled
        think tokens and their rotary positions rewind to the first such token.
        Serving has no labels, so recover this block from its exact token IDs.
        """
        if not self.think_mask:
            return None
        ids = input_ids
        pad = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        masks = {"padding_positions": ids == pad}
        if self.visible_ar != 0.0:
            return masks  # training shows labelled tokens (ratio 1) or hides them at random
        cache_key = (id(tokenizer), self.THINK_BLOCK)
        think_cpu = self._THINK_IDS_CACHE.get(cache_key)
        if think_cpu is None:
            think_cpu = torch.as_tensor(
                tokenizer(self.THINK_BLOCK, add_special_tokens=False)["input_ids"],
                dtype=torch.long,
            )
            self._THINK_IDS_CACHE[cache_key] = think_cpu
        h_ids = (
            host_ids
            if (
                host_ids is not None
                and not host_ids.is_cuda
                and host_ids.shape == ids.shape
            )
            else ids.detach().cpu()
        )
        am_cpu = h_ids == int(action_token_id)
        ar_cpu = torch.zeros_like(am_cpu)
        k = int(think_cpu.numel())
        any_ar = False
        for b in range(h_ids.shape[0]):
            nz = am_cpu[b].nonzero(as_tuple=False)
            if nz.numel() == 0:
                continue
            e = int(nz[0, 0])
            # HARRIX_QWEN35_PROMPT_PAD puts pads (mask 0) between the prompt and the first <|action|>: the think block
            # is then the last k non-pad tokens before it
            non_pad = (h_ids[b, :e] != pad).nonzero(as_tuple=False)
            e = int(non_pad[-1, 0]) + 1 if non_pad.numel() > 0 else 0
            if e >= k and torch.equal(h_ids[b, e - k : e], think_cpu):
                ar_cpu[b, e - k : e] = True
                any_ar = True
        if any_ar:
            masks["ar_predict_token_positions"] = (
                ar_cpu.pin_memory().to(device=ids.device, non_blocking=True)
                if ids.is_cuda
                else ar_cpu
            )
        return masks

    def rows(self, L: int) -> int:
        from wall_x.inference.cerebellum.data.blocks import block_rows

        return block_rows(self.cfg, self.H, L)

    def expand_prompt(self, prefix: str, postfix: str, L: int) -> tuple[str, str]:
        """Replace the base <|action|> block with T x rows tokens (dataset_v2 cerebellum_layout)."""
        n = (prefix or "").count(ACTION_TOKEN) + (postfix or "").count(ACTION_TOKEN)
        if n == 0:
            raise RuntimeError(
                "cb serving: the action prompt carries no <|action|> tokens"
            )
        base, expanded = ACTION_TOKEN * n, ACTION_TOKEN * (self.T * self.rows(L))
        if postfix and base in postfix:
            return prefix, postfix.replace(base, expanded, 1)
        if prefix and base in prefix:
            return prefix.replace(base, expanded, 1), postfix
        raise RuntimeError(
            "cb serving: the <|action|> tokens are not one contiguous block"
        )

    def build(
        self,
        state26: np.ndarray,
        dataset_name: str,
        dof_mask: np.ndarray | None,
        hist_follow: np.ndarray | None = None,
        hist_cmd: np.ndarray | None = None,
        ctrl_id: int | None = None,
        d: int = 0,
        pin: int | None = None,
        prefix_follow=None,
        prefix_cmd=None,
        control_context=USE_SERVER_CONTEXT,
        v22_enc: dict | None = None,
        end_effector_type: str | None = None,
        robot_id: str | None = None,
        left_joints_rad=None,
        right_joints_rad=None,
        head_pos_world=None,
        head_rot_world=None,
    ) -> dict[str, torch.Tensor]:
        """cb_* tensors of one sample.  state26: the observed state in the model's raw representation
        (agent_pos_raw: per arm pos3 + rot6D + gripper, then the 6-dim tail).  hist_*: [L, 26] in the same
        representation, oldest first (row L-1 = one row before the state); None = cold start, L = 0.
        hist_follow = the follow (S) rows, hist_cmd = the executed command (M) rows -- the training M field is the
        master pose, i.e. the command the cartesian controller received.  ctrl_id: the G row's controller id
        (None = Cartesian controller).  control_context: G[20:34] of this request (default: the startup context;
        None = masked)."""
        from wall_x.inference.cerebellum.data.blocks import PIN_NONE
        from wall_x.inference.cerebellum.data.collate import (
            collate_cerebellum,
            eval_block_spec,
        )
        from wall_x.inference.cerebellum.data.pipeline import (
            prepare_episode_arms,
            sample_payload,
        )

        if d or pin is not None or prefix_follow is not None or prefix_cmd is not None:
            raise NotImplementedError(
                "Cerebellum RTC is not enabled; use synchronous flow inference"
            )
        if v22_enc is not None:
            raise NotImplementedError(
                "62D unified state is not supported by this checkpoint path"
            )
        if np.asarray(state26).size != 26:
            raise ValueError("Cerebellum requires a 26D state")
        name = str(dataset_name)
        episode_type, eet = (name.split("/", 1) + [None])[:2]
        norm = self.hook.normalizer_for(episode_type, eet)
        if norm is None and episode_type == "mana_desktop":
            norm = self.hook.normalizer_for(
                "ex_normal", eet or "gripper-G"
            ) or self.hook.normalizer_for("ex_normal", None)
        if norm is None:
            raise RuntimeError(
                f"cb serving: no Cerebellum statistics for {episode_type!r} / {eet!r}"
            )
        if (hist_follow is None) != (hist_cmd is None):
            raise ValueError("hist_follow and hist_cmd must be provided together")
        L = 0 if hist_follow is None else len(hist_follow)
        if self.task_name == "A" and (
            L
            or int(d)
            or pin not in (None, PIN_NONE)
            or prefix_follow is not None
            or prefix_cmd is not None
        ):
            raise ValueError("Task A deployment requires L=0, d=0 and no RTC prefix")
        if L > self.cfg.L_max:
            raise ValueError(
                f"cb serving: {L} history rows, the model was trained with at most {self.cfg.L_max}"
            )
        if L:
            hf = np.asarray(hist_follow, np.float64)
            if hf.ndim != 2 or hf.shape[1] < 20 or not np.isfinite(hf[:, :20]).all():
                raise ValueError(
                    f"cb serving: hist_follow must be [L, >=20] finite arm values, got {hf.shape}"
                )
            if hist_cmd is not None:
                hc = np.asarray(hist_cmd, np.float64)
                if (
                    hc.shape[0] != L
                    or hc.ndim != 2
                    or hc.shape[1] < 20
                    or not np.isfinite(hc[:, :20]).all()
                ):
                    raise ValueError(
                        f"cb serving: hist_cmd must be [{L}, >=20] finite arm values, got {hc.shape}"
                    )
        ctrl = self.ctrl_id if ctrl_id is None else int(ctrl_id)
        if ctrl not in (0, 1, 2):
            raise ValueError(
                "ctrl_id must be 0 (unknown), 1 (Cartesian), or 2 (RL teleoperation)"
            )
        n = L + 1 + self.H
        st_arr = np.asarray(state26, np.float64).reshape(-1)
        follow = np.repeat(st_arr[None, :20], n, axis=0)
        cmd = follow.copy()
        if L:
            follow[:L] = np.asarray(hist_follow, np.float64)[:, :20]
            cmd[:L] = (
                np.asarray(hist_cmd, np.float64)[:, :20]
                if hist_cmd is not None
                else np.nan
            )
        mir = (getattr(self.hook, "_mirror", None) or {}).get(episode_type)
        mir_mask = None if mir is None else np.asarray(mir[0], dtype=bool)
        if episode_type == "ex_normal":
            ex_vy = np.array([False, True, False, False, False, False], dtype=bool)
            mir_mask = ex_vy if mir_mask is None else (mir_mask | ex_vy)
        tail_arg = None
        if st_arr.shape[0] >= 26:
            tail_val = np.repeat(st_arr[None, 20:26], n, axis=0)
            if L and np.asarray(hist_follow).shape[1] >= 26:
                tail_val[:L] = np.asarray(hist_follow, np.float64)[:, 20:26]
            if dof_mask is not None:
                tail_ok = np.repeat(
                    np.asarray(dof_mask, dtype=bool).reshape(1, -1)[:, 20:26], n, axis=0
                ) & np.isfinite(tail_val)
            else:
                tail_ok = np.isfinite(tail_val)
            if mir_mask is not None and mir_mask.any():
                tail_ok[:, mir_mask] = False
                tail_val[:, mir_mask] = 0.0
            if mir is not None and mir[1]:
                for td, limit in mir[1].items():
                    td_i = int(td)
                    if 0 <= td_i < tail_val.shape[1]:
                        bad_thr = np.abs(tail_val[:, td_i]) >= float(limit)
                        tail_ok[bad_thr, td_i] = False
                        tail_val[bad_thr, td_i] = 0.0
            tail_arg = (tail_val, tail_ok)
        if dof_mask is not None:
            _dm_arm = np.asarray(dof_mask, dtype=bool).reshape(-1)
            for _j in range(len(SIDES)):
                _o = 10 * _j
                if _dm_arm.shape[0] >= _o + 10 and not _dm_arm[_o : _o + 10].any():
                    follow[:, _o : _o + 10] = np.nan
                    cmd[:, _o : _o + 10] = np.nan
        data = {}
        for j, side in enumerate(SIDES):
            o = 10 * j
            for k, sl in (
                ("ee_cartesian_pos", slice(o, o + 3)),
                ("ee_rotation_6D", slice(o + 3, o + 9)),
                ("gripper", slice(o + 9, o + 10)),
            ):
                data[f"follow_{side}_{k}"] = follow[:, sl]
                data[f"master_{side}_{k}"] = cmd[:, sl]
        resolved = {k: k for k in PRED_KEYS}  # "master_*": genuine command channels
        arms = prepare_episode_arms(
            data,
            data,
            PRED_KEYS,
            OBS_KEYS,
            resolved,
            pose_cmd=None,
            model_mask=None,
            residual_excluded=False,
            tail=tail_arg,
            grip_off=None,
        )
        master_rows = (
            "per_arm"
            if self.hook.outliers and self.hook.outliers.get("master_label_fix")
            else "legacy"
        )
        payload = sample_payload(
            arms,
            np.arange(n),
            L,
            None,
            ctrl,
            self.cfg,
            normalizer=norm,
            grip_repr=self.hook.grip_repr,
            r_repr=self.hook.r_repr,
            master_rows=master_rows,
        )
        ctx = (
            self.control_context
            if control_context is USE_SERVER_CONTEXT
            else control_context
        )
        if ctx is not None and int(getattr(self, "cb_g_dim", 39)) != 62:
            # G[20:34] = the robot's master-follow parameters, as the training reader's ctrl_params (always, no jitter)
            from wall_x.inference.cerebellum.control_context import apply_to_payload

            apply_to_payload(payload, ctx)
        # d / pin: committed rows (RTC) -- only the M1 role-layout matrix (cb_m1_matrix.py) sets them; serving is d 0
        spec = eval_block_spec(
            self.cfg,
            payload,
            task=self.task_id,
            H=self.H,
            L=L,
            d=int(d),
            pin=PIN_NONE if pin is None else int(pin),
        )
        sdv = (
            None
            if dof_mask is None
            else np.asarray(dof_mask, dtype=bool).reshape(1, -1)[:, :26].copy()
        )
        if mir_mask is not None and mir_mask.any():
            if sdv is None:
                sdv = np.ones((1, 26), dtype=bool)
            if sdv.shape[1] >= 26:
                sdv[:, 20:26] &= ~mir_mask[None, :6]
        cb = collate_cerebellum(
            [payload],
            None,
            self.cfg,
            np.random.default_rng(0),
            s_dim_valid=sdv,
            fixed_specs=[spec],
            specs_are_eval=True,
        )
        out = {
            k: (v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v)))
            for k, v in cb.items()
        }
        if int(out["cb_block_id"].shape[1]) != self.rows(L):
            raise RuntimeError(
                f"cb serving: collated {int(out['cb_block_id'].shape[1])} rows, prompt has {self.rows(L)}"
            )
        return out
