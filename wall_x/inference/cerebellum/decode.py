"""Decode Cerebellum fields into the existing physical action contract."""

import hashlib

import numpy as np
import torch

from .data.statistics import CerebellumStatistics

ARM_COLS = (0, 10)


def _frame_seed(row):
    return int(
        hashlib.sha1(row.detach().float().cpu().numpy().tobytes()).hexdigest()[:15], 16
    )


class CerebellumDecoder:
    def __init__(self, model, dataset, manifest, nfe=10):
        self.model = model
        self.nfe = int(nfe)
        if self.nfe < 1:
            raise ValueError("num_inference_timesteps must be positive")
        cbc = dataset["processors"]["action"]["params"]["cerebellum"]
        self.r_repr = cbc.get("r_repr", "residual")
        if self.r_repr != "master":
            raise NotImplementedError(
                "Serving currently supports Cerebellum r_repr=master"
            )
        self.hook = CerebellumStatistics(
            cbc,
            (dataset.get("globals", {}).get("normalizer_config") or {}).get(
                "stats_file"
            ),
            action_masks={
                key: dataset["processors"]["action"]["params"].get(key)
                for key in ("mask_action_dims", "nan_abs_ge")
            },
            zero_center_smooth=manifest.get("zero_center_smooth"),
        )
        self.na = model.action_preprocessor.normalizer_action

    def _norm(self, name: str, eet: str | None):
        bare = str(name).split("/")[0]
        if not eet and "/" in str(name):
            eet = str(name).split("/", 1)[1]
        nb = self.hook.normalizer_for(bare, eet or None)
        if nb is None and bare == "mana_desktop":
            nb = self.hook.normalizer_for(
                "ex_normal", eet or "gripper-G"
            ) or self.hook.normalizer_for("ex_normal", None)
        if nb is None:
            raise RuntimeError(
                f"cb open-loop: no cerebellum statistics for {name!r} / {eet!r}"
            )
        return nb

    @staticmethod
    def _rows(cbn: dict[str, np.ndarray], b: int):
        from wall_x.model.cerebellum.rows import KIND_G

        r = np.nonzero(
            (cbn["cb_block_id"][b] == 0)
            & (cbn["cb_kind"][b] != KIND_G)
            & cbn["cb_row_valid"][b]
        )[0]
        return r, cbn["cb_offset"][b][r].astype(np.int64)

    def _decode(self, z: np.ndarray, nb, off: np.ndarray):
        S = nb.unnormalize_S(np.asarray(z[:, 0], dtype=np.float64), off)
        z_m = np.asarray(z[:, 1], dtype=np.float64)
        M = (
            nb.unnormalize_R(z_m, off)
            if getattr(nb, "r_master", False)
            else nb.unnormalize_R(z_m)
        )
        return S, M

    def _to_main(self, S, M, dv, off, T, D, *, follow_only=False):
        """[T, D] main-space rows (row k = offset k + 1) and the source of every element (0 none, 1 M, 2 S fallback,
        3 tail).  ``dv``: cb dim validity [rows, 2, 26] of these rows (field 1 = M)."""
        out = np.full((T, D), np.nan, dtype=np.float64)
        src = np.zeros((T, D), dtype=np.int8)
        for i, o in enumerate(off):
            k = int(o) - 1
            if k < 0 or k >= T:
                continue
            if o < off.max() or follow_only:  # Task A has a valid follow target at H
                for c in ARM_COLS:
                    pose, g = slice(c, c + 9), c + 9
                    if dv[i, 1, pose].all():
                        out[k, pose], src[k, pose] = M[i, pose], 1
                        if dv[i, 1, g]:
                            out[k, g], src[k, g] = M[i, g], 1
                    elif dv[i, 0, pose].all():
                        out[k, pose], src[k, pose] = S[i, pose], 2
                        if dv[i, 0, g]:
                            out[k, g], src[k, g] = S[i, g], 2
            if D > 20:
                tv = dv[i, 0, 20:D]
                out[k, 20:D] = np.where(tv, S[i, 20:D], np.nan)
                src[k, 20:D] = np.where(tv, 3, 0)
        return out, src

    def _noise(
        self, init_noise: torch.Tensor, cbn: dict[str, np.ndarray], shape
    ) -> torch.Tensor:
        """cb initial noise [B, R, 2, 26]: per-frame seeded, and on the M arm dims of offset o (1..T) the plain head's
        per-frame noise of main row o - 1 -- both models start from the same draw where their targets coincide."""
        B, R, F, C = shape
        out = np.stack(
            [
                torch.randn(
                    (R, F, C),
                    generator=torch.Generator().manual_seed(_frame_seed(init_noise[b])),
                ).numpy()
                for b in range(B)
            ]
        )
        main = init_noise.detach().float().cpu().numpy()
        T = main.shape[1]
        for b in range(B):
            r, off = self._rows(cbn, b)
            for i, o in zip(r, off):
                if 1 <= o <= T:
                    out[b, i, 1, :20] = main[b, o - 1, :20]
        return torch.as_tensor(out, dtype=torch.float32)

    def _decode_main(self, z: np.ndarray, cbn, names, eets, T: int, D: int):
        """Main-space rows [B, T, D] (physical, NaN where not scorable) and the commanded row count per sample."""
        B = z.shape[0]
        pred = np.full((B, T, D), np.nan, dtype=np.float64)
        valid = np.zeros(B, dtype=np.int64)
        for b in range(B):
            r, off = self._rows(cbn, b)
            if r.size == 0:
                continue
            nb = self._norm(names[b], eets[b] if b < len(eets) else None)
            S, M = self._decode(z[b][r], nb, off)
            follow_only = bool(np.all(cbn["cb_task"][b][r] == 0))
            pred[b], _ = self._to_main(
                S,
                M,
                np.asarray(cbn["cb_dim_valid"][b][r], dtype=bool),
                off,
                T,
                D,
                follow_only=follow_only,
            )
            valid[b] = int(min(T, max(int(off.max()) - (0 if follow_only else 1), 0)))
        return pred, valid

    @torch.no_grad()
    def __call__(self, model_input, cb, init_noise, action_horizon, action_dim):
        from wall_x.model.cerebellum.sample import sample

        device = model_input["input_ids"].device
        names = model_input["dataset_names"]
        batch = {
            k: v
            for k, v in model_input.items()
            if k not in ("action_dim", "action_horizon")
        }
        batch.update({k: v.to(device) for k, v in cb.items()})
        cbn = {k: v.detach().cpu().numpy() for k, v in cb.items()}
        noise = self._noise(init_noise, cbn, tuple(cb["cb_values"].shape)).to(device)
        sampler = getattr(self, "sampler", sample)
        z = sampler(self.model, batch, nfe=self.nfe, noise=noise).float().cpu().numpy()
        pred, valid = self._decode_main(
            z, cbn, names, [None] * len(names), action_horizon, action_dim
        )
        for b, count in enumerate(valid):
            if count <= 0:
                raise ValueError("Cerebellum produced no valid command rows")
            if count < action_horizon:
                pred[b, count:] = pred[b, count - 1]
        # Invalid DOFs are explicitly masked in the request. Never send NaNs on the wire.
        mask = model_input.get("dof_mask")
        valid_dof = (
            np.ones_like(pred, dtype=bool)
            if mask is None
            else np.broadcast_to(
                mask.detach().cpu().numpy().astype(bool).reshape(len(names), 1, -1),
                pred.shape,
            )
        )
        if not np.isfinite(pred[valid_dof]).all():
            raise ValueError("Cerebellum produced non-finite actions on a valid DOF")
        pred = np.where(valid_dof, pred, 0.0)
        pred_n = self.na.normalize_data(
            torch.as_tensor(pred, dtype=torch.float32, device=device), names
        )
        physical = self.na.unnormalize_data(pred_n, names)
        physical = torch.where(torch.tensor(valid_dof, device=device), physical, 0.0)
        return {
            "predict_action": physical,
            "predict_action_norm": pred_n,
            "valid_rows": torch.as_tensor(valid, device=device),
        }
