"""Cerebellum row embeddings and output heads for the AdaRMS action expert (Qwen3.5 path).

Ported from the 2602 midtrain implementation (wall_x/model/cerebellum/processor.py on
wallx_2602_sf_pushi, 75851b9 + the 2ed6981c9 R x-prediction change) to the core
ActionProcessor used by Qwen3.5, where time enters through ``adarms_cond`` instead of w2/w3:

    action_embed = w1([z_S ; a_S]) + cb_w1_R([z_R ; a_R])                    (cb_w1_R = 0 at init)
                   + cb_role(role one-hot) + cb_task + cb_offset + cb_kind     (all 0 at init)
    adarms_cond  = SiLU(time_mlp_out(SiLU(time_mlp_in(phi_mean))))            (the existing path)
                   + cb_time_delta(phi_halfdiff)                               (no bias, 0 at init)
    phi_mean = (phi(tau_S) + phi(tau_R)) / 2,  phi_halfdiff = (phi(tau_S) - phi(tau_R)) / 2

With tau_S == tau_R the embedding and the condition equal the existing single-field path bit for
bit, and cb_time_delta receives zero gradient.  The G context row has its own embedding
cb_g([G ; G_mask]) + cb_ctrl + cb_kind + cb_task.

Heads: v_S = action_proj_back(h) (the pretrained head; v-prediction unless ``cerebellum.s_param``
or the model's use_x_pred makes it x-prediction; loss in x space like TR-051's use_x_loss);
x_R = cb_out_R(h) (x-prediction by default, zero at init or copied from the S head).

All new parameters are ``model.action_processor.cb_*`` (FSDP / LR grouping key on the prefix) and
must be zeroed after the model's post_init (``reset_cerebellum_parameters``).

R initialisation (config ``cerebellum.r_init``, same semantics as midtrain's 2602 ``processor.py``):
    zero    (default) cb_w1_R = 0, cb_out_R = 0 -- as above.
    copy_s  cb_w1_R <- w1, cb_out_R <- action_proj_back (the pretrained S counterparts, same shapes,
            no bias), copied into the loaded state dict when the checkpoint carries no cb_ weights
            (``copy_s_into_state_dict``).  By default behind zero-initialised gates
                h   = w1([z_S ; a_S]) + g_in (.) cb_w1_R([z_R ; a_R])      g_in  [H]  (r_gate_in)
                x_R = g_out (.) cb_out_R(h)                                 g_out [26] (r_gate_out)
            (bit-identical to ``zero`` while both gates are 0); r_gate_in / r_gate_out = false gives
            midtrain's "nogate" variants (E1 bench v1: only those read committed R rows).

R input rows (config ``cerebellum.r_input``, 4B E1 10-01):
    all     (default) cb_w1_R([z_R ; a_R]) enters every row, the noisy generated R included.
    known   only rows whose R field is KNOWN (history / committed prefix) get the R input; a
            generated row's token stays w1([z_S ; a_S]) + ..., so no R noise is superimposed on the
            S input.  Meant for an x-predicted R (the head reads x_hat_R from the context).  4B E1:
            with R noise in every row the model suppressed the R input altogether (beta 0 on the
            committed R prefix, and with copy_s also on the S prefix).

Token layout (config ``cerebellum.token_layout``, user 10-01 scheme A, port of midtrain 73c8e14a4):
    shared  (default) one token per row carrying both fields, as above -- unchanged.
    dual    two tokens per row, adjacent and at the row's RoPE position (the data side puts 2 * R_max
            ``<|action|>`` tokens per action row): token 2r is the S token (the G token on a G row),
            token 2r+1 the R token, each with its own AdaRMS condition from the existing time path:
                h_S = w1([z_S ; a_S])         + cb_role([1hot_S ; 0]) + common + cb_field(S)
                h_R = cb_w1_R([z_R ; a_R])    + cb_role([0 ; 1hot_R]) + common + cb_field(R)
                cond_S = time_path(phi(tau_S)),  cond_R = time_path(phi(tau_R))   (no cb_time_delta)
                common = cb_task + cb_offset + cb_kind;  cb_field = 0 at init
            v_S = action_proj_back(S tokens), x_R = cb_out_R(R tokens).  r_init / gates / r_input act on the
            R input as above.  The R token of a G row or of a row whose R is ABSENT is invisible
            (forward.layout_args), so a task-A block is the plain S sequence.  Every module still runs
            exactly once per forward (stacked inputs), and cb_field is called as a module: a bare
            parameter read stays size 0 under DMuon.  The start is not bit-identical to the shared layout
            (the extra R keys enter attention).
"""

from __future__ import annotations

import torch
from torch import nn

FIELD_DIM = 26
N_ROLES = 3  # absent, known, generate
N_TASKS = 4
N_KINDS = 4  # G, history, current, future
N_CTRL = 3  # unknown, cartesian, rl_tele
G_DIM = 39
KIND_G = 0
CB_PARAM_NAMES = (
    "cb_w1_R",
    "cb_time_delta",
    "cb_out_R",
    "cb_role",
    "cb_task",
    "cb_offset",
    "cb_kind",
    "cb_g",
    "cb_ctrl",
    "cb_field",
)
# Lookup tables (the nn.Embedding ones and the one-hot role projection): optimized with AdamW like
# the token / position embeddings, not Muon (DMuon route in modeling_qwen3_5_act).
CB_TABLE_NAMES = ("cb_role", "cb_task", "cb_offset", "cb_kind", "cb_ctrl", "cb_field")
CB_GATE_NAMES = ("cb_gate_in_R", "cb_gate_out_R")  # 1-D (DMuon routes them to AdamW)
R_INITS = ("zero", "copy_s")
R_INPUTS = ("all", "known")
TOKEN_LAYOUTS = ("shared", "dual")


class RGate(nn.Module):
    """Elementwise gate as a submodule.  DMuon / FSDP materialise a module's parameters in that
    module's forward hook; ``embed_rows`` / ``output_heads`` never call the action processor
    itself, so a bare Parameter on it stays in its resharded (empty) state -- the first gated 4B
    E1 run (10-01) failed at step 0 with a size-0 gate.  Called like a module, the gate is gathered.
    """

    def __init__(self, n: int, init: float = 0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.full((n,), float(init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight.to(x.dtype)


ROLE_KNOWN_ID = 1


def attach_cerebellum(
    ap: nn.Module,
    L_max: int = 4,
    H_max: int = 32,
    r_init: str = "zero",
    r_gate_in=None,
    r_gate_out=None,
    r_gate_in_init: float = 0.0,
    r_gate_out_init: float = 0.0,
    r_input: str = "all",
    token_layout: str = "shared",
) -> nn.Module:
    """Add the Cerebellum parameters to a core ActionProcessor ``ap`` (AdaRMS variant).

    r_init: 'zero' | 'copy_s' (module doc); r_gate_in / r_gate_out default to (r_init == 'copy_s');
    token_layout: 'shared' | 'dual' (module doc)."""
    if r_init not in R_INITS:
        raise ValueError(f"cerebellum r_init must be one of {R_INITS}, got {r_init!r}")
    if token_layout not in TOKEN_LAYOUTS:
        raise ValueError(
            f"cerebellum token_layout must be one of {TOKEN_LAYOUTS}, got {token_layout!r}"
        )
    if r_input not in R_INPUTS:
        raise ValueError(
            f"cerebellum r_input must be one of {R_INPUTS}, got {r_input!r}"
        )
    if not getattr(ap.config, "proj_with_mask", True):
        raise ValueError(
            "cerebellum expects proj_with_mask=True (w1 takes [value ; mask])"
        )
    if not getattr(ap.config, "use_adarms", False):
        raise ValueError(
            "this cerebellum port targets the AdaRMS action expert (use_adarms=True)"
        )
    if ap.action_dim != FIELD_DIM:
        raise ValueError(
            f"cerebellum field width {FIELD_DIM} != action_dim {ap.action_dim}"
        )
    H = ap.action_hidden_size
    ap.cb_L_max, ap.cb_H_max = int(L_max), int(H_max)
    ap.cb_dual = token_layout == "dual"
    ap.cb_w1_R = nn.Linear(2 * FIELD_DIM, H, bias=False)
    if (
        not ap.cb_dual
    ):  # dual: each token keeps its own time condition, no shared-token correction
        ap.cb_time_delta = nn.Linear(H, H, bias=False)
    else:
        ap.cb_field = nn.Embedding(
            2, H
        )  # field type of a dual token: S 0, R 1 (zero at init)
    ap.cb_out_R = nn.Linear(H, FIELD_DIM, bias=False)
    ap.cb_role = nn.Linear(2 * N_ROLES, H, bias=False)
    ap.cb_task = nn.Embedding(N_TASKS, H)
    ap.cb_offset = nn.Embedding(L_max + H_max + 1, H)
    ap.cb_kind = nn.Embedding(N_KINDS, H)
    ap.cb_g = nn.Linear(2 * G_DIM, H, bias=False)
    ap.cb_ctrl = nn.Embedding(N_CTRL, H)
    ap.cb_r_init = r_init
    ap.cb_r_input = r_input
    ap.cb_r_gate_in_on = bool((r_init == "copy_s") if r_gate_in is None else r_gate_in)
    ap.cb_r_gate_out_on = bool(
        (r_init == "copy_s") if r_gate_out is None else r_gate_out
    )
    ap.cb_r_gate_in_init, ap.cb_r_gate_out_init = (
        float(r_gate_in_init),
        float(r_gate_out_init),
    )
    if ap.cb_r_gate_in_on:
        ap.cb_gate_in_R = RGate(H, r_gate_in_init)
    if ap.cb_r_gate_out_on:
        ap.cb_gate_out_R = RGate(FIELD_DIM, r_gate_out_init)
    reset_cerebellum_parameters(ap)
    return ap


@torch.no_grad()
def reset_cerebellum_parameters(ap: nn.Module) -> None:
    for name in CB_PARAM_NAMES:
        m = getattr(ap, name, None)
        if m is not None:
            m.weight.zero_()
    for name, init in zip(CB_GATE_NAMES, ("cb_r_gate_in_init", "cb_r_gate_out_init")):
        g = getattr(ap, name, None)
        if g is not None:
            g.weight.fill_(
                float(getattr(ap, init, 0.0))
            )  # 0 (default): bit-identical start


_COPY_S = (
    ("action_processor.w1.weight", "action_processor.cb_w1_R.weight"),
    ("action_processor.action_proj_back.weight", "action_processor.cb_out_R.weight"),
)


def _phi(ap: nn.Module, tau: torch.Tensor) -> torch.Tensor:
    """Sinusoidal time embedding of a [B, R] tau -> [B, R, H] (float32)."""
    B, R = tau.shape
    return ap.time_embed(tau.reshape(-1).float()).reshape(B, R, -1).to(torch.float32)


def _time_path(ap: nn.Module, phi: torch.Tensor) -> torch.Tensor:
    """The existing AdaRMS condition path of the core ActionProcessor."""
    t = phi.to(dtype=ap.time_mlp_in.weight.dtype)
    t = ap.act_fn(ap.time_mlp_in(t))
    return ap.act_fn(ap.time_mlp_out(t))


def embed_rows(
    ap: nn.Module, z, active, tau, role, kind, offset, task, G, G_mask, ctrl
):
    """Row embeddings and AdaRMS conditions.

    z, active: [B, R, 2, 26] noisy/clean values and active masks per field (S=0, R=1)
    tau: [B, R, 2] per-field time; role: [B, R, 2] int; kind / offset / task / ctrl: [B, R] int
    G, G_mask: [B, 39]
    Returns (h [B, R, action_hidden], adarms_cond [B, R, action_hidden]).
    """
    with torch.autocast("cuda", dtype=torch.float32):
        wdt = ap.w1.weight.dtype
        zS = torch.cat([z[:, :, 0], active[:, :, 0].to(z.dtype)], dim=-1).to(wdt)
        zR = torch.cat([z[:, :, 1], active[:, :, 1].to(z.dtype)], dim=-1).to(
            ap.cb_w1_R.weight.dtype
        )
        r_in = ap.cb_w1_R(zR)
        if getattr(ap, "cb_r_gate_in_on", False):
            r_in = ap.cb_gate_in_R(r_in)
        if getattr(ap, "cb_r_input", "all") == "known":
            r_in = r_in * (role[..., 1] == ROLE_KNOWN_ID).unsqueeze(-1).to(r_in.dtype)
        if getattr(ap, "cb_dual", False):
            return _dual_tokens(
                ap, ap.w1(zS), r_in, tau, role, kind, offset, task, G, G_mask, ctrl
            )
        h = ap.w1(zS) + r_in
        phi_S = _phi(ap, tau[..., 0])
        phi_R = _phi(ap, tau[..., 1])
        cond = _time_path(ap, (phi_S + phi_R) * 0.5)
        cond = cond + ap.cb_time_delta(
            ((phi_S - phi_R) * 0.5).to(ap.cb_time_delta.weight.dtype)
        )
        role_oh = torch.nn.functional.one_hot(
            role.long().clamp(0, N_ROLES - 1), N_ROLES
        )
        role_oh = role_oh.reshape(*role.shape[:-1], 2 * N_ROLES).to(
            ap.cb_role.weight.dtype
        )
        off_idx = (offset.long() + ap.cb_L_max).clamp(
            0, ap.cb_offset.num_embeddings - 1
        )
        # Every module runs exactly once per forward, whatever the batch holds: DMuon / FSDP
        # gather and reduce per hook boundary, so a module skipped on one rank desyncs the
        # collectives.  The G rows reuse the task / kind lookups of the row pass.
        e_task, e_kind = ap.cb_task(task.long()), ap.cb_kind(kind.long())
        h = h + ap.cb_role(role_oh) + e_task + ap.cb_offset(off_idx) + e_kind
        g_in = torch.cat([G, G_mask.to(G.dtype)], dim=-1).to(ap.cb_g.weight.dtype)
        h_g = ap.cb_g(g_in)[:, None, :] + ap.cb_ctrl(ctrl.long()) + e_kind + e_task
        h = torch.where((kind == KIND_G)[..., None], h_g, h)
    return h, cond


def _dual_tokens(
    ap: nn.Module, s_in, r_in, tau, role, kind, offset, task, G, G_mask, ctrl
):
    """token_layout='dual': per-row S / R input embeddings [B, R, H] -> tokens and AdaRMS conditions
    [B, 2R, H] each (row r -> token 2r S / G, token 2r+1 R).  Every module runs once on stacked inputs.
    """
    B, R = role.shape[:2]
    phi = _phi(ap, tau.reshape(B, 2 * R).float()).reshape(B, R, 2, -1)
    cond = _time_path(ap, phi)  # [B, R, 2, H]
    oh = torch.nn.functional.one_hot(
        role.long().clamp(0, N_ROLES - 1), N_ROLES
    )  # [B, R, 2, 3]
    zero = torch.zeros_like(oh[..., 0, :])
    role_in = torch.stack(
        [
            torch.cat([oh[..., 0, :], zero], dim=-1),
            torch.cat([zero, oh[..., 1, :]], dim=-1),
        ],
        dim=2,
    )  # [B, R, 2, 6]
    e_role = ap.cb_role(role_in.to(ap.cb_role.weight.dtype))
    off_idx = (offset.long() + ap.cb_L_max).clamp(0, ap.cb_offset.num_embeddings - 1)
    e_task, e_kind = ap.cb_task(task.long()), ap.cb_kind(kind.long())
    common = e_task + ap.cb_offset(off_idx) + e_kind  # [B, R, H]
    field = ap.cb_field(
        torch.arange(2, device=role.device).expand(B, R, 2)
    )  # [B, R, 2, H]
    h = (
        torch.stack([s_in, r_in.to(s_in.dtype)], dim=2)
        + e_role
        + common.unsqueeze(2)
        + field
    )
    g_in = torch.cat([G, G_mask.to(G.dtype)], dim=-1).to(ap.cb_g.weight.dtype)
    h_g = ap.cb_g(g_in)[:, None, :] + ap.cb_ctrl(ctrl.long()) + e_kind + e_task
    h_S = torch.where((kind == KIND_G)[..., None], h_g, h[:, :, 0])
    h = torch.stack([h_S, h[:, :, 1]], dim=2)
    return h.flatten(1, 2), cond.flatten(1, 2)


def output_heads(ap: nn.Module, h_rows: torch.Tensor):
    """h_rows [..., >= action_hidden] -> (v_S, x_R) each [..., 26] float32.
    token_layout='dual': h_rows [B, 2R, ...]; S from the even tokens, R from the odd ones -> [B, R, 26].
    """
    with torch.autocast("cuda", dtype=torch.float32):
        x = h_rows[..., : ap.action_hidden_size].to(torch.float32)
        if getattr(ap, "cb_dual", False):
            x = x.unflatten(-2, (-1, 2))
            x_S, x_Rt = x[..., 0, :], x[..., 1, :]
        else:
            x_S = x_Rt = x
        v_S = ap.action_proj_back(x_S.to(ap.action_proj_back.weight.dtype)).float()
        x_R = ap.cb_out_R(x_Rt.to(ap.cb_out_R.weight.dtype)).float()
        if getattr(ap, "cb_r_gate_out_on", False):
            x_R = ap.cb_gate_out_R(x_R)
    return v_S, x_R
