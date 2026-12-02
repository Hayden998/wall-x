"""Request-local preparation and bounded CUDA graph buckets for Cerebellum."""

from dataclasses import fields, is_dataclass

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
from wall_x.model.cerebellum.sample import X_PRED_CLAMP, _inner_batch


def tree_map(fn, value):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if is_dataclass(value):
        return type(value)(
            **{f.name: tree_map(fn, getattr(value, f.name)) for f in fields(value)}
        )
    if isinstance(value, dict):
        return {k: tree_map(fn, v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(tree_map(fn, v) for v in value)
    return value


def signature(value):
    if isinstance(value, torch.Tensor):
        return (
            "tensor",
            tuple(value.shape),
            tuple(value.stride()),
            str(value.dtype),
            str(value.device),
        )
    if is_dataclass(value):
        return (
            type(value).__name__,
            tuple((f.name, signature(getattr(value, f.name))) for f in fields(value)),
        )
    if isinstance(value, dict):
        return tuple((k, signature(v)) for k, v in sorted(value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(signature(v) for v in value)
    return value


def copy_inputs(dst, src):
    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif is_dataclass(dst):
        for f in fields(dst):
            copy_inputs(getattr(dst, f.name), getattr(src, f.name))
    elif isinstance(dst, dict):
        for k in dst:
            copy_inputs(dst[k], src[k])
    elif isinstance(dst, (tuple, list)):
        for a, b in zip(dst, src):
            copy_inputs(a, b)


class PreparedSampler:
    """Cache execution buffers, never observations, image features, or prefix KV."""

    def __init__(self, model, mode="prepared", max_buckets=6):
        self.model = model
        self.mode = mode
        self.max_buckets = max_buckets
        self.buckets = {}
        self.stats = {
            "preparations": 0,
            "captures": 0,
            "replays": 0,
            "bucket_limit_fallbacks": 0,
        }
        self.step = self._step

    def _step(self, z, t, cb, context):
        model = self.model
        ap = model.action_preprocessor
        role = cb["cb_role"].long()
        tau = torch.where(
            role == ROLE_KNOWN,
            torch.ones_like(role, dtype=torch.float32),
            torch.where(
                role == ROLE_GEN,
                t.expand(role.shape).float(),
                torch.zeros_like(role, dtype=torch.float32),
            ),
        )
        action, cond = embed(ap, cb, z, tau, z.device)
        hidden = context["inputs_embeds"]
        action = action[:, :, : model.config.vla_config.dim_inputs[1]].to(hidden.dtype)
        lm = model.model.language_model
        for layer in lm.layers[: lm.config.num_hidden_layers]:
            mask = (
                context["linear_attn_mask"]
                if layer.layer_type == "linear_attention"
                else context["causal_mask"]
            )
            hidden, action = layer(
                hidden,
                position_embeddings=context["position_embeddings"],
                attention_mask=mask,
                position_ids=context["position_ids"],
                past_key_values=None,
                use_cache=False,
                cache_position=context["cache_position"],
                action_embeds=action,
                action_mask=context["action_mask"],
                adarms_conds=cond,
                two_expert_layout=context["two_expert_layout"],
                **context["extra_kwargs"],
            )
        _, action = lm._apply_norm(hidden, action, cond)
        return output_heads(ap, action)

    def _ode(self, cb, context, noise, nfe):
        ap = self.model.action_preprocessor
        x = cb["cb_values"].float()
        dv, role = cb["cb_dim_valid"].bool(), cb["cb_role"].long()
        gen, known = (
            (role == ROLE_GEN).unsqueeze(-1) & dv,
            (role == ROLE_KNOWN).unsqueeze(-1) & dv,
        )
        z = torch.where(gen, noise, torch.where(known, x, torch.zeros_like(x)))
        times = ap.get_inference_times(nfe, x.device, torch.float32)
        sp, rp = (
            s_param(self.model.config.vla_config),
            r_param(self.model.config.vla_config),
        )
        for k in range(nfe):
            t = times[k]
            v_s, out_r = self.step(z, t, cb, context)
            z_s, z_r = z[:, :, 0], z[:, :, 1]
            if sp == "x":
                x_s = v_s
                v_s = (x_s - z_s) / torch.clamp(1.0 - t, min=X_PRED_CLAMP)
            else:
                x_s = z_s + (1.0 - t) * v_s
            if rp == "x":
                x_r = out_r
                v_r = (out_r - z_r) / torch.clamp(1.0 - t, min=X_PRED_CLAMP)
            else:
                x_r, v_r = z_r + (1.0 - t) * out_r, out_r
            step = (
                torch.stack([x_s, x_r], dim=2)
                if k == nfe - 1 and nfe > 10
                else z + (times[k + 1] - t) * torch.stack([v_s, v_r], dim=2)
            )
            z = torch.where(gen, step, z)
        return z

    @torch.no_grad()
    def __call__(self, model, batch, nfe=10, noise=None):
        # A graph must own its casts; the outer autocast cache dies after a
        # request and would leave captured kernels pointing at freed weights.
        with torch.autocast(
            "cuda",
            enabled=torch.is_autocast_enabled("cuda"),
            dtype=torch.get_autocast_dtype("cuda"),
            cache_enabled=False,
        ):
            return self._call(model, batch, nfe, noise)

    def _call(self, model, batch, nfe, noise):
        if model is not self.model or model.training or noise is None:
            raise ValueError("Acceleration requires an eval model and explicit noise")
        batch = dict(batch)
        cb = pop_cb(batch)
        ap = model.action_preprocessor
        role = cb["cb_role"].long()
        h, cond = embed(
            ap,
            cb,
            cb["cb_values"].float(),
            torch.zeros_like(role, dtype=torch.float32),
            noise.device,
        )
        context = model.model(
            **_inner_batch(model, batch),
            cb_action_embeds=h,
            cb_adarms_cond=cond,
            cb_layout=layout_args(cb, dual=getattr(ap, "cb_dual", False)),
            _cb_prepare_only=True,
        )
        self.stats["preparations"] += 1
        inputs = (cb, context, noise)
        if self.mode != "cuda_graph":
            return self._ode(*inputs, nfe)
        key = (
            nfe,
            signature(inputs),
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
        )
        if key not in self.buckets:
            if len(self.buckets) >= self.max_buckets:
                self.stats["bucket_limit_fallbacks"] += 1
                return self._ode(*inputs, nfe)
            static = tree_map(lambda t: t.detach().clone(), inputs)
            stream = torch.cuda.Stream(device=noise.device)
            stream.wait_stream(torch.cuda.current_stream(noise.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._ode(*static, nfe)
            torch.cuda.current_stream(noise.device).wait_stream(stream)
            torch.cuda.synchronize(noise.device)
            graph = torch.cuda.CUDAGraph()
            # Each bucket owns its workspace, independent of replay order.
            with torch.cuda.graph(graph, stream=stream):
                output = self._ode(*static, nfe)
            self.buckets[key] = (static, graph, output)
            self.stats["captures"] += 1
        static, graph, output = self.buckets[key]
        copy_inputs(static, inputs)
        graph.replay()
        self.stats["replays"] += 1
        # Do not expose reusable graph output storage to callers.
        return output.clone()

    def diagnostics(self):
        return dict(
            self.stats,
            mode=self.mode,
            buckets=len(self.buckets),
            max_buckets=self.max_buckets,
        )
