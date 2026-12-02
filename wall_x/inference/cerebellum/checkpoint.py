"""Strict learned-weight checks and explicit handling of saved statistics."""

import torch


def verify_checkpoint(model, state_dict, load_result, normalizers, dataset_key):
    prefixes = tuple(
        f"model.action_processor.normalizer_{kind}." for kind in ("action", "propri")
    )
    missing = list(load_result.missing_keys)
    output = model.get_output_embeddings()
    tied = output is not None and output.weight is model.get_input_embeddings().weight
    if tied and "lm_head.weight" in missing:
        missing.remove("lm_head.weight")
    unexpected = [
        key for key in load_result.unexpected_keys if not key.startswith(prefixes)
    ]
    if missing or unexpected:
        raise RuntimeError(
            f"Incomplete Cerebellum weights: missing={missing}, unexpected={unexpected}"
        )
    checked = []
    for kind, normalizer in normalizers.items():
        for name, value in normalizer.state_dict().items():
            if name.split(".", 1)[-1] != dataset_key:
                continue
            key = f"model.action_processor.normalizer_{kind}.{name}"
            if key not in state_dict:
                raise RuntimeError(
                    f"Checkpoint does not contain active normalizer tensor: {key}"
                )
            saved = state_dict[key]
            if saved.shape != value.shape or not torch.equal(
                saved.cpu().float(), value.cpu().float()
            ):
                raise RuntimeError(
                    f"External normalizer disagrees with checkpoint: {key}"
                )
            checked.append(key)
    if len(checked) != 4:
        raise RuntimeError(
            f"Expected action/proprio min and delta for {dataset_key}, checked {checked}"
        )
    return {
        "missing_learned_keys": missing,
        "unexpected_learned_keys": unexpected,
        "tied_lm_head": tied,
        "normalizer_tensors_verified": len(checked),
        "saved_tensor_count": len(state_dict),
    }
