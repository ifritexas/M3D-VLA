# Adapted from https://github.com/NVlabs/RVT/blob/master/rvt/utils/rvt_utils.py
import pdb
import argparse
import os
import sys

import torch
from torch.nn.parallel import DistributedDataParallel as DDP


def _remap_trace_memory_checkpoint_for_current_model(checkpoint_state, model_state):
    remapped_state = {}
    summary = {
        "used_compatible_keys": 0,
        "shape_mismatch_keys": [],
        "skipped_missing_model_keys": [],
        "adapted_trace_sep_state_init": False,
        "seeded_trace_sep_token_embed": False,
    }

    for key, value in checkpoint_state.items():
        if key not in model_state:
            summary["skipped_missing_model_keys"].append(key)
            continue
        target = model_state[key]
        if torch.is_tensor(value) and torch.is_tensor(target):
            if tuple(value.shape) == tuple(target.shape):
                remapped_state[key] = value
                summary["used_compatible_keys"] += 1
            else:
                summary["shape_mismatch_keys"].append(
                    {
                        "key": key,
                        "ckpt": tuple(value.shape),
                        "model": tuple(target.shape),
                    }
                )
        else:
            remapped_state[key] = value
            summary["used_compatible_keys"] += 1

    trace_sep_state_key = None
    for key in model_state.keys():
        if key.endswith("trace_sep_state_init"):
            trace_sep_state_key = key
            break

    if trace_sep_state_key is None:
        return remapped_state, summary

    ckpt_trace_sep_state = checkpoint_state.get(trace_sep_state_key, None)
    model_trace_sep_state = model_state.get(trace_sep_state_key, None)
    if (
        ckpt_trace_sep_state is None
        or model_trace_sep_state is None
        or not torch.is_tensor(ckpt_trace_sep_state)
        or not torch.is_tensor(model_trace_sep_state)
    ):
        return remapped_state, summary

    prefix = trace_sep_state_key[: -len("trace_sep_state_init")]

    def _copy_token_prefix(ckpt_tensor, model_tensor):
        if (
            not torch.is_tensor(ckpt_tensor)
            or not torch.is_tensor(model_tensor)
            or ckpt_tensor.ndim < 2
            or ckpt_tensor.ndim != model_tensor.ndim
            or int(ckpt_tensor.shape[0]) != int(model_tensor.shape[0])
            or tuple(ckpt_tensor.shape[2:]) != tuple(model_tensor.shape[2:])
        ):
            return None

        adapted = model_tensor.detach().clone()
        num_tokens = min(int(adapted.shape[1]), int(ckpt_tensor.shape[1]))
        adapted[:, :num_tokens, ...] = ckpt_tensor[:, :num_tokens, ...].to(
            dtype=adapted.dtype,
            device=adapted.device,
        )
        return adapted

    token_embed_key = prefix + "trace_sep_token_embed"
    ckpt_token_embed = checkpoint_state.get(token_embed_key, None)
    model_token_embed = model_state.get(token_embed_key, None)

    copied_trace_sep_state = _copy_token_prefix(
        ckpt_trace_sep_state, model_trace_sep_state
    )
    if copied_trace_sep_state is not None:
        remapped_state[trace_sep_state_key] = copied_trace_sep_state
        summary["adapted_trace_sep_state_init"] = True

    copied_token_embed = _copy_token_prefix(ckpt_token_embed, model_token_embed)
    if copied_token_embed is not None:
        remapped_state[token_embed_key] = copied_token_embed
        summary["seeded_trace_sep_token_embed"] = True

    if copied_trace_sep_state is not None:
        return remapped_state, summary

    ckpt_input_proj_weight = checkpoint_state.get(
        prefix + "trace_sep_input_proj.weight", None
    )
    ckpt_input_proj_bias = checkpoint_state.get(
        prefix + "trace_sep_input_proj.bias", None
    )

    projected_trace_sep = None
    if ckpt_trace_sep_state.ndim == 3 and model_trace_sep_state.ndim == 4:
        if (
            torch.is_tensor(ckpt_input_proj_weight)
            and int(ckpt_input_proj_weight.shape[-1]) == int(ckpt_trace_sep_state.shape[-1])
        ):
            projected_trace_sep = torch.nn.functional.linear(
                ckpt_trace_sep_state.to(
                    dtype=ckpt_input_proj_weight.dtype,
                    device=ckpt_input_proj_weight.device,
                ),
                ckpt_input_proj_weight,
                (
                    ckpt_input_proj_bias.to(
                        dtype=ckpt_input_proj_weight.dtype,
                        device=ckpt_input_proj_weight.device,
                    )
                    if torch.is_tensor(ckpt_input_proj_bias)
                    else None
                ),
            ).to(
                dtype=model_trace_sep_state.dtype,
                device=model_trace_sep_state.device,
            )
        elif int(ckpt_trace_sep_state.shape[-1]) == int(model_trace_sep_state.shape[-1]):
            projected_trace_sep = ckpt_trace_sep_state.to(
                dtype=model_trace_sep_state.dtype,
                device=model_trace_sep_state.device,
            )

        if projected_trace_sep is not None:
            adapted = model_trace_sep_state.detach().clone()
            num_tokens = min(
                int(adapted.shape[1]),
                int(projected_trace_sep.shape[1]),
            )
            slot_tokens = int(adapted.shape[2])
            repeated = projected_trace_sep[:, :num_tokens, None, :].expand(
                -1, -1, slot_tokens, -1
            )
            adapted[:, :num_tokens, :, :] = repeated[:, :num_tokens, :, :]
            remapped_state[trace_sep_state_key] = adapted
            summary["adapted_trace_sep_state_init"] = True

            token_embed_key = prefix + "trace_sep_token_embed"
            model_token_embed = model_state.get(token_embed_key, None)
            if (
                token_embed_key not in checkpoint_state
                and torch.is_tensor(model_token_embed)
                and model_token_embed.ndim == 3
                and model_token_embed.shape[0] == projected_trace_sep.shape[0]
            ):
                seeded = model_token_embed.detach().clone()
                num_embed_tokens = min(
                    int(seeded.shape[1]),
                    int(projected_trace_sep.shape[1]),
                )
                seeded[:, :num_embed_tokens, :] = projected_trace_sep[
                    :, :num_embed_tokens, :
                ].to(
                    dtype=seeded.dtype,
                    device=seeded.device,
                )
                remapped_state[token_embed_key] = seeded
                summary["seeded_trace_sep_token_embed"] = True
    elif ckpt_trace_sep_state.ndim == 4 and model_trace_sep_state.ndim == 4:
        adapted = model_trace_sep_state.detach().clone()
        num_tokens = min(int(adapted.shape[1]), int(ckpt_trace_sep_state.shape[1]))
        num_slots = min(int(adapted.shape[2]), int(ckpt_trace_sep_state.shape[2]))
        hidden_dim = min(int(adapted.shape[3]), int(ckpt_trace_sep_state.shape[3]))
        adapted[:, :num_tokens, :num_slots, :hidden_dim] = ckpt_trace_sep_state[
            :, :num_tokens, :num_slots, :hidden_dim
        ].to(
            dtype=adapted.dtype,
            device=adapted.device,
        )
        remapped_state[trace_sep_state_key] = adapted
        summary["adapted_trace_sep_state_init"] = True

    return remapped_state, summary


def get_pc_img_feat(obs, pcd, bounds=None):
    """
    preprocess the data in the peract to our framework
    """
    bs = obs[0][0].shape[0]
    # concatenating the points from all the cameras
    # (bs, num_points, 3)
    pc = torch.cat([p.permute(0, 2, 3, 1).reshape(bs, -1, 3) for p in pcd], 1)
    _img_feat = [o[0] for o in obs]
    img_dim = _img_feat[0].shape[1]
    # (bs, num_points, 3)
    img_feat = torch.cat(
        [p.permute(0, 2, 3, 1).reshape(bs, -1, img_dim) for p in _img_feat], 1
    )

    img_feat = (img_feat + 1) / 2

    # x_min, y_min, z_min, x_max, y_max, z_max = bounds
    # inv_pnt = (
    #     (pc[:, :, 0] < x_min)
    #     | (pc[:, :, 0] > x_max)
    #     | (pc[:, :, 1] < y_min)
    #     | (pc[:, :, 1] > y_max)
    #     | (pc[:, :, 2] < z_min)
    #     | (pc[:, :, 2] > z_max)
    # )

    # # TODO: move from a list to a better batched version
    # pc = [pc[i, ~_inv_pnt] for i, _inv_pnt in enumerate(inv_pnt)]
    # img_feat = [img_feat[i, ~_inv_pnt] for i, _inv_pnt in enumerate(inv_pnt)]

    return pc, img_feat


def move_pc_in_bound(pc, img_feat, bounds, no_op=False):
    """
    :param no_op: no operation
    """
    if no_op:
        return pc, img_feat

    x_min, y_min, z_min, x_max, y_max, z_max = bounds
    inv_pnt = (
        (pc[:, :, 0] < x_min)
        | (pc[:, :, 0] > x_max)
        | (pc[:, :, 1] < y_min)
        | (pc[:, :, 1] > y_max)
        | (pc[:, :, 2] < z_min)
        | (pc[:, :, 2] > z_max)
        | torch.isnan(pc[:, :, 0])
        | torch.isnan(pc[:, :, 1])
        | torch.isnan(pc[:, :, 2])
    )

    # TODO: move from a list to a better batched version
    pc = [pc[i, ~_inv_pnt] for i, _inv_pnt in enumerate(inv_pnt)]
    img_feat = [img_feat[i, ~_inv_pnt] for i, _inv_pnt in enumerate(inv_pnt)]
    return pc, img_feat


def _env_flag_enabled(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class _NoopSummaryWriter:
    def add_image(self, *args, **kwargs):
        pass

    def add_histogram(self, *args, **kwargs):
        pass

    def add_text(self, *args, **kwargs):
        pass

    def add_scalar(self, *args, **kwargs):
        pass

    def flush(self):
        pass

    def close(self):
        pass


class TensorboardManager:
    def __init__(self, path):
        if _env_flag_enabled("BRIDGEVLA_DISABLE_TENSORBOARD", default=False):
            self.writer = _NoopSummaryWriter()
        else:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(path)

    def update(self, split, step, vals):
        for k, v in vals.items():
            if "image" in k:
                for i, x in enumerate(v):
                    self.writer.add_image(f"{split}_{step}", x, i)
            elif "hist" in k:
                if isinstance(v, list):
                    self.writer.add_histogram(k, v, step)
                elif isinstance(v, dict):
                    hist_id = {}
                    for i, idx in enumerate(sorted(v.keys())):
                        self.writer.add_histogram(f"{split}_{k}_{step}", v[idx], i)
                        hist_id[i] = idx
                    self.writer.add_text(f"{split}_{k}_{step}_id", f"{hist_id}")
                else:
                    assert False
            else:
                self.writer.add_scalar("%s_%s" % (split, k), v, step)

    def close(self):
        self.writer.flush()
        self.writer.close()


class ForkedPdb(pdb.Pdb):
    """A Pdb subclass that may be used
    from a forked multiprocessing child

    """

    def interaction(self, *args, **kwargs):
        _stdin = sys.stdin
        try:
            sys.stdin = open("/dev/stdin")
            pdb.Pdb.interaction(self, *args, **kwargs)
        finally:
            sys.stdin = _stdin

def get_num_feat(cfg):
    num_feat = cfg.num_rotation_classes * 3
    # 2 for grip, 2 for collision
    num_feat += 4
    return num_feat


def _remap_legacy_key_for_lora_wrapped_model(key, target_keys):
    candidates = [key]

    if key.startswith("mvt1.model."):
        suffix = key[len("mvt1.model.") :]
        base_model_key = f"mvt1.model.base_model.model.{suffix}"
        candidates.append(base_model_key)

        if base_model_key.endswith(".weight"):
            candidates.append(
                base_model_key[: -len(".weight")] + ".base_layer.weight"
            )

    for candidate in candidates:
        if candidate in target_keys:
            return candidate

    return None


def _remap_legacy_checkpoint_for_lora_wrapped_model(checkpoint_state, target_state):
    target_keys = set(target_state.keys())
    remapped_state = {}

    for key, value in checkpoint_state.items():
        mapped_key = _remap_legacy_key_for_lora_wrapped_model(key, target_keys)
        if mapped_key is not None:
            remapped_state[mapped_key] = value

    return remapped_state


def atomic_torch_save(payload, path):
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def get_training_state_checkpoint_path(model_checkpoint_path):
    directory, filename = os.path.split(model_checkpoint_path)
    stem, ext = os.path.splitext(filename)
    if ext != ".pth":
        return None
    if not stem.startswith("model_") or stem.startswith("model_ema_"):
        return None
    suffix = stem[len("model_") :]
    if suffix == "":
        return None
    return os.path.join(directory, f"train_state_{suffix}.pth")


def load_agent_checkpoint(agent_path):
    return torch.load(agent_path, map_location="cpu")


def load_training_resume_checkpoint(agent_path):
    checkpoint = load_agent_checkpoint(agent_path)
    if checkpoint.get("training_state") is not None or checkpoint.get("ema_state") is not None:
        return checkpoint

    training_state_path = get_training_state_checkpoint_path(agent_path)
    if training_state_path is None or not os.path.exists(training_state_path):
        return checkpoint

    training_state_checkpoint = load_agent_checkpoint(training_state_path)
    if int(training_state_checkpoint.get("epoch", -1)) != int(checkpoint.get("epoch", -2)):
        print(
            "WARNING: skip split training-state checkpoint due to epoch mismatch: "
            f"model={agent_path} epoch={checkpoint.get('epoch')} "
            f"train_state={training_state_path} epoch={training_state_checkpoint.get('epoch')}"
        )
        return checkpoint

    merged_checkpoint = dict(checkpoint)
    for key in ("training_state", "ema_state"):
        if key in training_state_checkpoint:
            merged_checkpoint[key] = training_state_checkpoint[key]
    return merged_checkpoint


def _load_agent_from_checkpoint(checkpoint, agent=None, only_epoch=False):
    epoch = checkpoint["epoch"]

    if not only_epoch:
        if hasattr(agent, "_q"):
            model = agent._q
        elif hasattr(agent, "_network"):
            model = agent._network

        if isinstance(model, DDP):
            model = model.module

        model_uses_lora = (
            hasattr(model, "uses_lora_checkpoint") and model.uses_lora_checkpoint()
        )
        checkpoint_uses_lora = bool(
            (checkpoint.get("lora_metadata", {}) or {}).get("use_lora", False)
        )

        if model_uses_lora and not checkpoint_uses_lora:
            remapped_state = _remap_legacy_checkpoint_for_lora_wrapped_model(
                checkpoint["model_state"], model.state_dict()
            )
            if len(remapped_state) > 0:
                missing_keys, unexpected_keys = model.load_state_dict(
                    remapped_state, strict=False
                )
                print(
                    "INFO: remapped legacy checkpoint for LoRA-wrapped model "
                    f"(loaded={len(remapped_state)}, "
                    f"missing={len(missing_keys)}, "
                    f"unexpected={len(unexpected_keys)})"
                )
                return epoch

        if getattr(getattr(model, "mvt1", None), "memory_position_probe", None) is not None:
            # Old policy checkpoints have no probe; only those new keys may be absent.
            expected = model.state_dict()
            saved = checkpoint["model_state"]
            missing = set(expected) - set(saved)
            unexpected = set(saved) - set(expected)
            if unexpected or any(
                "memory_position_probe." not in key and "memory_heatmap_probe." not in key
                for key in missing
            ):
                raise RuntimeError(
                    f"Probe checkpoint mismatch: missing={sorted(missing)}, "
                    f"unexpected={sorted(unexpected)}"
                )
            model.load_state_dict(saved, strict=False)
            for stage in (getattr(model, "mvt1", None), getattr(model, "mvt2", None)):
                probe = getattr(stage, "memory_heatmap_probe", None)
                if probe is not None and not any("memory_heatmap_probe." in key for key in saved):
                    # Copy after policy loading so initialization uses the trained head.
                    if probe.heatmap_head is None:
                        probe.attach_heatmap_head(stage.up0)
                    else:
                        probe.heatmap_head.load_state_dict(stage.up0.state_dict())
            return epoch

        try:
            model.load_state_dict(checkpoint["model_state"])
        except RuntimeError:
            try:
                print(
                    "WARNING: loading states in mvt1. "
                    "Be cautious if you are using a two stage network."
                )
                model.mvt1.load_state_dict(checkpoint["model_state"])
            except RuntimeError:
                remapped_state, remap_summary = _remap_trace_memory_checkpoint_for_current_model(
                    checkpoint["model_state"], model.state_dict()
                )
                print(
                    "WARNING: loading remapped checkpoint with strict=False.",
                    remap_summary,
                )
                missing_keys, unexpected_keys = model.load_state_dict(
                    remapped_state, strict=False
                )
                print(
                    "INFO: remapped checkpoint load result "
                    f"(loaded={len(remapped_state)}, "
                    f"missing={len(missing_keys)}, "
                    f"unexpected={len(unexpected_keys)})"
                )
    return epoch


def load_agent(agent_path, agent=None, only_epoch=False, checkpoint=None):
    if checkpoint is None:
        checkpoint = load_agent_checkpoint(agent_path)
    return _load_agent_from_checkpoint(
        checkpoint,
        agent=agent,
        only_epoch=only_epoch,
    )



