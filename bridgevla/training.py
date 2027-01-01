import os
import torch
from bridgevla.utils.trace_memory import filter_trace_memory_cache
IMAGE_SIZE = 224

def _parse_int_list_env(raw, fallback):
    values = []
    for item in str(raw or "").replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(max(1, int(item)))
        except ValueError:
            continue
    return values if values else list(fallback)


def _trace_sep_num_tokens():
    raw = os.environ.get("BRIDGEVLA_TRACE_SEP_NUM_TOKENS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    strides = _parse_int_list_env(
        os.environ.get("BRIDGEVLA_TRACE_SEP_WRITE_STRIDES", ""),
        [int(os.environ.get("BRIDGEVLA_TRACE_SEP_WRITE_STRIDE", "1"))],
    )
    return max(1, len(strides))


def _trace_sep_write_strides():
    num_tokens = _trace_sep_num_tokens()
    values = _parse_int_list_env(
        os.environ.get("BRIDGEVLA_TRACE_SEP_WRITE_STRIDES", ""),
        [int(os.environ.get("BRIDGEVLA_TRACE_SEP_WRITE_STRIDE", "1"))],
    )
    if len(values) < num_tokens:
        values.extend([values[-1]] * (num_tokens - len(values)))
    return values[:num_tokens]


def train_epoch(agent, batches):
    cameras = agent.cameras
    forward_only = False
    agent.train()
    agent.reset_gembench_episode_se3_aug_cache()
    agent._ee_trace.reset_training_episode_cache()
    trace_sep_state_cache = {}
    def move_tensors_to_device(d, device):
        if isinstance(d, dict):
            return {k: move_tensors_to_device(v, device) if isinstance(v, dict) else v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in d.items()}
        return d

    def build_trace_sep_state_inputs(raw_batch, state_cache, state_dim):
        num_tokens = _trace_sep_num_tokens()
        full_hidden_state = bool(
            getattr(agent._net_mod.mvt1, "trace_sep_full_hidden_state", False)
        )
        slot_tokens = int(getattr(agent._net_mod.mvt1, "trace_sep_slot_tokens", 1))
        hidden_dim = int(
            getattr(agent._net_mod.mvt1, "trace_sep_state_hidden_dim", state_dim)
        )
        vlm_dim = int(getattr(agent._net_mod.mvt1, "vlm_dim", 2048))
        tasks = list(raw_batch["tasks"])
        episode_indices = (
            torch.as_tensor(raw_batch["episode_idx"]).view(-1).detach().cpu().tolist()
        )
        sample_frames = (
            torch.as_tensor(raw_batch["sample_frame"]).view(-1).detach().cpu().tolist()
        )
        state_list = []
        anchor_state_list = []
        initialized_list = []
        reference_features_list = []
        anchor_tokens_list = []
        reference_img_list = []
        reference_pc_list = []
        reference_img_feat_list = []
        reset_mask = []
        for task, episode_idx, sample_frame in zip(
            tasks, episode_indices, sample_frames
        ):
            cache_key = (str(task), int(episode_idx))
            should_reset = int(sample_frame) <= 0 or cache_key not in state_cache
            reset_mask.append([bool(should_reset)] * num_tokens)
            cached_entry = state_cache.get(cache_key, None)
            cached_entry = filter_trace_memory_cache(cached_entry, trace_memory_mode)
            cached_state = None
            cached_anchor_state = None
            cached_initialized = None
            cached_reference_features = None
            cached_anchor_tokens = None
            cached_reference_img = None
            cached_reference_pc = None
            cached_reference_img_feat = None
            if isinstance(cached_entry, dict):
                cached_state = cached_entry.get("state", None)
                cached_anchor_state = cached_entry.get("anchor_state", None)
                cached_initialized = cached_entry.get("initialized", None)
                cached_reference_features = cached_entry.get("reference_features", None)
                cached_anchor_tokens = cached_entry.get("anchor_tokens", None)
                cached_reference_img = cached_entry.get("reference_img", None)
                cached_reference_pc = cached_entry.get("reference_pc", None)
                cached_reference_img_feat = cached_entry.get("reference_img_feat", None)
            else:
                cached_state = cached_entry
            if should_reset:
                cached_state = None
                cached_anchor_state = None
                cached_initialized = None
                cached_reference_features = None
                cached_anchor_tokens = None
                cached_reference_img = None
                cached_reference_pc = None
                cached_reference_img_feat = None
            default_state = torch.zeros(
                (num_tokens, slot_tokens, hidden_dim),
                dtype=torch.float32,
            ) if full_hidden_state else torch.zeros(
                (num_tokens, state_dim),
                dtype=torch.float32,
            )
            if cached_state is None:
                cached_state = default_state.clone()
            else:
                cached_state = torch.as_tensor(cached_state, dtype=torch.float32)
                if cached_state.ndim == default_state.ndim - 1:
                    cached_state = cached_state.unsqueeze(0)
                if tuple(cached_state.shape) != tuple(default_state.shape):
                    if (
                        cached_state.shape[0] == 1
                        and tuple(cached_state.shape[1:]) == tuple(default_state.shape[1:])
                    ):
                        cached_state = cached_state.expand_as(default_state).clone()
                    else:
                        cached_state = default_state.clone()
            if cached_anchor_state is None:
                cached_anchor_state = torch.zeros_like(default_state)
            else:
                cached_anchor_state = torch.as_tensor(
                    cached_anchor_state, dtype=torch.float32
                )
                if cached_anchor_state.ndim == default_state.ndim - 1:
                    cached_anchor_state = cached_anchor_state.unsqueeze(0)
                if tuple(cached_anchor_state.shape) != tuple(default_state.shape):
                    if (
                        cached_anchor_state.shape[0] == 1
                        and tuple(cached_anchor_state.shape[1:]) == tuple(default_state.shape[1:])
                    ):
                        cached_anchor_state = cached_anchor_state.expand_as(default_state).clone()
                    else:
                        cached_anchor_state = torch.zeros_like(default_state)
            if cached_initialized is None:
                cached_initialized = torch.zeros(num_tokens, dtype=torch.bool)
                if cached_entry is not None and not isinstance(cached_entry, dict):
                    cached_initialized = torch.ones(num_tokens, dtype=torch.bool)
            else:
                cached_initialized = torch.as_tensor(cached_initialized).view(-1).bool()
            if cached_initialized.shape[0] != num_tokens:
                if cached_initialized.shape[0] == 1:
                    cached_initialized = cached_initialized.expand(num_tokens).clone()
                else:
                    cached_initialized = cached_initialized[:num_tokens].clone()
            default_reference_features = torch.zeros((256, vlm_dim), dtype=torch.float32)
            if cached_reference_features is None:
                cached_reference_features = default_reference_features.clone()
            else:
                cached_reference_features = torch.as_tensor(
                    cached_reference_features, dtype=torch.float32
                )
                if tuple(cached_reference_features.shape) != tuple(default_reference_features.shape):
                    cached_reference_features = default_reference_features.clone()
            default_anchor_tokens = torch.zeros(
                (
                    int(getattr(agent._net_mod.mvt1, "_trace_anchor_flat_token_count")()),
                    vlm_dim,
                ),
                dtype=torch.float32,
            )
            if cached_anchor_tokens is None:
                cached_anchor_tokens = default_anchor_tokens.clone()
            else:
                cached_anchor_tokens = torch.as_tensor(
                    cached_anchor_tokens, dtype=torch.float32
                )
                if tuple(cached_anchor_tokens.shape) != tuple(default_anchor_tokens.shape):
                    cached_anchor_tokens = default_anchor_tokens.clone()
            reference_img_channels = int(getattr(agent._net_mod.mvt1, "img_feat_dim", 3))
            if bool(getattr(agent._net_mod.mvt1, "add_corr", False)):
                reference_img_channels += 3
            if bool(getattr(agent._net_mod.mvt1, "add_depth", False)):
                reference_img_channels += 1
            default_reference_img = torch.zeros(
                (
                    int(getattr(agent._net_mod.mvt1, "num_img", len(cameras))),
                    reference_img_channels,
                    int(getattr(agent._net_mod.mvt1, "img_size", IMAGE_SIZE)),
                    int(getattr(agent._net_mod.mvt1, "img_size", IMAGE_SIZE)),
                ),
                dtype=torch.float32,
            )
            if cached_reference_img is None:
                cached_reference_img = default_reference_img.clone()
            else:
                cached_reference_img = torch.as_tensor(
                    cached_reference_img, dtype=torch.float32
                )
                if tuple(cached_reference_img.shape) != tuple(default_reference_img.shape):
                    cached_reference_img = default_reference_img.clone()
            state_list.append(cached_state.to(dtype=torch.float32))
            anchor_state_list.append(cached_anchor_state.to(dtype=torch.float32))
            initialized_list.append(cached_initialized.clone())
            reference_features_list.append(cached_reference_features.clone())
            anchor_tokens_list.append(cached_anchor_tokens.clone())
            reference_img_list.append(cached_reference_img.clone())
            reference_pc_list.append(
                None
                if cached_reference_pc is None
                else torch.as_tensor(cached_reference_pc, dtype=torch.float32).clone()
            )
            reference_img_feat_list.append(
                None
                if cached_reference_img_feat is None
                else torch.as_tensor(cached_reference_img_feat, dtype=torch.float32).clone()
            )
        return (
            torch.stack(state_list, dim=0),
            torch.stack(anchor_state_list, dim=0),
            torch.stack(initialized_list, dim=0),
            torch.stack(reference_features_list, dim=0),
            torch.stack(anchor_tokens_list, dim=0),
            torch.stack(reference_img_list, dim=0),
            reference_pc_list,
            reference_img_feat_list,
            torch.tensor(reset_mask, dtype=torch.bool),
        )

    def build_trace_sep_write_mask(raw_batch):
        sample_frames = (
            torch.as_tensor(raw_batch["sample_frame"]).view(-1).detach().cpu()
        )
        write_masks = []
        for stride in _trace_sep_write_strides():
            stride = int(stride)
            if stride <= 1:
                write_masks.append((sample_frames % stride) == 0)
            else:
                write_masks.append(
                    (sample_frames > 0) & ((sample_frames % stride) == 0)
                )
        return torch.stack(write_masks, dim=1)

    def build_trace_reference_img_inputs(raw_batch, state_cache):
        tasks = list(raw_batch["tasks"])
        episode_indices = (
            torch.as_tensor(raw_batch["episode_idx"]).view(-1).detach().cpu().tolist()
        )
        sample_frames = (
            torch.as_tensor(raw_batch["sample_frame"]).view(-1).detach().cpu().tolist()
        )
        reference_img_channels = int(getattr(agent._net_mod.mvt1, "img_feat_dim", 3))
        if bool(getattr(agent._net_mod.mvt1, "add_corr", False)):
            reference_img_channels += 3
        if bool(getattr(agent._net_mod.mvt1, "add_depth", False)):
            reference_img_channels += 1
        default_reference_img = torch.zeros(
            (
                int(getattr(agent._net_mod.mvt1, "num_img", len(cameras))),
                reference_img_channels,
                int(getattr(agent._net_mod.mvt1, "img_size", IMAGE_SIZE)),
                int(getattr(agent._net_mod.mvt1, "img_size", IMAGE_SIZE)),
            ),
            dtype=torch.float32,
        )
        reference_img_list = []
        for task, episode_idx, sample_frame in zip(
            tasks, episode_indices, sample_frames
        ):
            cache_key = (str(task), int(episode_idx))
            cached_entry = state_cache.get(cache_key, None)
            cached_reference_img = None
            if isinstance(cached_entry, dict):
                cached_reference_img = cached_entry.get("reference_img", None)
            if int(sample_frame) <= 0 or cached_reference_img is None:
                reference_img_list.append(default_reference_img.clone())
                continue
            cached_reference_img = torch.as_tensor(
                cached_reference_img, dtype=torch.float32
            )
            if tuple(cached_reference_img.shape) != tuple(default_reference_img.shape):
                cached_reference_img = default_reference_img.clone()
            reference_img_list.append(cached_reference_img.clone())
        return torch.stack(reference_img_list, dim=0)

    def update_trace_sep_state_cache(
        raw_batch,
        trace_sep_state_out,
        trace_sep_anchor_state_out,
        trace_sep_initialized_out,
        trace_sep_reference_features_out,
        trace_anchor_tokens_out,
        trace_reference_img_out,
        trace_reference_pc_out,
        trace_reference_img_feat_out,
        state_cache,
    ):
        if trace_sep_state_out is None:
            return
        tasks = list(raw_batch["tasks"])
        episode_indices = (
            torch.as_tensor(raw_batch["episode_idx"]).view(-1).detach().cpu().tolist()
        )
        detached_states = trace_sep_state_out.detach().cpu()
        detached_anchor_states = (
            None
            if trace_sep_anchor_state_out is None
            else trace_sep_anchor_state_out.detach().cpu()
        )
        detached_initialized = (
            None
            if trace_sep_initialized_out is None
            else trace_sep_initialized_out.detach().cpu().bool()
        )
        detached_reference_features = (
            None
            if trace_sep_reference_features_out is None
            else trace_sep_reference_features_out.detach().cpu()
        )
        detached_anchor_tokens = (
            None if trace_anchor_tokens_out is None else trace_anchor_tokens_out.detach().cpu()
        )
        detached_reference_img = (
            None if trace_reference_img_out is None else trace_reference_img_out.detach().cpu()
        )
        detached_reference_pc = agent._clone_point_feature_list(
            trace_reference_pc_out,
            detach=True,
        )
        detached_reference_img_feat = agent._clone_point_feature_list(
            trace_reference_img_feat_out,
            detach=True,
        )
        for batch_idx, (task, episode_idx) in enumerate(zip(tasks, episode_indices)):
            cache_key = (str(task), int(episode_idx))
            state_cache[cache_key] = {
                "state": detached_states[batch_idx].clone(),
                "anchor_state": torch.zeros_like(detached_states[batch_idx]).clone()
                if detached_anchor_states is None
                else detached_anchor_states[batch_idx].clone(),
                "initialized": torch.ones(detached_states.shape[1], dtype=torch.bool)
                if detached_initialized is None
                else detached_initialized[batch_idx].view(-1).clone(),
                "reference_features": None
                if detached_reference_features is None
                else detached_reference_features[batch_idx].clone(),
                "anchor_tokens": None
                if detached_anchor_tokens is None
                else detached_anchor_tokens[batch_idx].clone(),
                "reference_img": None
                if detached_reference_img is None
                else detached_reference_img[batch_idx].clone(),
                "reference_pc": None
                if detached_reference_pc is None
                else detached_reference_pc[batch_idx].clone(),
                "reference_img_feat": None
                if detached_reference_img_feat is None
                else detached_reference_img_feat[batch_idx].clone(),
            }
            state_cache[cache_key] = filter_trace_memory_cache(
                state_cache[cache_key], trace_memory_mode
            )

    def update_trace_reference_img_cache(
        raw_batch,
        trace_reference_img_out,
        state_cache,
    ):
        if trace_reference_img_out is None:
            return
        tasks = list(raw_batch["tasks"])
        episode_indices = (
            torch.as_tensor(raw_batch["episode_idx"]).view(-1).detach().cpu().tolist()
        )
        detached_reference_img = trace_reference_img_out.detach().cpu()
        for batch_idx, (task, episode_idx) in enumerate(zip(tasks, episode_indices)):
            cache_key = (str(task), int(episode_idx))
            cached_entry = state_cache.get(cache_key, None)
            if not isinstance(cached_entry, dict):
                cached_entry = {}
            cached_entry["reference_img"] = detached_reference_img[batch_idx].clone()
            state_cache[cache_key] = cached_entry
    use_trace_sep_state = bool(
        getattr(agent._net_mod.mvt1, "_enable_trace_sep_token", False)
    )
    trace_memory_mode = agent._net_mod.trace_memory_mode
    use_trace_reference_img = bool(
        getattr(agent._net_mod.mvt1, "enable_ee_trace", False)
    )
    trace_sep_state_dim = int(
        getattr(agent._net_mod.mvt1, "trace_sep_state_dim", 64)
    )

    for iteration, raw_batch in enumerate(batches):
        batch = move_tensors_to_device(raw_batch, agent._device)
        batch["tasks"] = raw_batch["tasks"]
        batch["lang_goal"] = [[[item]] for item in raw_batch["lang_goal"]]
        trace_sep_state_in = None
        trace_sep_anchor_state_in = None
        trace_sep_initialized_in = None
        trace_sep_reference_features_in = None
        trace_anchor_tokens_in = None
        trace_reference_img_in = None
        trace_reference_pc_in = None
        trace_reference_img_feat_in = None
        trace_sep_reset_mask = None
        trace_sep_write_mask = None
        if use_trace_sep_state:
            (
                trace_sep_state_in,
                trace_sep_anchor_state_in,
                trace_sep_initialized_in,
                trace_sep_reference_features_in,
                trace_anchor_tokens_in,
                trace_reference_img_in,
                trace_reference_pc_in,
                trace_reference_img_feat_in,
                trace_sep_reset_mask,
            ) = build_trace_sep_state_inputs(
                raw_batch=raw_batch,
                state_cache=trace_sep_state_cache,
                state_dim=trace_sep_state_dim,
            )
            trace_sep_state_in = trace_sep_state_in.to(agent._device)
            trace_sep_anchor_state_in = trace_sep_anchor_state_in.to(agent._device)
            trace_sep_initialized_in = trace_sep_initialized_in.to(agent._device)
            trace_sep_reference_features_in = trace_sep_reference_features_in.to(agent._device)
            trace_anchor_tokens_in = trace_anchor_tokens_in.to(agent._device)
            trace_reference_img_in = trace_reference_img_in.to(agent._device)
            trace_sep_reset_mask = trace_sep_reset_mask.to(agent._device)
            trace_sep_write_mask = build_trace_sep_write_mask(raw_batch).to(
                agent._device
            )
        elif use_trace_reference_img:
            trace_reference_img_in = build_trace_reference_img_inputs(
                raw_batch=raw_batch,
                state_cache=trace_sep_state_cache,
            ).to(agent._device)
        update_args = {
            "cameras": cameras,
        }
        update_args.update(
            {
                "replay_sample": batch,
                "backprop": not bool(forward_only),
                "reset_log": (iteration == 0),
                "trace_sep_state_in": trace_sep_state_in,
                "trace_sep_anchor_state_in": trace_sep_anchor_state_in,
                "trace_sep_initialized_in": trace_sep_initialized_in,
                "trace_sep_reference_features_in": trace_sep_reference_features_in,
                "trace_anchor_tokens_in": trace_anchor_tokens_in,
                "trace_reference_img_in": trace_reference_img_in,
                "trace_reference_pc_in": trace_reference_pc_in,
                "trace_reference_img_feat_in": trace_reference_img_feat_in,
                "trace_sep_reset_mask": trace_sep_reset_mask,
                "trace_sep_write_mask": trace_sep_write_mask,
            }
        )
        out = agent.update_gembench(**update_args)
        if use_trace_sep_state:
            trace_sep_state_out = agent.consume_trace_sep_state_out()
            trace_sep_anchor_state_out = agent.consume_trace_sep_anchor_state_out()
            trace_sep_initialized_out = agent.consume_trace_sep_initialized_out()
            trace_sep_reference_features_out = (
                agent.consume_trace_sep_reference_features_out()
            )
            trace_anchor_tokens_out = agent.consume_trace_anchor_tokens_out()
            trace_reference_img_out = agent.consume_trace_reference_img_out()
            trace_reference_pc_out = agent.consume_trace_reference_pc_out()
            trace_reference_img_feat_out = (
                agent.consume_trace_reference_img_feat_out()
            )
            if trace_sep_state_out is None:
                raise RuntimeError(
                    "Trace memory token is enabled, but the network did not "
                    "return trace_sep_state_out."
                )
            update_trace_sep_state_cache(
                raw_batch=raw_batch,
                trace_sep_state_out=trace_sep_state_out,
                trace_sep_anchor_state_out=trace_sep_anchor_state_out,
                trace_sep_initialized_out=trace_sep_initialized_out,
                trace_sep_reference_features_out=trace_sep_reference_features_out,
                trace_anchor_tokens_out=trace_anchor_tokens_out,
                trace_reference_img_out=trace_reference_img_out,
                trace_reference_pc_out=trace_reference_pc_out,
                trace_reference_img_feat_out=trace_reference_img_feat_out,
                state_cache=trace_sep_state_cache,
            )
        elif use_trace_reference_img:
            trace_reference_img_out = agent.consume_trace_reference_img_out()
            update_trace_reference_img_cache(
                raw_batch=raw_batch,
                trace_reference_img_out=trace_reference_img_out,
                state_cache=trace_sep_state_cache,
            )

        yield out
    agent.finalize_gradient_accumulation()
