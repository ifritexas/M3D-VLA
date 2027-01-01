'''
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
Adapted from https://github.com/NVlabs/RVT/blob/master/rvt/mvt/mvt_single.py
Therefore, the code is also under the NVIDIA Source Code License

Author: Peiyan Li
Email: peiyan.li@cripac.ia.ac.cn
'''
import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
import bridgevla.mvt.utils as mvt_utils
import os
import threading
import time
from bridgevla.mvt.attn import (
    FixedPositionalEncoding,
)
from bridgevla.mvt.raft_utils import ConvexUpSample
from PIL import Image

TRACEVLA_PROMPT_TEMPLATE = (
    "You are given two sets of projected robot-view images: one with the "
    "original observation, and another one marked with historical motion traces "
    "over the same views, separated by a special separator token. What action "
    "should the robot take to {goal}?"
)

TRACEVLA_GROUPED_PROMPT_TEMPLATE = (
    "You are given two aligned groups of projected robot-view images: the first "
    "group shows the original observation, and the second group shows the same "
    "views marked with historical motion traces. What action should the robot "
    "take to {goal}?"
)


def _parse_int_list_env(raw_value, default_values):
    raw_value = "" if raw_value is None else str(raw_value).strip()
    if raw_value == "":
        return [int(v) for v in default_values]
    values = []
    for item in raw_value.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(int(item))
        except ValueError:
            continue
    return values if values else [int(v) for v in default_values]


def _parse_float_list_env(raw_value, default_values):
    raw_value = "" if raw_value is None else str(raw_value).strip()
    if raw_value == "":
        return [float(v) for v in default_values]
    values = []
    for item in raw_value.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(float(item))
        except ValueError:
            continue
    return values if values else [float(v) for v in default_values]


def _env_flag_enabled(name, default=False):
    raw_value = os.environ.get(name, "")
    if raw_value == "":
        return bool(default)
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _run_with_heartbeat(label, fn):
    interval = max(
        1,
        int(os.environ.get("BRIDGEVLA_INIT_HEARTBEAT_SECONDS", "15")),
    )
    start_time = time.time()
    stop_event = threading.Event()

    def _heartbeat():
        while not stop_event.wait(interval):
            elapsed = time.time() - start_time
            print(
                f"[BridgeVLA] {label} still running elapsed={elapsed:.1f}s pid={os.getpid()}",
                flush=True,
            )

    heartbeat_thread = threading.Thread(
        target=_heartbeat,
        name=f"bridgevla-heartbeat-{label}",
        daemon=True,
    )
    heartbeat_thread.start()
    try:
        result = fn()
    except Exception:
        elapsed = time.time() - start_time
        print(
            f"[BridgeVLA] {label} failed after {elapsed:.1f}s",
            flush=True,
        )
        raise
    else:
        elapsed = time.time() - start_time
        print(
            f"[BridgeVLA] {label} finished in {elapsed:.1f}s",
            flush=True,
        )
        return result
    finally:
        stop_event.set()
        heartbeat_thread.join(timeout=0.1)


class TraceMemoryReconBlock(nn.Module):
    def __init__(self, dim, nhead, ff_dim, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            dim,
            nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
        )
        self.ff_dropout = nn.Dropout(dropout)

    def forward(self, query, memory):
        attn_out, _ = self.cross_attn(
            self.query_norm(query),
            self.memory_norm(memory),
            self.memory_norm(memory),
            need_weights=False,
        )
        query = query + attn_out
        query = query + self.ff_dropout(self.ff(self.ff_norm(query)))
        return query



class MVT(nn.Module):
    def __init__(
        self,
        depth,
        img_size,
        img_feat_dim,
        feat_dim,
        im_channels,
        activation,
        decoder_dropout,
        img_patch_size,
        final_dim,
        self_cross_ver,
        add_corr,
        norm_corr,
        add_pixel_loc,
        add_depth,
        rend_three_views,
        use_point_renderer,
        pe_fix,
        feat_ver,
        wpt_img_aug,
        inp_pre_pro,
        inp_pre_con,
        cvx_up,
        xops,
        rot_ver,
        num_rot,
        renderer_device="cuda:0",
        renderer=None,
        no_feat=False,
        load_pretrain=False,
        pretrain_path=None,
        use_lora=False,
        train_paligemma_base=False,
        lora_vision_r=108,
        lora_language_r=64,
        lora_vision_alpha=None,
        lora_language_alpha=None,
        lora_vision_start_layer_ratio=0.0,
        lora_language_start_layer_ratio=0.0,
        lora_include_projector=False,
        lora_dropout=0.05,
        num_action_heads=1,
    ):
        super().__init__()
        self.depth = depth
        self.img_feat_dim = img_feat_dim
        self.img_size = img_size
        self.im_channels = im_channels
        self.img_patch_size = img_patch_size
        self.final_dim = final_dim
        self.decoder_dropout = decoder_dropout
        self.self_cross_ver = self_cross_ver
        self.add_corr = add_corr
        self.norm_corr = norm_corr
        self.add_pixel_loc = add_pixel_loc
        self.add_depth = add_depth
        self.pe_fix = pe_fix
        self.feat_ver = feat_ver
        self.wpt_img_aug = wpt_img_aug
        self.inp_pre_pro = inp_pre_pro
        self.inp_pre_con = inp_pre_con
        self.cvx_up = cvx_up
        self.use_point_renderer = use_point_renderer
        self.rot_ver = rot_ver
        self.num_rot = num_rot
        self.no_feat = no_feat
        self.num_action_heads = max(1, int(num_action_heads))
        self._uses_lora = bool(use_lora)
        self._train_paligemma_base = bool(train_paligemma_base)
        self._lora_metadata = {
            "use_lora": bool(use_lora),
            "train_paligemma_base": bool(train_paligemma_base),
            "lora_vision_r": int(lora_vision_r),
            "lora_language_r": int(lora_language_r),
            "lora_vision_alpha": (
                int(lora_vision_alpha) if lora_vision_alpha is not None else None
            ),
            "lora_language_alpha": (
                int(lora_language_alpha) if lora_language_alpha is not None else None
            ),
            "lora_vision_start_layer_ratio": float(lora_vision_start_layer_ratio),
            "lora_language_start_layer_ratio": float(lora_language_start_layer_ratio),
            "lora_include_projector": bool(lora_include_projector),
            "lora_dropout": float(lora_dropout),
        }

        if self.cvx_up:
            assert not self.inp_pre_con, (
                "When using the convex upsampling, we do not concatenate"
                " features from input_preprocess to the features used for"
                " prediction"
            )

        print(f"MVT Vars: {vars(self)}")

        assert not renderer is None
        self.renderer = renderer
        self.num_img = self.renderer.num_img
        # Modify it to adapt to vlm. 16**2 is the number of patches in the image
        self.num_pat_img = 16  

        inp_img_feat_dim = self.img_feat_dim
        if self.add_corr:
            inp_img_feat_dim += 3
        if self.add_pixel_loc:
            inp_img_feat_dim += 3
            self.pixel_loc = torch.zeros(
                (self.num_img, 3, self.img_size, self.img_size)
            )
            self.pixel_loc[:, 0, :, :] = (
                torch.linspace(-1, 1, self.num_img).unsqueeze(-1).unsqueeze(-1)
            )
            self.pixel_loc[:, 1, :, :] = (
                torch.linspace(-1, 1, self.img_size).unsqueeze(0).unsqueeze(-1)
            )
            self.pixel_loc[:, 2, :, :] = (
                torch.linspace(-1, 1, self.img_size).unsqueeze(0).unsqueeze(0)
            )
        if self.add_depth:
            inp_img_feat_dim += 1


        # Hardcoded for vlm
        self.vlm_dim=2048
        self._use_trace_language_prompt = (
            os.environ.get("BRIDGEVLA_TRACE_LANGUAGE_PROMPT", "0").strip().lower()
            in {"1", "true", "yes"}
        )
        self._use_grouped_trace_prompt = (
            os.environ.get("BRIDGEVLA_ENABLE_TRACE_MEMORY_TOKEN", "0")
            .strip()
            .lower()
            not in {"1", "true", "yes", "on"}
        )
        self._enable_trace_sep_token = (
            os.environ.get("BRIDGEVLA_ENABLE_TRACE_MEMORY_TOKEN", "0")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )
        self.enable_trace_memory_recon = (
            os.environ.get("BRIDGEVLA_ENABLE_TRACE_MEMORY_RECON", "0")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )
        self.enable_xyz_trace_tokens = _env_flag_enabled(
            "BRIDGEVLA_ENABLE_XYZ_TRACE_TOKENS",
            default=False,
        )
        self.xyz_trace_num_traces = max(
            1,
            int(os.environ.get("BRIDGEVLA_XYZ_TRACE_NUM_TRACES", "3")),
        )
        self.xyz_trace_points_per_trace = max(
            2,
            int(os.environ.get("BRIDGEVLA_XYZ_TRACE_POINTS_PER_TRACE", "16")),
        )
        self.xyz_trace_hidden_dim = max(
            1,
            int(os.environ.get("BRIDGEVLA_XYZ_TRACE_MLP_DIM", "256")),
        )
        if self.enable_xyz_trace_tokens:
            self.xyz_trace_mlp = nn.Sequential(
                nn.Linear(3, self.xyz_trace_hidden_dim),
                nn.SiLU(),
                nn.Linear(self.xyz_trace_hidden_dim, self.vlm_dim),
            )
            self.xyz_trace_point_time_embed = nn.Parameter(
                torch.empty(1, self.xyz_trace_points_per_trace, self.vlm_dim)
            )
            self.xyz_trace_level_time_embed = nn.Parameter(
                torch.empty(1, self.xyz_trace_num_traces, self.vlm_dim)
            )
            nn.init.normal_(self.xyz_trace_point_time_embed, mean=0.0, std=0.02)
            nn.init.normal_(self.xyz_trace_level_time_embed, mean=0.0, std=0.02)
        else:
            self.xyz_trace_mlp = None
            self.register_parameter("xyz_trace_point_time_embed", None)
            self.register_parameter("xyz_trace_level_time_embed", None)
        default_trace_sep_strides = _parse_int_list_env(
            os.environ.get("BRIDGEVLA_TRACE_SEP_WRITE_STRIDES", ""),
            [int(os.environ.get("BRIDGEVLA_TRACE_SEP_WRITE_STRIDE", "1"))],
        )
        default_trace_anchor_num_tokens = max(
            0,
            int(os.environ.get("BRIDGEVLA_TRACE_ANCHOR_NUM_TOKENS", "32")),
        )
        default_trace_anchor_slot_tokens = max(
            1,
            int(os.environ.get("BRIDGEVLA_TRACE_ANCHOR_SLOT_TOKENS", "1")),
        )
        raw_trace_token_count = max(
            1,
            int(
                os.environ.get(
                    "BRIDGEVLA_TRACE_SEP_NUM_TOKENS",
                    str(len(default_trace_sep_strides)),
                )
            ),
        )
        trace_sep_state_dim_env = os.environ.get(
            "BRIDGEVLA_TRACE_SEP_STATE_DIM", ""
        ).strip()
        self.trace_sep_state_dim = int(
            trace_sep_state_dim_env if trace_sep_state_dim_env else "256"
        )
        self.trace_sep_full_hidden_state = (
            os.environ.get("BRIDGEVLA_TRACE_SEP_FULL_HIDDEN_STATE", "0")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )
        default_trace_sep_slot_tokens = (
            [24, 12] if self.trace_sep_full_hidden_state else [1]
        )
        parsed_trace_sep_slot_tokens = _parse_int_list_env(
            os.environ.get("BRIDGEVLA_TRACE_SEP_SLOT_TOKENS", ""),
            default_trace_sep_slot_tokens,
        )
        if len(parsed_trace_sep_slot_tokens) < raw_trace_token_count:
            parsed_trace_sep_slot_tokens.extend(
                [parsed_trace_sep_slot_tokens[-1]]
                * (raw_trace_token_count - len(parsed_trace_sep_slot_tokens))
            )
        if self.trace_sep_full_hidden_state:
            self.trace_sep_state_hidden_dim = int(self.vlm_dim)
        else:
            self.trace_sep_state_hidden_dim = int(self.trace_sep_state_dim)
        if len(default_trace_sep_strides) < raw_trace_token_count:
            default_trace_sep_strides.extend(
                [default_trace_sep_strides[-1]]
                * (raw_trace_token_count - len(default_trace_sep_strides))
            )
        raw_trace_sep_write_strides = tuple(
            max(1, int(v)) for v in default_trace_sep_strides[: raw_trace_token_count]
        )
        raw_trace_sep_slot_tokens_per_token = tuple(
            max(1, int(v)) for v in parsed_trace_sep_slot_tokens[: raw_trace_token_count]
        )
        trace_sep_reference_stride_threshold_env = os.environ.get(
            "BRIDGEVLA_TRACE_SEP_REFERENCE_STRIDE_THRESHOLD", ""
        ).strip()
        self.trace_sep_reference_stride_threshold = max(
            1,
            int(
                trace_sep_reference_stride_threshold_env
                if trace_sep_reference_stride_threshold_env
                else "10"
            ),
        )
        trace_anchor_mode_env = os.environ.get("BRIDGEVLA_TRACE_ANCHOR_MODE", None)
        if trace_anchor_mode_env is None:
            self.trace_anchor_mode = "projected"
        else:
            self.trace_anchor_mode = trace_anchor_mode_env.strip().lower()
            if not self.trace_anchor_mode:
                default_trace_anchor_num_tokens = 0
                self.trace_anchor_mode = "projected"
        if self.trace_anchor_mode not in {"projected", "raw_topview"}:
            raise ValueError(
                "Unsupported BRIDGEVLA_TRACE_ANCHOR_MODE="
                f"{self.trace_anchor_mode!r}"
            )
        self.trace_sep_memory_cfg_indices = tuple(
            idx
            for idx, stride in enumerate(raw_trace_sep_write_strides)
            if int(stride) <= self.trace_sep_reference_stride_threshold
        )
        self.trace_anchor_cfg_indices = tuple(range(default_trace_anchor_num_tokens))
        self.trace_sep_num_tokens = len(self.trace_sep_memory_cfg_indices)
        self.trace_sep_write_strides = tuple(
            int(raw_trace_sep_write_strides[idx])
            for idx in self.trace_sep_memory_cfg_indices
        )
        self.trace_sep_slot_tokens_per_token = tuple(
            int(raw_trace_sep_slot_tokens_per_token[idx])
            for idx in self.trace_sep_memory_cfg_indices
        )
        self.trace_sep_slot_tokens = max(self.trace_sep_slot_tokens_per_token, default=1)
        self.trace_anchor_num_tokens = len(self.trace_anchor_cfg_indices)
        self.trace_anchor_slot_tokens_per_token = tuple(
            default_trace_anchor_slot_tokens for _ in self.trace_anchor_cfg_indices
        )
        self.trace_sep_reference_token_indices = tuple(
            range(self.trace_anchor_num_tokens)
        )
        self.trace_anchor_slot_tokens = max(
            self.trace_anchor_slot_tokens_per_token,
            default=1,
        )
        self.trace_sep_non1_token_indices = tuple(
            idx
            for idx, stride in enumerate(self.trace_sep_write_strides)
            if int(stride) != 1
        )
        trace_action_group_map = {}
        trace_action_group_order = []
        for idx, stride in enumerate(self.trace_sep_write_strides):
            stride = int(stride)
            if stride not in trace_action_group_map:
                trace_action_group_map[stride] = []
                trace_action_group_order.append(stride)
            trace_action_group_map[stride].append(idx)
        self.trace_action_memory_group_strides = tuple(trace_action_group_order)
        self.trace_action_memory_group_token_indices = tuple(
            tuple(trace_action_group_map[stride])
            for stride in self.trace_action_memory_group_strides
        )
        if len(self.trace_sep_non1_token_indices) > 0:
            self.trace_memory_recon_token_index = int(
                self.trace_sep_non1_token_indices[0]
            )
        else:
            self.trace_memory_recon_token_index = max(
                0, int(self.trace_sep_num_tokens) - 1
            )
        default_trace_sep_emas = _parse_float_list_env(
            os.environ.get("BRIDGEVLA_TRACE_SEP_EMAS", ""),
            [float(os.environ.get("BRIDGEVLA_TRACE_SEP_EMA", "0.8"))],
        )
        if len(default_trace_sep_emas) < raw_trace_token_count:
            default_trace_sep_emas.extend(
                [default_trace_sep_emas[-1]]
                * (raw_trace_token_count - len(default_trace_sep_emas))
            )
        self.trace_sep_emas = tuple(
            float(default_trace_sep_emas[idx])
            for idx in self.trace_sep_memory_cfg_indices
        )
        default_trace_sep_output_layers = _parse_int_list_env(
            os.environ.get("BRIDGEVLA_TRACE_SEP_OUTPUT_LAYERS", ""),
            [-1],
        )
        if len(default_trace_sep_output_layers) < raw_trace_token_count:
            default_trace_sep_output_layers.extend(
                [default_trace_sep_output_layers[-1]]
                * (raw_trace_token_count - len(default_trace_sep_output_layers))
            )
        self.trace_sep_output_layers = tuple(
            int(default_trace_sep_output_layers[idx])
            for idx in self.trace_sep_memory_cfg_indices
        )
        self.trace_sep_num_loops = 1
        self.groupattention_num_fusion_layers = 6
        self.groupattention_gate_hidden_dim = max(self.vlm_dim // 8, 128)
        self.groupattention_view_gate_mlps = nn.ModuleList()
        for _ in range(self.num_img):
            gate_mlp = nn.Sequential(
                nn.Linear(self.vlm_dim * 2, self.groupattention_gate_hidden_dim),
                nn.SiLU(),
                nn.Linear(self.groupattention_gate_hidden_dim, 1),
            )
            # Keep the initial trace injection close to zero even though the
            # runtime gate is squashed with sigmoid.
            nn.init.zeros_(gate_mlp[-1].weight)
            nn.init.constant_(gate_mlp[-1].bias, -4.0)
            self.groupattention_view_gate_mlps.append(gate_mlp)
        # The residual gate path is currently retired at all callsites
        # (`apply_group_residual=False`), so keep these parameters frozen to
        # avoid DDP unused-parameter failures while preserving checkpoint keys.
        self.groupattention_view_gate_mlps.requires_grad_(False)
        if self._enable_trace_sep_token:
            trace_sep_state_init_shape = (
                (1, self.trace_sep_num_tokens, self.trace_sep_slot_tokens, self.vlm_dim)
                if self.trace_sep_full_hidden_state
                else (1, self.trace_sep_num_tokens, self.trace_sep_state_dim)
            )
            self.trace_sep_state_init = nn.Parameter(
                torch.empty(*trace_sep_state_init_shape)
            )
            nn.init.normal_(self.trace_sep_state_init, mean=0.0, std=0.02)
            self.trace_sep_token_embed = nn.Parameter(
                torch.empty(1, self.trace_sep_num_tokens, self.vlm_dim)
            )
            nn.init.normal_(self.trace_sep_token_embed, mean=0.0, std=0.02)
            if self.trace_sep_full_hidden_state:
                self.trace_sep_input_proj = None
                self.trace_sep_output_proj = None
            else:
                self.trace_sep_input_proj = nn.Linear(
                    self.trace_sep_state_dim, self.vlm_dim
                )
                self.trace_sep_output_proj = nn.Linear(
                    self.vlm_dim, self.trace_sep_state_dim
                )
            self.trace_sep_reference_query_counts = tuple(
                int(slot_count) if self.trace_sep_full_hidden_state else 1
                for slot_count in self.trace_anchor_slot_tokens_per_token
            )
            self.trace_sep_reference_total_queries = int(
                sum(self.trace_sep_reference_query_counts)
            )
            self.trace_sep_reference_input_proj = None
            self.trace_sep_reference_query = None
            self.trace_sep_reference_attn = None
            self.trace_sep_reference_input_norm = None
            self.trace_sep_reference_output_norm = None
            self.trace_sep_reference_token_embed = None
            self.trace_sep_reference_proj_to_vlm = None
            if self.trace_sep_reference_total_queries > 0:
                self.trace_sep_reference_input_proj = nn.Linear(
                    self.vlm_dim, self.trace_sep_state_hidden_dim
                )
                self.trace_sep_reference_query = nn.Parameter(
                    torch.empty(
                        1,
                        self.trace_sep_reference_total_queries,
                        self.trace_sep_state_hidden_dim,
                    )
                )
                reference_nhead = 8
                while (
                    reference_nhead > 1
                    and self.trace_sep_state_hidden_dim % reference_nhead != 0
                ):
                    reference_nhead -= 1
                self.trace_sep_reference_attn = nn.MultiheadAttention(
                    embed_dim=self.trace_sep_state_hidden_dim,
                    num_heads=reference_nhead,
                    batch_first=True,
                )
                self.trace_sep_reference_input_norm = nn.LayerNorm(
                    self.trace_sep_state_hidden_dim
                )
                self.trace_sep_reference_output_norm = nn.LayerNorm(
                    self.trace_sep_state_hidden_dim
                )
                self.trace_sep_reference_token_embed = nn.Parameter(
                    torch.empty(1, self.trace_anchor_num_tokens, self.vlm_dim)
                )
                self.trace_sep_reference_proj_to_vlm = nn.Linear(
                    self.trace_sep_state_hidden_dim,
                    self.vlm_dim,
                )
                nn.init.normal_(self.trace_sep_reference_query, mean=0.0, std=0.02)
                nn.init.normal_(
                    self.trace_sep_reference_token_embed, mean=0.0, std=0.02
                )
                # Anchor tokens are retired in the active trace pipeline:
                # `_trace_anchor_flat_token_count()` is hard-disabled and
                # `_prepare_trace_anchor_tokens()` returns None. Freeze the
                # reference/anchor bootstrap branch but keep the tensors for
                # backward-compatible checkpoint loading.
                if self._trace_anchor_flat_token_count() <= 0:
                    self.trace_sep_reference_input_proj.requires_grad_(False)
                    self.trace_sep_reference_query.requires_grad_(False)
                    self.trace_sep_reference_attn.requires_grad_(False)
                    self.trace_sep_reference_input_norm.requires_grad_(False)
                    self.trace_sep_reference_output_norm.requires_grad_(False)
                    self.trace_sep_reference_token_embed.requires_grad_(False)
                    self.trace_sep_reference_proj_to_vlm.requires_grad_(False)
            # Keep the attribute for checkpoint compatibility.
            self.trace_sep_top_view_init_mlps = nn.ModuleDict()
        self.orig_group_token = nn.Parameter(torch.empty(1, 1, self.vlm_dim))
        self.trace_group_token = nn.Parameter(torch.empty(1, 1, self.vlm_dim))
        nn.init.normal_(self.orig_group_token, mean=0.0, std=0.02)
        nn.init.normal_(self.trace_group_token, mean=0.0, std=0.02)
        self.trace_memory_recon_query_proj = None
        self.memory_position_probe = None
        self.memory_heatmap_probe = None
        if os.environ.get("BRIDGEVLA_MEMORY_HEATMAP_PROBE", "0") == "1":
            from bridgevla.utils.memory_heatmap_probe import MemoryHeatmapProbe

            self.memory_heatmap_probe = MemoryHeatmapProbe(
                int(os.environ.get("BRIDGEVLA_MEMORY_HEATMAP_PROBE_HIDDEN_DIM", "512")),
                memory_dim=self.trace_sep_state_dim,
                image_dim=self.vlm_dim,
                layers=int(os.environ.get("BRIDGEVLA_MEMORY_HEATMAP_PROBE_LAYERS", "3")),
            )
        if os.environ.get("BRIDGEVLA_MEMORY_POSITION_PROBE", "0") == "1":
            from bridgevla.utils.memory_position_probe import MemoryPositionProbe

            self.memory_position_probe = MemoryPositionProbe(
                int(os.environ.get("BRIDGEVLA_MEMORY_POSITION_PROBE_HIDDEN_DIM", "512")),
                memory_dim=self.trace_sep_state_dim,
            )
        self.trace_memory_recon_memory_proj = None
        self.trace_memory_recon_decoder = None
        self.trace_memory_recon_head = None
        if self.enable_trace_memory_recon:
            self.trace_memory_recon_dim = int(
                os.environ.get("BRIDGEVLA_TRACE_MEMORY_RECON_DIM", "512")
            )
            self.trace_memory_recon_target_dim = int(
                os.environ.get("BRIDGEVLA_TRACE_MEMORY_RECON_TARGET_DIM", "1152")
            )
            recon_nhead = int(
                os.environ.get("BRIDGEVLA_TRACE_MEMORY_RECON_NHEAD", "8")
            )
            recon_ffn_dim = int(
                os.environ.get("BRIDGEVLA_TRACE_MEMORY_RECON_FFN_DIM", "2048")
            )
            recon_num_layers = max(
                1,
                int(
                    os.environ.get(
                        "BRIDGEVLA_TRACE_MEMORY_RECON_LAYERS",
                        "4",
                    )
                ),
            )
            recon_dropout = float(
                os.environ.get("BRIDGEVLA_TRACE_MEMORY_RECON_DROPOUT", "0.1")
            )
            self.trace_memory_recon_query_proj = nn.Sequential(
                nn.LayerNorm(self.vlm_dim),
                nn.Linear(self.vlm_dim, self.trace_memory_recon_dim),
            )
            self.trace_memory_recon_memory_proj = nn.Sequential(
                nn.LayerNorm(self.vlm_dim),
                nn.Linear(self.vlm_dim, self.trace_memory_recon_dim),
            )
            self.trace_memory_recon_decoder = nn.ModuleList(
                [
                    TraceMemoryReconBlock(
                        dim=self.trace_memory_recon_dim,
                        nhead=recon_nhead,
                        ff_dim=recon_ffn_dim,
                        dropout=recon_dropout,
                    )
                    for _ in range(recon_num_layers)
                ]
            )
            self.trace_memory_recon_head = nn.Sequential(
                nn.LayerNorm(self.trace_memory_recon_dim),
                nn.Linear(
                    self.trace_memory_recon_dim,
                    self.trace_memory_recon_target_dim,
                ),
            )
            recon_dtype_name = os.environ.get(
                "BRIDGEVLA_TRACE_MEMORY_RECON_DTYPE", "bf16"
            ).lower()
            if recon_dtype_name in {"bf16", "bfloat16"}:
                recon_dtype = torch.bfloat16
            elif recon_dtype_name in {"fp16", "float16", "half"}:
                recon_dtype = torch.float16
            elif recon_dtype_name in {"fp32", "float32"}:
                recon_dtype = torch.float32
            else:
                raise ValueError(
                    "Unsupported BRIDGEVLA_TRACE_MEMORY_RECON_DTYPE="
                    f"{recon_dtype_name!r}"
                )
            self.trace_memory_recon_query_proj.to(dtype=recon_dtype)
            self.trace_memory_recon_memory_proj.to(dtype=recon_dtype)
            self.trace_memory_recon_decoder.to(dtype=recon_dtype)
            self.trace_memory_recon_head.to(dtype=recon_dtype)

        self.up_heads = nn.ModuleList(
            [
                ConvexUpSample(
                    in_dim=self.vlm_dim,
                    out_dim=1,
                    up_ratio=self.img_patch_size,
                )
                for _ in range(self.num_action_heads)
            ]
        )
        self.up0 = self.up_heads[0]

        if not self.no_feat:
            feat_fc_dim = 0
            feat_fc_dim += self.vlm_dim
            # Because we will concatenate the max-pooled image tokens and the image tokens corresponding to the waypoint later.
            if self.cvx_up:
                feat_fc_dim += self.vlm_dim
            else:
                feat_fc_dim += self.final_dim
            action_head_in_dim = self.num_img * feat_fc_dim

            def get_feat_fc(
                _feat_in_size,
                _feat_out_size,
                _feat_fc_dim=feat_fc_dim,
            ):
                """
                _feat_in_size: input feature size
                _feat_out_size: output feature size
                _feat_fc_dim: hidden feature size
                """
                layers = [
                    nn.Linear(_feat_in_size, _feat_fc_dim),
                    nn.ReLU(),
                    nn.Linear(_feat_fc_dim, _feat_fc_dim // 2),
                    nn.ReLU(),
                    nn.Linear(_feat_fc_dim // 2, _feat_out_size),
                ]
                feat_fc = nn.Sequential(*layers)
                return feat_fc

            feat_out_size = feat_dim

            if self.rot_ver == 0:
                self.feat_fc_heads = nn.ModuleList(
                    [
                        get_feat_fc(
                            action_head_in_dim,
                            feat_out_size,
                        )
                        for _ in range(self.num_action_heads)
                    ]
                )
                self.feat_fc = self.feat_fc_heads[0]
            elif self.rot_ver == 1:
                assert self.num_rot * 3 <= feat_out_size
                feat_out_size_ex_rot = feat_out_size - (self.num_rot * 3)
                if feat_out_size_ex_rot <= 0:
                    raise ValueError(
                        "feat_dim must leave room for grip/collision outputs."
                    )

                self.feat_fc_ex_rot_heads = nn.ModuleList(
                    [
                        get_feat_fc(
                            action_head_in_dim,
                            feat_out_size_ex_rot,
                        )
                        for _ in range(self.num_action_heads)
                    ]
                )
                self.feat_fc_init_bn_heads = nn.ModuleList(
                    [
                        nn.BatchNorm1d(action_head_in_dim)
                        for _ in range(self.num_action_heads)
                    ]
                )
                self.feat_fc_pe_heads = nn.ModuleList(
                    [
                        FixedPositionalEncoding(
                            action_head_in_dim,
                            feat_scale_factor=1,
                        )
                        for _ in range(self.num_action_heads)
                    ]
                )
                self.feat_fc_x_heads = nn.ModuleList(
                    [
                        get_feat_fc(action_head_in_dim, self.num_rot)
                        for _ in range(self.num_action_heads)
                    ]
                )
                self.feat_fc_y_heads = nn.ModuleList(
                    [
                        get_feat_fc(action_head_in_dim, self.num_rot)
                        for _ in range(self.num_action_heads)
                    ]
                )
                self.feat_fc_z_heads = nn.ModuleList(
                    [
                        get_feat_fc(action_head_in_dim, self.num_rot)
                        for _ in range(self.num_action_heads)
                    ]
                )
                self.feat_fc_ex_rot = self.feat_fc_ex_rot_heads[0]
                self.feat_fc_init_bn = self.feat_fc_init_bn_heads[0]
                self.feat_fc_pe = self.feat_fc_pe_heads[0]
                self.feat_fc_x = self.feat_fc_x_heads[0]
                self.feat_fc_y = self.feat_fc_y_heads[0]
                self.feat_fc_z = self.feat_fc_z_heads[0]

            else:
                assert False

        if self.use_point_renderer:
            from point_renderer.rvt_ops import select_feat_from_hm
        else:
            from bridgevla.mvt.renderer import select_feat_from_hm

        from transformers import (
            PaliGemmaProcessor,
            PaliGemmaForConditionalGeneration,
        )
        from safetensors import safe_open
        import json

        def load_all_params(checkpoint_dir):
            # Load the index file
            with open(f"{checkpoint_dir}/model.safetensors.index.json") as f:
                index = json.load(f)
            
            all_params = {}
            for shard_file in set(index["weight_map"].values()):
                with safe_open(f"{checkpoint_dir}/{shard_file}", framework="pt") as f:
                    for key in f.keys():
                        # Remove the "module." prefix
                        clean_key = key.replace("module.", "")
                        all_params[clean_key] = f.get_tensor(key)
            return all_params


        local_processor_candidates = [
            os.environ.get("PALIGEMMA_PROCESSOR_PATH"),
            os.environ.get("PALIGEMMA_LOCAL_PATH"),


        ]
        processor_id = next(
            (path for path in local_processor_candidates if path and os.path.isdir(path)),
            "google/paligemma-3b-pt-224",
        )
        default_model_id = os.environ.get("PALIGEMMA_MODEL_ID", "google/paligemma-3b-pt-224")
        model_id = pretrain_path if load_pretrain and pretrain_path and os.path.isdir(pretrain_path) else default_model_id
        if not os.path.isdir(processor_id):
            processor_id = model_id
        print("Loading PaliGemma model from:", model_id, flush=True)
        print("Loading PaliGemma processor from:", processor_id, flush=True)
        pretrained_kwargs = dict(
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        attention_implementation = os.environ.get(
            "BRIDGEVLA_PALIGEMMA_ATTN_IMPLEMENTATION", "eager"
        ).strip().lower()
        if attention_implementation not in {"eager", "sdpa", "flash_attention_2"}:
            raise ValueError(
                "BRIDGEVLA_PALIGEMMA_ATTN_IMPLEMENTATION must be 'eager', 'sdpa', "
                "or 'flash_attention_2', "
                f"got {attention_implementation!r}"
            )
        pretrained_kwargs["attn_implementation"] = attention_implementation
        print(
            f"[BridgeVLA] PaliGemma attention implementation={attention_implementation}",
            flush=True,
        )
        skip_pretrained_weight_load = os.environ.get(
            "BRIDGEVLA_SKIP_PALIGEMMA_PRETRAIN_LOAD", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        print(
            f"[BridgeVLA] skip_pretrained_weight_load={skip_pretrained_weight_load}",
            flush=True,
        )

        def build_paligemma_from_config(model_source):
            from transformers import PaliGemmaConfig
            from transformers.modeling_utils import no_init_weights

            print(
                "[BridgeVLA] PaliGemma config from_pretrained begin",
                flush=True,
            )
            config = _run_with_heartbeat(
                "PaliGemma config from_pretrained",
                lambda: PaliGemmaConfig.from_pretrained(
                    model_source, local_files_only=True
                ),
            )
            config._attn_implementation = attention_implementation
            print(
                "[BridgeVLA] PaliGemma config from_pretrained done",
                flush=True,
            )
            print(
                "[BridgeVLA] PaliGemma model init from config begin",
                flush=True,
            )
            with no_init_weights():
                model = PaliGemmaForConditionalGeneration(config)
            model = model.to(dtype=torch.bfloat16)
            print(
                "[BridgeVLA] PaliGemma model init from config done",
                flush=True,
            )
            return model
        if load_pretrain:
            assert pretrain_path is not None

            if skip_pretrained_weight_load:
                print(
                    "[BridgeVLA] skipping pretrained PaliGemma weight load; "
                    "will restore full weights from checkpoint model_state",
                    flush=True,
                )
                self.model = build_paligemma_from_config(model_id)
            else:
                print("[BridgeVLA] PaliGemma model from_pretrained begin", flush=True)
                self.model = _run_with_heartbeat(
                    "PaliGemma model from_pretrained",
                    lambda: PaliGemmaForConditionalGeneration.from_pretrained(
                        model_id, **pretrained_kwargs
                    ),
                )
                print("[BridgeVLA] PaliGemma model from_pretrained done", flush=True)
            print("[BridgeVLA] PaliGemma processor from_pretrained begin", flush=True)
            self.processor = _run_with_heartbeat(
                "PaliGemma processor from_pretrained",
                lambda: PaliGemmaProcessor.from_pretrained(
                    processor_id, local_files_only=True
                ),
            )
            print("[BridgeVLA] PaliGemma processor from_pretrained done", flush=True)
            pretrained_dir=pretrain_path
            if not skip_pretrained_weight_load:
                print("The pretrained path is:",pretrained_dir, flush=True)
                print("[BridgeVLA] load_all_params begin", flush=True)
                all_params = _run_with_heartbeat(
                    "load_all_params",
                    lambda: load_all_params(pretrained_dir),
                )
                print("[BridgeVLA] load_all_params done", flush=True)

                # Separate the base model parameters (assuming the original model parameter names do not contain "up0")
                base_params = {k: v for k, v in all_params.items() if not k.startswith("up0.")}

                # Separate the custom layer parameters
                custom_params = {k.replace("up0.",""): v for k, v in all_params.items() if k.startswith("up0.")}
                # Load parameters (strict mode)
                missing_keys, unexpected_keys = self.model.load_state_dict(base_params, strict=False)
                print("Missing keys  base:", missing_keys, flush=True)  # Should be an empty list
                print("Unexpected keys base:", unexpected_keys, flush=True) # Should be an empty list
                # Load parameters
                missing_keys_up0, unexpected_keys_up0 = self.up0.load_state_dict(custom_params, strict=True)
                print("Missing keys up0:", missing_keys_up0, flush=True)  # Should be an empty list
                print("Unexpected keys up0 :", unexpected_keys_up0, flush=True) # Should be an empty list
                if self.memory_heatmap_probe is not None:
                    self.memory_heatmap_probe.attach_heatmap_head(self.up0)
                import time
                time.sleep(5)

            
        else:
            if skip_pretrained_weight_load:
                print(
                    "[BridgeVLA] skipping original PaliGemma weight load; "
                    "will restore full weights from checkpoint model_state",
                    flush=True,
                )
                self.model = build_paligemma_from_config(model_id)
            else:
                print("[BridgeVLA] PaliGemma model from_pretrained begin", flush=True)
                self.model = _run_with_heartbeat(
                    "PaliGemma model from_pretrained",
                    lambda: PaliGemmaForConditionalGeneration.from_pretrained(
                        model_id, **pretrained_kwargs
                    ),
                )
                print("[BridgeVLA] PaliGemma model from_pretrained done", flush=True)
            print("[BridgeVLA] PaliGemma processor from_pretrained begin", flush=True)
            self.processor = _run_with_heartbeat(
                "PaliGemma processor from_pretrained",
                lambda: PaliGemmaProcessor.from_pretrained(
                    processor_id, local_files_only=True
                ),
            )
            print("[BridgeVLA] PaliGemma processor from_pretrained done", flush=True)
            print("You are loading original paligemma model!", flush=True)

        if self._uses_lora:
            self.model = self._apply_lora_to_paligemma(
                model=self.model,
                vision_r=int(lora_vision_r),
                language_r=int(lora_language_r),
                vision_alpha=(
                    int(lora_vision_alpha)
                    if lora_vision_alpha is not None
                    else int(lora_vision_r)
                ),
                language_alpha=(
                    int(lora_language_alpha)
                    if lora_language_alpha is not None
                    else int(lora_language_r)
                ),
                vision_start_layer_ratio=float(lora_vision_start_layer_ratio),
                language_start_layer_ratio=float(lora_language_start_layer_ratio),
                include_projector=bool(lora_include_projector),
                lora_dropout=float(lora_dropout),
            )

        self._disable_lm_head()
        self._enable_model_gradient_checkpointing()
        self._maybe_init_extra_action_heads_from_primary()

        global select_feat_from_hm

    @staticmethod
    def _copy_head_state(primary_module, replica_modules):
        if primary_module is None or replica_modules is None:
            return
        primary_state = primary_module.state_dict()
        for module in replica_modules:
            module.load_state_dict(primary_state)

    def _maybe_init_extra_action_heads_from_primary(self):
        if self.num_action_heads <= 1:
            return

        self._copy_head_state(self.up_heads[0], self.up_heads[1:])
        if self.no_feat:
            return

        if self.rot_ver == 0:
            self._copy_head_state(self.feat_fc_heads[0], self.feat_fc_heads[1:])
            return

        self._copy_head_state(
            self.feat_fc_ex_rot_heads[0],
            self.feat_fc_ex_rot_heads[1:],
        )
        self._copy_head_state(
            self.feat_fc_init_bn_heads[0],
            self.feat_fc_init_bn_heads[1:],
        )
        self._copy_head_state(
            self.feat_fc_pe_heads[0],
            self.feat_fc_pe_heads[1:],
        )
        self._copy_head_state(self.feat_fc_x_heads[0], self.feat_fc_x_heads[1:])
        self._copy_head_state(self.feat_fc_y_heads[0], self.feat_fc_y_heads[1:])
        self._copy_head_state(self.feat_fc_z_heads[0], self.feat_fc_z_heads[1:])

    @staticmethod
    def _is_supported_lora_module_name(name, prefixes, suffixes):
        return any(name.startswith(prefix) for prefix in prefixes) and name.endswith(suffixes)

    @staticmethod
    def _extract_language_layer_idx(name):
        parts = name.split(".")
        if len(parts) < 4:
            return None
        if tuple(parts[:3]) != ("language_model", "model", "layers"):
            return None
        if not parts[3].isdigit():
            return None
        return int(parts[3])

    def _apply_lora_to_paligemma(
        self,
        model,
        vision_r,
        language_r,
        vision_alpha,
        language_alpha,
        vision_start_layer_ratio,
        language_start_layer_ratio,
        include_projector,
        lora_dropout,
    ):
        from peft import LoraConfig, TaskType, get_peft_model

        vision_prefixes = ("vision_tower.vision_model.encoder.layers.",)
        vision_suffixes = (
            "q_proj",
            "k_proj",
            "v_proj",
            "out_proj",
            "fc1",
            "fc2",
        )
        language_prefixes = ("language_model.model.layers.",)
        language_suffixes = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )

        target_modules = []
        rank_pattern = {}
        alpha_pattern = {}
        allowed_vision_layer_indices = None
        allowed_language_layer_indices = None

        if vision_r > 0:
            vision_layer_indices = sorted(
                {
                    int(name.split(".")[4])
                    for name, _ in model.named_modules()
                    if name.startswith("vision_tower.vision_model.encoder.layers.")
                    and len(name.split(".")) > 4
                    and name.split(".")[4].isdigit()
                }
            )
            if len(vision_layer_indices) == 0:
                raise RuntimeError("No vision encoder layers found for PaliGemma LoRA.")
            start_pos = int(len(vision_layer_indices) * float(vision_start_layer_ratio))
            start_pos = max(0, min(start_pos, len(vision_layer_indices) - 1))
            allowed_vision_layer_indices = set(vision_layer_indices[start_pos:])
            self._lora_metadata["lora_vision_start_layer"] = int(
                vision_layer_indices[start_pos]
            )
        else:
            self._lora_metadata["lora_vision_start_layer"] = None

        if language_r > 0:
            language_layer_indices = sorted(
                {
                    layer_idx
                    for name, _ in model.named_modules()
                    for layer_idx in [self._extract_language_layer_idx(name)]
                    if layer_idx is not None
                }
            )
            if len(language_layer_indices) == 0:
                raise RuntimeError("No language model layers found for PaliGemma LoRA.")
            start_pos = int(len(language_layer_indices) * float(language_start_layer_ratio))
            start_pos = max(0, min(start_pos, len(language_layer_indices) - 1))
            allowed_language_layer_indices = set(language_layer_indices[start_pos:])
            self._lora_metadata["lora_language_start_layer"] = int(
                language_layer_indices[start_pos]
            )
        else:
            self._lora_metadata["lora_language_start_layer"] = None

        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if vision_r > 0 and self._is_supported_lora_module_name(
                name, vision_prefixes, vision_suffixes
            ):
                layer_parts = name.split(".")
                layer_idx = int(layer_parts[4]) if len(layer_parts) > 4 else None
                if (
                    allowed_vision_layer_indices is not None
                    and layer_idx not in allowed_vision_layer_indices
                ):
                    continue
                target_modules.append(name)
                rank_pattern[name] = int(vision_r)
                alpha_pattern[name] = int(vision_alpha)
            elif (
                vision_r > 0
                and include_projector
                and name == "multi_modal_projector.linear"
            ):
                target_modules.append(name)
                rank_pattern[name] = int(vision_r)
                alpha_pattern[name] = int(vision_alpha)
            elif language_r > 0 and self._is_supported_lora_module_name(
                name, language_prefixes, language_suffixes
            ):
                layer_idx = self._extract_language_layer_idx(name)
                if (
                    allowed_language_layer_indices is not None
                    and layer_idx not in allowed_language_layer_indices
                ):
                    continue
                target_modules.append(name)
                rank_pattern[name] = int(language_r)
                alpha_pattern[name] = int(language_alpha)

        if len(target_modules) == 0:
            raise RuntimeError("No target modules found for PaliGemma LoRA.")

        peft_config = LoraConfig(
            r=int(language_r),
            lora_alpha=int(language_alpha),
            target_modules=sorted(target_modules),
            lora_dropout=float(lora_dropout),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            rank_pattern=rank_pattern,
            alpha_pattern=alpha_pattern,
        )
        model = get_peft_model(model, peft_config)
        if self._train_paligemma_base:
            for _, param in model.named_parameters():
                param.requires_grad = True
        print(
            "Enabled PaliGemma LoRA:",
            {
                "train_paligemma_base": bool(self._train_paligemma_base),
                "vision_r": int(vision_r),
                "language_r": int(language_r),
                "vision_alpha": int(vision_alpha),
                "language_alpha": int(language_alpha),
                "vision_start_layer_ratio": float(vision_start_layer_ratio),
                "vision_start_layer": self._lora_metadata.get(
                    "lora_vision_start_layer", None
                ),
                "language_start_layer_ratio": float(language_start_layer_ratio),
                "language_start_layer": self._lora_metadata.get(
                    "lora_language_start_layer", None
                ),
                "include_projector": bool(include_projector),
                "dropout": float(lora_dropout),
                "target_module_count": len(target_modules),
            },
        )
        return model

    def _enable_model_gradient_checkpointing(self):
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        if hasattr(self.model, "language_model") and hasattr(self.model.language_model, "config"):
            self.model.language_model.config.use_cache = False

        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()

        gc_kwargs = {"use_reentrant": False}

        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=gc_kwargs
            )
            print("Enabled PaliGemma gradient checkpointing")
        elif hasattr(self.model, "language_model") and hasattr(
            self.model.language_model, "gradient_checkpointing_enable"
        ):
            self.model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=gc_kwargs
            )
            print("Enabled Gemma gradient checkpointing")

    def _disable_lm_head(self):
        frozen = 0
        for name, param in self.model.named_parameters():
            if "lm_head" in name:
                param.requires_grad = False
                frozen += int(param.numel())
        print(
            "Disabled PaliGemma lm_head: hidden-state path skips logits; "
            f"frozen_params={frozen}",
            flush=True,
        )

    def uses_lora_checkpoint(self):
        return bool(self._uses_lora)

    def get_lora_metadata(self):
        return dict(self._lora_metadata)

    def get_pt_loc_on_img(self, pt, dyn_cam_info):
        """
        Transform location of points in the local frame to location on the
        image
        :param pt: (bs, np, 3)
        :return: pt_img of size (bs, np, num_img, 2)
        """
        pt_img = self.renderer.get_pt_loc_on_img(
            pt, fix_cam=True, dyn_cam_info=dyn_cam_info
        )
        return pt_img

    @staticmethod
    def trans_cuda_tensor_2_PIL(cuda_tensor):
        # Default c,h,w, and 0,1
        # 1. Move the tensor from GPU to CPU
        tensor_cpu = cuda_tensor.cpu()

        # 2. Convert to a numpy array and adjust the dimension order [3, 224, 224] -> [224, 224, 3]
        image = tensor_cpu.permute(1, 2, 0).numpy()

        # 3. Convert the values from [0, 1] to integers in [0, 255] and cast to uint8 type
        image = (image * 255).astype('uint8')

        # 4. Create a PIL image object
        pil_image = Image.fromarray(image)

        # 5. Convert to RGB format (ensure the image is RGB)
        pil_image_rgb = pil_image.convert("RGB")
        return pil_image_rgb

    @staticmethod
    def _format_tracevla_prompt(prompt):
        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")
        if not isinstance(prompt, str):
            return prompt
        if (
            "separated by a special separator token" in prompt
            or "two aligned image groups" in prompt
        ):
            return prompt
        return TRACEVLA_PROMPT_TEMPLATE.format(goal=prompt)

    @staticmethod
    def _format_tracevla_grouped_prompt(prompt):
        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")
        if not isinstance(prompt, str):
            return prompt
        if "two aligned image groups" in prompt:
            return prompt
        if "separated by a special separator token" in prompt:
            prefix = (
                "You are given two sets of images: one with the original robot observation, "
                "and another one marked with historical traces of the robot end effector, "
                "separated by a special separator token. What action should the robot take to "
            )
            suffix = "?"
            if prompt.startswith(prefix) and prompt.endswith(suffix):
                prompt = prompt[len(prefix) : -len(suffix)]
        return TRACEVLA_GROUPED_PROMPT_TEMPLATE.format(goal=prompt)

    def _trace_sep_flat_token_count(self):
        if not self._enable_trace_sep_token:
            return 0
        return int(sum(self.trace_sep_slot_tokens_per_token))

    def _trace_anchor_flat_token_count(self):
        # Anchor tokens are retired. First-frame trace images now carry the
        # visual anchor signal explicitly, so this path stays inactive even if
        # older checkpoints or env vars still define anchor-token metadata.
        return 0

    def _trace_sep_memory_ranges(self, memory_start):
        if not self._enable_trace_sep_token:
            return []
        cursor = int(memory_start)
        ranges = []
        for slot_count in self.trace_sep_slot_tokens_per_token:
            start = int(cursor)
            end = int(start + int(slot_count))
            ranges.append((start, end))
            cursor = end
        return ranges

    def _trace_sep_slot_token_count(self, token_idx):
        if not self._enable_trace_sep_token:
            return 0
        token_idx = max(
            0, min(int(token_idx), len(self.trace_sep_slot_tokens_per_token) - 1)
        )
        return int(self.trace_sep_slot_tokens_per_token[token_idx])

    def _trace_sep_active_state_mask(self, device):
        if not (self._enable_trace_sep_token and self.trace_sep_full_hidden_state):
            return None
        active_mask = torch.zeros(
            1,
            int(self.trace_sep_num_tokens),
            int(self.trace_sep_slot_tokens),
            device=device,
            dtype=torch.bool,
        )
        for token_idx, slot_count in enumerate(self.trace_sep_slot_tokens_per_token):
            active_mask[:, token_idx, : int(slot_count)] = True
        return active_mask

    def _build_top_view_trace_sep_bootstrap(
        self,
        top_view_features,
        batch_size,
        device,
        dtype,
    ):
        if (
            not self._enable_trace_sep_token
            or top_view_features is None
            or self.trace_sep_reference_total_queries <= 0
            or self.trace_sep_reference_input_proj is None
            or self.trace_sep_reference_attn is None
            or self.trace_sep_reference_query is None
        ):
            return None, None

        reference_context = self.trace_sep_reference_input_proj(
            top_view_features.to(
                device=self.trace_sep_reference_input_proj.weight.device,
                dtype=self.trace_sep_reference_input_proj.weight.dtype,
            )
        )
        reference_context = self.trace_sep_reference_input_norm(reference_context)
        reference_query = self.trace_sep_reference_query.expand(batch_size, -1, -1)
        reference_tokens, _ = self.trace_sep_reference_attn(
            query=reference_query,
            key=reference_context,
            value=reference_context,
            need_weights=False,
        )
        reference_tokens = self.trace_sep_reference_output_norm(
            reference_tokens + reference_query
        ).to(device=device, dtype=dtype)

        if self.trace_sep_full_hidden_state:
            bootstrap_state = torch.zeros(
                (
                    batch_size,
                    int(self.trace_sep_num_tokens),
                    int(self.trace_sep_slot_tokens),
                    int(self.trace_sep_state_hidden_dim),
                ),
                device=device,
                dtype=dtype,
            )
        else:
            bootstrap_state = torch.zeros(
                (
                    batch_size,
                    int(self.trace_sep_num_tokens),
                    int(self.trace_sep_state_hidden_dim),
                ),
                device=device,
                dtype=dtype,
            )
        bootstrap_mask = torch.zeros(
            (batch_size, int(self.trace_sep_num_tokens)),
            device=device,
            dtype=torch.bool,
        )

        cursor = 0
        for token_idx, query_count in zip(
            self.trace_sep_reference_token_indices,
            self.trace_sep_reference_query_counts,
        ):
            next_cursor = cursor + int(query_count)
            token_slice = reference_tokens[:, cursor:next_cursor, :]
            if self.trace_sep_full_hidden_state:
                slot_count = int(self.trace_sep_slot_tokens_per_token[token_idx])
                bootstrap_state[:, token_idx, :slot_count, :] = token_slice[:, :slot_count, :]
            else:
                bootstrap_state[:, token_idx, :] = token_slice[:, 0, :]
            bootstrap_mask[:, token_idx] = True
            cursor = next_cursor

        return bootstrap_state, bootstrap_mask

    def _build_trace_anchor_tokens(
        self,
        top_view_features,
        batch_size,
        device,
        dtype,
    ):
        if self.trace_anchor_mode == "raw_topview":
            if top_view_features is None:
                return None
            raw_anchor_tokens = top_view_features.to(device=device, dtype=dtype)
            if raw_anchor_tokens.ndim == 2:
                raw_anchor_tokens = raw_anchor_tokens.unsqueeze(0)
            expected_shape = (batch_size, 256, self.vlm_dim)
            if tuple(raw_anchor_tokens.shape) != expected_shape:
                raise ValueError(
                    "raw topview anchor shape mismatch: got "
                    f"{tuple(raw_anchor_tokens.shape)}, expected {expected_shape}"
                )
            return raw_anchor_tokens
        if (
            not self._enable_trace_sep_token
            or top_view_features is None
            or self.trace_sep_reference_total_queries <= 0
            or self.trace_sep_reference_input_proj is None
            or self.trace_sep_reference_attn is None
            or self.trace_sep_reference_query is None
            or self.trace_sep_reference_proj_to_vlm is None
            or self.trace_sep_reference_token_embed is None
        ):
            return None

        reference_context = self.trace_sep_reference_input_proj(
            top_view_features.to(
                device=self.trace_sep_reference_input_proj.weight.device,
                dtype=self.trace_sep_reference_input_proj.weight.dtype,
            )
        )
        reference_context = self.trace_sep_reference_input_norm(reference_context)
        reference_query = self.trace_sep_reference_query.expand(batch_size, -1, -1)
        reference_tokens, _ = self.trace_sep_reference_attn(
            query=reference_query,
            key=reference_context,
            value=reference_context,
            need_weights=False,
        )
        reference_tokens = self.trace_sep_reference_output_norm(
            reference_tokens + reference_query
        )
        reference_tokens = self.trace_sep_reference_proj_to_vlm(
            reference_tokens.to(
                device=self.trace_sep_reference_proj_to_vlm.weight.device,
                dtype=self.trace_sep_reference_proj_to_vlm.weight.dtype,
            )
        ).to(device=device, dtype=dtype)

        anchor_parts = []
        cursor = 0
        token_embeds = self.trace_sep_reference_token_embed.to(
            device=device,
            dtype=dtype,
        )[0]
        for token_idx, query_count in enumerate(self.trace_sep_reference_query_counts):
            next_cursor = cursor + int(query_count)
            token_slice = reference_tokens[:, cursor:next_cursor, :]
            slot_count = int(self.trace_anchor_slot_tokens_per_token[token_idx])
            token_slice = token_slice[:, :slot_count, :]
            anchor_parts.append(
                token_slice + token_embeds[token_idx].view(1, 1, self.vlm_dim)
            )
            cursor = next_cursor

        if len(anchor_parts) == 0:
            return None
        return torch.cat(anchor_parts, dim=1)

    def _prepare_trace_anchor_tokens(
        self,
        top_view_features,
        batch_size,
        device,
        dtype,
        trace_anchor_tokens_in=None,
        trace_sep_reset_mask=None,
        reuse_cached_anchor_tokens=True,
    ):
        return None

    def _prepare_trace_sep_reference_features(
        self,
        top_view_features,
        batch_size,
        device,
        dtype,
        trace_sep_reference_features_in=None,
        trace_sep_reset_mask=None,
    ):
        if (
            not self._enable_trace_sep_token
            or self._trace_anchor_flat_token_count() <= 0
        ):
            return None

        reference_shape = (batch_size, 256, self.vlm_dim)
        if trace_sep_reference_features_in is None:
            reference_features = torch.zeros(
                reference_shape,
                device=device,
                dtype=dtype,
            )
        else:
            reference_features = trace_sep_reference_features_in.to(
                device=device,
                dtype=dtype,
            )
            if reference_features.ndim == 2:
                reference_features = reference_features.unsqueeze(0)
            if tuple(reference_features.shape) != reference_shape:
                raise ValueError(
                    "trace_sep_reference_features_in shape mismatch: got "
                    f"{tuple(reference_features.shape)}, expected {reference_shape}"
                )
            reference_features = reference_features.clone()

        if trace_sep_reset_mask is not None:
            reset_mask = trace_sep_reset_mask.to(device=device, dtype=torch.bool)
            if reset_mask.ndim == 2:
                reset_mask = reset_mask.any(dim=1)
            else:
                reset_mask = reset_mask.view(batch_size)
            reference_features = torch.where(
                reset_mask.view(batch_size, 1, 1),
                torch.zeros_like(reference_features),
                reference_features,
            )

        if top_view_features is not None:
            has_reference = torch.any(reference_features.abs() > 0, dim=(1, 2))
            capture_mask = ~has_reference
            reference_features = torch.where(
                capture_mask.view(batch_size, 1, 1),
                top_view_features.to(device=device, dtype=dtype).detach(),
                reference_features,
            )

        return reference_features

    def _extract_top_view_siglip_features(
        self,
        paligemma,
        pixel_values,
        batch_size,
        num_img,
    ):
        vision_tower = paligemma.vision_tower
        vision_model = getattr(vision_tower, "vision_model", None)
        if vision_model is None:
            raise RuntimeError("PaliGemma vision_tower.vision_model is unavailable.")

        vision_pixel_values = pixel_values
        if vision_pixel_values.ndim == 5:
            vision_pixel_values = vision_pixel_values.reshape(
                batch_size * num_img, *vision_pixel_values.shape[2:]
            )
        elif vision_pixel_values.ndim != 4:
            raise RuntimeError(
                "Unexpected pixel_values shape for SigLIP feature extraction: "
                f"{tuple(vision_pixel_values.shape)}"
            )

        vision_outputs = vision_model(
            pixel_values=vision_pixel_values,
            output_hidden_states=False,
            return_dict=True,
        )
        top_view_tokens = vision_outputs.last_hidden_state
        if top_view_tokens.shape[1] == 257:
            top_view_tokens = top_view_tokens[:, 1:, :]
        if top_view_tokens.shape[1] != 256:
            raise RuntimeError(
                "Unexpected SigLIP patch count for top-view reconstruction target: "
                f"{tuple(top_view_tokens.shape)}"
            )
        top_view_tokens = top_view_tokens.view(
            batch_size,
            num_img,
            top_view_tokens.shape[1],
            top_view_tokens.shape[2],
        )
        return top_view_tokens[:, 0, :, :].detach()

    def _build_full_trace_attention_mask(
        self,
        batch_size,
        seq_lens,
        max_seq_len,
        device,
        dtype,
        trace_layout=False,
        token_valid_mask=None,
    ):
        mask = torch.full(
            (batch_size, 1, max_seq_len, max_seq_len),
            torch.finfo(dtype).min,
            device=device,
            dtype=dtype,
        )
        orig_total = int(self.num_img * 256)
        memory_total = int(self._trace_sep_flat_token_count())
        anchor_total = int(self._trace_anchor_flat_token_count())
        trace_total = int(self.num_img * 256)
        memory_start = int(orig_total)
        memory_end = int(memory_start + memory_total)
        xyz_trace_total = (
            int(self.xyz_trace_num_traces * self.xyz_trace_points_per_trace)
            if self.enable_xyz_trace_tokens and trace_layout
            else 0
        )
        xyz_trace_start = int(memory_end + anchor_total)
        xyz_trace_end = int(xyz_trace_start + xyz_trace_total)
        trace_start = int(xyz_trace_end)
        trace_end = int(trace_start + trace_total)
        for batch_idx, seq_len in enumerate(seq_lens):
            seq_len = int(seq_len)
            mask[batch_idx, 0, :seq_len, :seq_len] = 0
            if token_valid_mask is not None:
                valid = token_valid_mask[batch_idx, :seq_len].to(
                    device=device,
                    dtype=torch.bool,
                )
                invalid_key_indices = torch.nonzero(~valid, as_tuple=True)[0]
                if invalid_key_indices.numel() > 0:
                    mask[batch_idx, 0, :seq_len, invalid_key_indices] = torch.finfo(
                        dtype
                    ).min
                    # Keep padded query rows numerically finite. Their outputs
                    # are never consumed, while valid queries cannot read them.
                    mask[
                        batch_idx,
                        0,
                        invalid_key_indices,
                        invalid_key_indices,
                    ] = 0
            if (
                trace_layout
                and _env_flag_enabled(
                    "BRIDGEVLA_TRACE_BLOCK_MEMORY_TRACE_ATTENTION",
                    default=True,
                )
                and memory_total > 0
                and memory_end <= seq_len
            ):
                if xyz_trace_total > 0 and xyz_trace_end <= seq_len:
                    blocked_start, blocked_end = xyz_trace_start, xyz_trace_end
                elif trace_total > 0 and trace_start < trace_end and trace_end <= seq_len:
                    blocked_start, blocked_end = trace_start, trace_end
                else:
                    blocked_start, blocked_end = 0, 0
                if blocked_end > blocked_start:
                    mask[
                        batch_idx,
                        0,
                        memory_start:memory_end,
                        blocked_start:blocked_end,
                    ] = torch.finfo(dtype).min
                    mask[
                        batch_idx,
                        0,
                        blocked_start:blocked_end,
                        memory_start:memory_end,
                    ] = torch.finfo(dtype).min
        return mask

    @staticmethod
    def _trace_list_from_sample(sample_trace):
        if sample_trace is None:
            return [], None
        drop_mask = None
        if isinstance(sample_trace, dict):
            drop_mask = sample_trace.get("drop_mask", None)
            sample_trace = sample_trace.get("traces", None)
        if sample_trace is None:
            return [], drop_mask
        if torch.is_tensor(sample_trace):
            if sample_trace.ndim == 2:
                return [sample_trace], drop_mask
            return [trace for trace in sample_trace], drop_mask
        return list(sample_trace), drop_mask

    def _resample_xyz_trace(self, trace, device, dtype):
        if trace is None:
            return None
        points = torch.as_tensor(trace, device=device, dtype=torch.float32)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[-1] < 3:
            return None
        points = points[:, :3]
        points = points[torch.isfinite(points).all(dim=-1)]
        if points.shape[0] < 2:
            return None
        segment_lengths = torch.linalg.vector_norm(points[1:] - points[:-1], dim=-1)
        cumulative = torch.cat(
            (segment_lengths.new_zeros(1), torch.cumsum(segment_lengths, dim=0)),
            dim=0,
        )
        total_length = cumulative[-1]
        if not bool(torch.isfinite(total_length)) or float(total_length) <= 1e-8:
            return None
        targets = torch.linspace(
            0.0,
            float(total_length),
            self.xyz_trace_points_per_trace,
            device=device,
            dtype=torch.float32,
        )
        right = torch.searchsorted(cumulative, targets, right=True).clamp(
            min=1,
            max=points.shape[0] - 1,
        )
        left = right - 1
        denom = (cumulative[right] - cumulative[left]).clamp_min(1e-8)
        weight = ((targets - cumulative[left]) / denom).unsqueeze(-1)
        sampled = points[left] + weight * (points[right] - points[left])
        return sampled.to(dtype=dtype)

    def _build_xyz_trace_tokens(self, trace_xyz_points, batch_size, device, dtype):
        if not self.enable_xyz_trace_tokens or trace_xyz_points is None:
            return None, None
        token_count = self.xyz_trace_num_traces * self.xyz_trace_points_per_trace
        coords = torch.zeros(batch_size, token_count, 3, device=device, dtype=dtype)
        valid = torch.zeros(batch_size, token_count, device=device, dtype=torch.bool)
        for batch_idx in range(batch_size):
            sample_trace = (
                trace_xyz_points[batch_idx]
                if batch_idx < len(trace_xyz_points)
                else None
            )
            traces, drop_mask = self._trace_list_from_sample(sample_trace)
            selected = []
            for trace_idx, trace in enumerate(traces):
                if drop_mask is not None and trace_idx < len(drop_mask):
                    if bool(drop_mask[trace_idx]):
                        continue
                sampled = self._resample_xyz_trace(trace, device=device, dtype=dtype)
                if sampled is not None:
                    selected.append(sampled)
            selected = selected[-self.xyz_trace_num_traces :]
            # Right alignment makes trace-level embedding 2 the newest trace,
            # while 0 and 1 consistently mean older history.
            trace_offset = self.xyz_trace_num_traces - len(selected)
            for local_idx, sampled in enumerate(selected):
                trace_slot = trace_offset + local_idx
                start = trace_slot * self.xyz_trace_points_per_trace
                end = start + self.xyz_trace_points_per_trace
                coords[batch_idx, start:end] = sampled
                valid[batch_idx, start:end] = True

        mlp_dtype = self.xyz_trace_mlp[0].weight.dtype
        tokens = self.xyz_trace_mlp(coords.to(dtype=mlp_dtype)).to(dtype=dtype)
        point_embed = self.xyz_trace_point_time_embed.to(device=device, dtype=dtype)
        trace_embed = self.xyz_trace_level_time_embed.to(device=device, dtype=dtype)
        tokens = tokens.view(
            batch_size,
            self.xyz_trace_num_traces,
            self.xyz_trace_points_per_trace,
            self.vlm_dim,
        )
        tokens = tokens + point_embed.unsqueeze(1) + trace_embed.unsqueeze(2)
        return tokens.reshape(batch_size, token_count, self.vlm_dim), valid

    def _forward_groupattention_language_model(
        self,
        paligemma,
        inputs_embeds,
        attention_mask,
        apply_group_residual=True,
        return_layer_outputs=False,
    ):
        language_model = paligemma.language_model
        if hasattr(language_model, "model"):
            language_model = language_model.model

        hidden_states = inputs_embeds
        batch_size, seq_len, _ = hidden_states.shape
        cache_position = torch.arange(seq_len, device=hidden_states.device)
        position_ids = cache_position.unsqueeze(0).expand(batch_size, -1) + 1

        if attention_mask.dim() == 4:
            causal_mask = attention_mask
        else:
            causal_mask = language_model._update_causal_mask(
                attention_mask,
                hidden_states,
                cache_position,
                None,
                False,
            )

        unmasked_full_attention = (
            getattr(language_model.config, "_attn_implementation", "")
            in {"sdpa", "flash_attention_2"}
            and attention_mask.dim() == 4
            and not _env_flag_enabled(
                "BRIDGEVLA_TRACE_BLOCK_MEMORY_TRACE_ATTENTION",
                default=True,
            )
            and torch.count_nonzero(attention_mask).item() == 0
        )
        if unmasked_full_attention:
            # An all-zero dense mask is equivalent to unmasked, non-causal
            # attention, but prevents fused attention backends from dispatching.
            causal_mask = None

        position_embeddings = language_model.rotary_emb(hidden_states, position_ids)
        normalizer = torch.tensor(
            language_model.config.hidden_size**0.5,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        hidden_states = hidden_states * normalizer

        num_layers = int(language_model.config.num_hidden_layers)
        requested_layer_indices = set()
        if return_layer_outputs:
            requested_layer_indices = {
                int(idx)
                for idx in self.trace_sep_output_layers
                if int(idx) >= 0
            }
        captured_layer_outputs = {}
        if apply_group_residual:
            orig_total = self.num_img * 256
            memory_total = self._trace_sep_flat_token_count()
            anchor_total = self._trace_anchor_flat_token_count()
            trace_start = orig_total + memory_total + anchor_total
            visual_total = orig_total * 2 + memory_total + anchor_total
            fusion_start = max(num_layers - self.groupattention_num_fusion_layers, 0)

        for layer_idx, decoder_layer in enumerate(language_model.layers[:num_layers]):
            if language_model.gradient_checkpointing and language_model.training:
                layer_outputs = language_model._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    None,
                    False,
                    False,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **({"is_causal": False} if unmasked_full_attention else {}),
                )
            hidden_states = layer_outputs[0]

            if apply_group_residual and layer_idx >= fusion_start:
                orig_tokens = hidden_states[:, :orig_total, :]
                trace_tokens = hidden_states[:, trace_start:visual_total, :]
                text_tokens = hidden_states[:, visual_total:, :]
                fused_orig_tokens_per_view = []
                tokens_per_view = 256
                for view_idx in range(self.num_img):
                    view_start = view_idx * tokens_per_view
                    view_end = (view_idx + 1) * tokens_per_view
                    orig_view_tokens = orig_tokens[:, view_start:view_end, :]
                    trace_view_tokens = trace_tokens[:, view_start:view_end, :]
                    gate_input = torch.cat(
                        (
                            orig_view_tokens.mean(dim=1),
                            trace_view_tokens.mean(dim=1),
                        ),
                        dim=-1,
                    )
                    gate_mlp = self.groupattention_view_gate_mlps[view_idx]
                    gate_input = gate_input.to(
                        dtype=gate_mlp[0].weight.dtype,
                        device=gate_mlp[0].weight.device,
                    )
                    gate_logits = gate_mlp(gate_input)
                    gate = torch.sigmoid(gate_logits).to(
                        dtype=hidden_states.dtype,
                        device=hidden_states.device,
                    ).unsqueeze(-1)
                    fused_orig_view_tokens = orig_view_tokens + gate * trace_view_tokens
                    fused_orig_tokens_per_view.append(fused_orig_view_tokens)
                fused_orig_tokens = torch.cat(fused_orig_tokens_per_view, dim=1)
                concat_parts = [fused_orig_tokens]
                if (memory_total + anchor_total) > 0:
                    concat_parts.append(hidden_states[:, orig_total:trace_start, :])
                concat_parts.extend((trace_tokens, text_tokens))
                hidden_states = torch.cat(concat_parts, dim=1)
            if layer_idx in requested_layer_indices:
                captured_layer_outputs[layer_idx] = hidden_states

        hidden_states = language_model.norm(hidden_states)
        if return_layer_outputs:
            return hidden_states, captured_layer_outputs
        return hidden_states

    def _select_trace_sep_outputs(
        self,
        final_hidden_states,
        sep_positions,
        layer_hidden_states=None,
    ):
        bs = final_hidden_states.shape[0]
        layer_hidden_states = layer_hidden_states or {}
        sep_outputs = []
        for batch_idx in range(bs):
            sample_outputs = []
            sample_sep_pos = sep_positions[batch_idx]
            for token_idx, pos in enumerate(sample_sep_pos):
                layer_idx = self.trace_sep_output_layers[token_idx]
                source_hidden = (
                    final_hidden_states
                    if layer_idx < 0
                    else layer_hidden_states.get(layer_idx, final_hidden_states)
                )
                if isinstance(pos, (tuple, list)) and len(pos) == 2:
                    start, end = int(pos[0]), int(pos[1])
                else:
                    start, end = int(pos), int(pos) + 1
                selected_hidden = source_hidden[batch_idx, start:end, :]
                if self.trace_sep_full_hidden_state:
                    padded_hidden = source_hidden.new_zeros(
                        int(self.trace_sep_slot_tokens),
                        int(source_hidden.shape[-1]),
                    )
                    slot_count = min(
                        int(self._trace_sep_slot_token_count(token_idx)),
                        int(selected_hidden.shape[0]),
                        int(padded_hidden.shape[0]),
                    )
                    if slot_count > 0:
                        padded_hidden[:slot_count] = selected_hidden[:slot_count]
                    sample_outputs.append(padded_hidden)
                else:
                    sample_outputs.append(selected_hidden[0])
            sep_outputs.append(torch.stack(sample_outputs, dim=0))
        return torch.stack(sep_outputs, dim=0)

    def _build_trace_memory_inputs(
        self,
        image_features,
        input_embeddings,
        attention_mask,
        sep_state=None,
        anchor_tokens=None,
        xyz_trace_tokens=None,
        xyz_trace_valid=None,
    ):
        bs = image_features.shape[0]
        seq_embeddings = []
        seq_lens = []
        sep_positions = []
        xyz_starts = []
        expected_image_tokens = 256 * (self.num_img * 2)

        for i in range(bs):
            non_zero_indices = torch.nonzero(attention_mask[i] != 0, as_tuple=True)[0]
            text_embeddings = input_embeddings[i, non_zero_indices][expected_image_tokens:]
            sample_image_features = image_features[i]
            orig_tokens = sample_image_features[: 256 * self.num_img]
            trace_tokens = sample_image_features[256 * self.num_img :]

            orig_group_token = self.orig_group_token.to(
                device=orig_tokens.device,
                dtype=orig_tokens.dtype,
            ).reshape(1, self.vlm_dim)
            trace_group_token = self.trace_group_token.to(
                device=orig_tokens.device,
                dtype=orig_tokens.dtype,
            ).reshape(1, self.vlm_dim)
            orig_tokens = orig_tokens + orig_group_token
            trace_tokens = trace_tokens + trace_group_token

            seq_parts = [orig_tokens]
            sep_position = None
            if self._enable_trace_sep_token and sep_state is not None:
                if self.trace_sep_full_hidden_state:
                    sample_sep_state = sep_state[i].to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )
                    sep_position = []
                    sep_token_parts = []
                    memory_cursor = int(orig_tokens.shape[0])
                    token_embeds = self.trace_sep_token_embed.to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )[0]
                    for token_idx in range(self.trace_sep_num_tokens):
                        slot_count = int(self._trace_sep_slot_token_count(token_idx))
                        start = int(memory_cursor)
                        end = int(start + slot_count)
                        sep_position.append((int(start), int(end)))
                        sep_token_parts.append(
                            sample_sep_state[token_idx, :slot_count, :]
                            + token_embeds[token_idx].view(1, self.vlm_dim)
                        )
                        memory_cursor = end
                    sep_token = torch.cat(sep_token_parts, dim=0)
                else:
                    sample_sep_state = sep_state[i].to(
                        device=orig_tokens.device,
                        dtype=self.trace_sep_input_proj.weight.dtype,
                    )
                    sep_token = self.trace_sep_input_proj(sample_sep_state).to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )
                    sep_token = sep_token + self.trace_sep_token_embed.to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )[0]
                    sep_position = list(
                        range(
                            int(orig_tokens.shape[0]),
                            int(orig_tokens.shape[0] + sep_token.shape[0]),
                        )
                    )
                seq_parts.append(sep_token)
            if anchor_tokens is not None:
                seq_parts.append(
                    anchor_tokens[i].to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )
                )
            xyz_start = sum(int(part.shape[0]) for part in seq_parts)
            xyz_starts.append(xyz_start)
            if xyz_trace_tokens is not None:
                seq_parts.append(
                    xyz_trace_tokens[i].to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )
                )
            seq_parts.extend((trace_tokens, text_embeddings))
            sample_seq = torch.cat(seq_parts, dim=0)
            seq_embeddings.append(sample_seq)
            seq_lens.append(int(sample_seq.shape[0]))
            sep_positions.append(sep_position)

        max_seq_len = max(seq.shape[0] for seq in seq_embeddings)
        inputs_embeds = input_embeddings.new_zeros(bs, max_seq_len, self.vlm_dim)
        padded_attention_mask = attention_mask.new_zeros(bs, max_seq_len)
        for i, seq in enumerate(seq_embeddings):
            inputs_embeds[i, : seq.shape[0]] = seq
            padded_attention_mask[i, : seq.shape[0]] = 1
            if xyz_trace_tokens is not None and xyz_trace_valid is not None:
                xyz_start = xyz_starts[i]
                xyz_end = xyz_start + int(xyz_trace_tokens.shape[1])
                padded_attention_mask[i, xyz_start:xyz_end] = xyz_trace_valid[i].to(
                    device=padded_attention_mask.device,
                    dtype=padded_attention_mask.dtype,
                )
        return inputs_embeds, padded_attention_mask, seq_lens, sep_positions

    def _build_singlepath_memory_inputs(
        self,
        image_features,
        input_embeddings,
        attention_mask,
        sep_state=None,
        anchor_tokens=None,
    ):
        bs = image_features.shape[0]
        seq_embeddings = []
        seq_lens = []
        sep_positions = []
        expected_image_tokens = 256 * self.num_img

        for i in range(bs):
            non_zero_indices = torch.nonzero(attention_mask[i] != 0, as_tuple=True)[0]
            text_embeddings = input_embeddings[i, non_zero_indices][expected_image_tokens:]
            orig_tokens = image_features[i, : 256 * self.num_img]

            seq_parts = [orig_tokens]
            sep_position = None
            if self._enable_trace_sep_token and sep_state is not None:
                if self.trace_sep_full_hidden_state:
                    sample_sep_state = sep_state[i].to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )
                    sep_position = []
                    sep_token_parts = []
                    memory_cursor = int(orig_tokens.shape[0])
                    token_embeds = self.trace_sep_token_embed.to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )[0]
                    for token_idx in range(self.trace_sep_num_tokens):
                        slot_count = int(self._trace_sep_slot_token_count(token_idx))
                        start = int(memory_cursor)
                        end = int(start + slot_count)
                        sep_position.append((int(start), int(end)))
                        sep_token_parts.append(
                            sample_sep_state[token_idx, :slot_count, :]
                            + token_embeds[token_idx].view(1, self.vlm_dim)
                        )
                        memory_cursor = end
                    sep_token = torch.cat(sep_token_parts, dim=0)
                else:
                    sample_sep_state = sep_state[i].to(
                        device=orig_tokens.device,
                        dtype=self.trace_sep_input_proj.weight.dtype,
                    )
                    sep_token = self.trace_sep_input_proj(sample_sep_state).to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )
                    sep_token = sep_token + self.trace_sep_token_embed.to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )[0]
                    sep_position = list(
                        range(
                            int(orig_tokens.shape[0]),
                            int(orig_tokens.shape[0] + sep_token.shape[0]),
                        )
                    )
                seq_parts.append(sep_token)
            if anchor_tokens is not None:
                seq_parts.append(
                    anchor_tokens[i].to(
                        device=orig_tokens.device,
                        dtype=orig_tokens.dtype,
                    )
                )
            seq_parts.append(text_embeddings)
            sample_seq = torch.cat(seq_parts, dim=0)
            seq_embeddings.append(sample_seq)
            seq_lens.append(int(sample_seq.shape[0]))
            sep_positions.append(sep_position)

        max_seq_len = max(seq.shape[0] for seq in seq_embeddings)
        inputs_embeds = input_embeddings.new_zeros(bs, max_seq_len, self.vlm_dim)
        padded_attention_mask = attention_mask.new_zeros(bs, max_seq_len)
        for i, seq in enumerate(seq_embeddings):
            inputs_embeds[i, : seq.shape[0]] = seq
            padded_attention_mask[i, : seq.shape[0]] = 1
        return inputs_embeds, padded_attention_mask, seq_lens, sep_positions

    def _prepare_trace_sep_state(
        self,
        input_embeddings,
        batch_size,
        top_view_features=None,
        trace_sep_reference_features_in=None,
        trace_sep_state_in=None,
        trace_sep_anchor_state_in=None,
        trace_sep_initialized_in=None,
        trace_sep_reset_mask=None,
    ):
        if not self._enable_trace_sep_token:
            return None, None, None, None
        init_expand_shape = (batch_size,) + tuple(self.trace_sep_state_init.shape[1:])
        init_sep_state = self.trace_sep_state_init.to(
            device=input_embeddings.device,
            dtype=input_embeddings.dtype,
        ).expand(*init_expand_shape).clone()
        zero_sep_state = torch.zeros_like(init_sep_state)
        reference_top_view_features = self._prepare_trace_sep_reference_features(
            top_view_features=top_view_features,
            batch_size=batch_size,
            device=input_embeddings.device,
            dtype=input_embeddings.dtype,
            trace_sep_reference_features_in=trace_sep_reference_features_in,
            trace_sep_reset_mask=trace_sep_reset_mask,
        )
        init_flag_shape = (batch_size, int(self.trace_sep_num_tokens))
        if trace_sep_state_in is None:
            sep_state = zero_sep_state.clone()
            sep_anchor_state = zero_sep_state.clone()
            sep_initialized = torch.zeros(
                init_flag_shape,
                device=input_embeddings.device,
                dtype=torch.bool,
            )
        else:
            sep_state = trace_sep_state_in.to(
                device=input_embeddings.device,
                dtype=input_embeddings.dtype,
            )
            if sep_state.ndim == init_sep_state.ndim - 1:
                sep_state = sep_state.unsqueeze(0)
            if sep_state.shape != init_sep_state.shape:
                raise ValueError(
                    f"trace_sep_state_in shape mismatch: got {tuple(sep_state.shape)}, "
                    f"expected {tuple(init_sep_state.shape)}"
                )
            sep_state = sep_state.clone()
            if trace_sep_anchor_state_in is None:
                sep_anchor_state = zero_sep_state.clone()
            else:
                sep_anchor_state = trace_sep_anchor_state_in.to(
                    device=input_embeddings.device,
                    dtype=input_embeddings.dtype,
                )
                if sep_anchor_state.ndim == init_sep_state.ndim - 1:
                    sep_anchor_state = sep_anchor_state.unsqueeze(0)
                if sep_anchor_state.shape != init_sep_state.shape:
                    raise ValueError(
                        "trace_sep_anchor_state_in shape mismatch: got "
                        f"{tuple(sep_anchor_state.shape)}, expected "
                        f"{tuple(init_sep_state.shape)}"
                    )
                sep_anchor_state = sep_anchor_state.clone()
            if trace_sep_initialized_in is None:
                sep_initialized = torch.ones(
                    init_flag_shape,
                    device=input_embeddings.device,
                    dtype=torch.bool,
                )
            else:
                sep_initialized = trace_sep_initialized_in.to(
                    device=input_embeddings.device,
                    dtype=torch.bool,
                )
                if sep_initialized.ndim == 1:
                    sep_initialized = sep_initialized.unsqueeze(0)
                if sep_initialized.shape != init_flag_shape:
                    raise ValueError(
                        f"trace_sep_initialized_in shape mismatch: got {tuple(sep_initialized.shape)}, "
                        f"expected {tuple(init_flag_shape)}"
                    )
                sep_initialized = sep_initialized.clone()

        if trace_sep_reset_mask is not None:
            reset_mask = trace_sep_reset_mask.to(
                device=input_embeddings.device,
                dtype=torch.bool,
            )
            if reset_mask.ndim == 1:
                reset_mask = reset_mask.view(batch_size, int(self.trace_sep_num_tokens))
            else:
                reset_mask = reset_mask.view(batch_size, int(self.trace_sep_num_tokens))
            reset_mask_state = reset_mask
            while reset_mask_state.ndim < init_sep_state.ndim:
                reset_mask_state = reset_mask_state.unsqueeze(-1)
            sep_state = torch.where(reset_mask_state, zero_sep_state, sep_state)
            sep_anchor_state = torch.where(reset_mask_state, zero_sep_state, sep_anchor_state)
            sep_initialized = torch.where(
                reset_mask,
                torch.zeros_like(sep_initialized),
                sep_initialized,
            )
        return (
            sep_state,
            sep_anchor_state,
            sep_initialized,
            init_sep_state,
            reference_top_view_features,
        )

    def _run_trace_sep_feedback_loop(
        self,
        image_features,
        input_embeddings,
        attention_mask,
        trace_sep_reference_features_in=None,
        trace_anchor_tokens_in=None,
        trace_sep_state_in=None,
        trace_sep_anchor_state_in=None,
        trace_sep_initialized_in=None,
        trace_sep_reset_mask=None,
        trace_xyz_points=None,
    ):
        if not self._enable_trace_sep_token:
            xyz_trace_tokens, xyz_trace_valid = self._build_xyz_trace_tokens(
                trace_xyz_points=trace_xyz_points,
                batch_size=image_features.shape[0],
                device=image_features.device,
                dtype=image_features.dtype,
            )
            (
                inputs_embeds,
                model_attention_mask,
                seq_lens,
                sep_positions,
            ) = self._build_trace_memory_inputs(
                image_features=image_features,
                input_embeddings=input_embeddings,
                attention_mask=attention_mask,
                sep_state=None,
                xyz_trace_tokens=xyz_trace_tokens,
                xyz_trace_valid=xyz_trace_valid,
            )
            return (
                inputs_embeds,
                model_attention_mask,
                seq_lens,
                sep_positions,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        bs = image_features.shape[0]
        (
            sep_state,
            sep_anchor_state,
            sep_initialized,
            init_sep_state,
            trace_sep_reference_features_out,
        ) = self._prepare_trace_sep_state(
            input_embeddings=input_embeddings,
            batch_size=bs,
            top_view_features=image_features[:, :256, :],
            trace_sep_reference_features_in=trace_sep_reference_features_in,
            trace_sep_state_in=trace_sep_state_in,
            trace_sep_anchor_state_in=trace_sep_anchor_state_in,
            trace_sep_initialized_in=trace_sep_initialized_in,
            trace_sep_reset_mask=trace_sep_reset_mask,
        )
        initialized_mask = sep_initialized
        while initialized_mask.ndim < sep_state.ndim:
            initialized_mask = initialized_mask.unsqueeze(-1)
        effective_sep_state = torch.where(
            initialized_mask,
            sep_state,
            init_sep_state,
        )
        reuse_cached_anchor_tokens = not self.training
        anchor_tokens = self._prepare_trace_anchor_tokens(
            top_view_features=trace_sep_reference_features_out,
            batch_size=bs,
            device=image_features.device,
            dtype=image_features.dtype,
            trace_anchor_tokens_in=trace_anchor_tokens_in,
            trace_sep_reset_mask=trace_sep_reset_mask,
            reuse_cached_anchor_tokens=reuse_cached_anchor_tokens,
        )
        xyz_trace_tokens, xyz_trace_valid = self._build_xyz_trace_tokens(
            trace_xyz_points=trace_xyz_points,
            batch_size=bs,
            device=image_features.device,
            dtype=image_features.dtype,
        )

        (
            inputs_embeds,
            model_attention_mask,
            seq_lens,
            sep_positions,
        ) = self._build_trace_memory_inputs(
            image_features=image_features,
            input_embeddings=input_embeddings,
            attention_mask=attention_mask,
            sep_state=effective_sep_state if self._enable_trace_sep_token else None,
            anchor_tokens=anchor_tokens,
            xyz_trace_tokens=xyz_trace_tokens,
            xyz_trace_valid=xyz_trace_valid,
        )
        return (
            inputs_embeds,
            model_attention_mask,
            seq_lens,
            sep_positions,
            sep_state,
            sep_anchor_state,
            sep_initialized,
            init_sep_state,
            trace_sep_reference_features_out,
            anchor_tokens,
        )

    def forward(
        self,
        img,
        wpt_local=None,
        rot_x_y=None,
        language_goal=None,
        forward_no_feat=False,
        trace_sep_state_in=None,
        trace_sep_anchor_state_in=None,
        trace_sep_initialized_in=None,
        trace_sep_reference_features_in=None,
        trace_anchor_tokens_in=None,
        trace_sep_reset_mask=None,
        trace_sep_allow_write=True,
        trace_sep_write_mask=None,
        trace_xyz_points=None,
        **kwargs,
    ):
        """
        :param img: tensor of shape (bs, num_img, img_feat_dim, h, w)
        :param img_aug: (float) magnitude of augmentation in rgb image
        :param rot_x_y: (bs, 2)
        """

        bs, num_img, img_feat_dim, h, w = img.shape
        trace_num_img = self.num_img * 2
        trace_recon_pred = None
        trace_recon_target_current = None
        assert num_img in (self.num_img, trace_num_img)
        assert h == w == self.img_size
        # only use rgb part
        # print("input image feature shape:",img.shape)
        img = img[:,:, 3:6, :, :] # bs,3,3,224,224


        prompts =[ text[0][0] for text in language_goal]# ["text1","text2"...]
        if num_img == trace_num_img and self._use_trace_language_prompt:
            if self._use_grouped_trace_prompt:
                prompts = [self._format_tracevla_grouped_prompt(prompt) for prompt in prompts]
            else:
                prompts = [self._format_tracevla_prompt(prompt) for prompt in prompts]
        # print("The prompts:",prompts)
        images = [[MVT.trans_cuda_tensor_2_PIL(example)for example in examples] for examples in img]# bs,3 or bs,6


        assert len(prompts)==len(images)
        model_inputs = self.processor(text=prompts, images=images, return_tensors="pt",padding="longest")
        trace_sep_state_out = None
        trace_sep_anchor_state_out = None
        trace_sep_initialized_out = None
        trace_sep_reference_features_out = None
        trace_anchor_tokens_out = None
        trace_sep_state_candidate = None
        current_trace_sep_state = None

        def _apply_trace_sep_write_mask_flags(updated_flags, current_flags):
            if trace_sep_write_mask is None:
                return updated_flags
            write_mask = trace_sep_write_mask
            if not isinstance(write_mask, torch.Tensor):
                write_mask = torch.as_tensor(write_mask)
            write_mask = write_mask.to(device=updated_flags.device, dtype=torch.bool)
            if write_mask.ndim == 0:
                write_mask = write_mask.expand(bs)
            if write_mask.ndim == 1:
                return torch.where(
                    write_mask.view(bs, 1),
                    updated_flags,
                    current_flags,
                )
            return torch.where(write_mask.view_as(updated_flags), updated_flags, current_flags)

        def _apply_trace_sep_write_mask(updated_state, current_state):
            if trace_sep_write_mask is None:
                return updated_state
            write_mask = trace_sep_write_mask
            if not isinstance(write_mask, torch.Tensor):
                write_mask = torch.as_tensor(write_mask)
            write_mask = write_mask.to(device=updated_state.device, dtype=torch.bool)
            if write_mask.ndim == 0:
                write_mask = write_mask.expand(bs)
            if write_mask.ndim == 1:
                write_mask = write_mask.view(bs, *([1] * (updated_state.ndim - 1)))
            else:
                write_mask = write_mask.view(
                    *updated_state.shape[:-1],
                    *([1] * (updated_state.ndim - write_mask.ndim)),
                )
            return torch.where(write_mask, updated_state, current_state)

        def _build_effective_trace_sep_write_mask(current_flags):
            init_mask = ~current_flags
            if trace_sep_write_mask is None:
                effective_mask = init_mask | torch.ones_like(init_mask, dtype=torch.bool)
            else:
                write_mask = trace_sep_write_mask
                if not isinstance(write_mask, torch.Tensor):
                    write_mask = torch.as_tensor(write_mask)
                write_mask = write_mask.to(device=current_flags.device, dtype=torch.bool)
                if write_mask.ndim == 0:
                    write_mask = write_mask.expand(bs)
                if write_mask.ndim == 1:
                    write_mask = write_mask.view(bs, 1)
                else:
                    write_mask = write_mask.view_as(current_flags)
                effective_mask = write_mask | init_mask
            return effective_mask

        def _update_trace_sep_state(
            current_state,
            current_anchor_state,
            current_initialized,
            init_state,
            proposed_state,
            initial_initialized,
        ):
            ema_view_shape = [1, self.trace_sep_num_tokens] + [1] * (
                current_state.ndim - 2
            )
            trace_sep_ema = torch.as_tensor(
                self.trace_sep_emas,
                device=current_state.device,
                dtype=current_state.dtype,
            ).view(*ema_view_shape)
            active_state_mask = self._trace_sep_active_state_mask(
                current_state.device
            )
            if active_state_mask is not None:
                while active_state_mask.ndim < current_state.ndim:
                    active_state_mask = active_state_mask.unsqueeze(-1)
            effective_write_mask = _build_effective_trace_sep_write_mask(
                current_initialized
            )
            initialized_mask = initial_initialized
            while initialized_mask.ndim < current_state.ndim:
                initialized_mask = initialized_mask.unsqueeze(-1)
            init_state = init_state.to(
                device=current_state.device,
                dtype=current_state.dtype,
            )
            if init_state.ndim == current_state.ndim - 1:
                init_state = init_state.unsqueeze(0)
            if init_state.shape != current_state.shape:
                init_state = init_state.expand_as(current_state)
            write_mask_expanded = effective_write_mask
            while write_mask_expanded.ndim < current_state.ndim:
                write_mask_expanded = write_mask_expanded.unsqueeze(-1)
            first_write_state = (
                trace_sep_ema * init_state + (1.0 - trace_sep_ema) * proposed_state
            )
            trace_sep_state_candidate = torch.where(
                initialized_mask,
                trace_sep_ema * current_state
                + (1.0 - trace_sep_ema) * proposed_state,
                first_write_state,
            )
            if active_state_mask is not None:
                trace_sep_state_candidate = torch.where(
                    active_state_mask,
                    trace_sep_state_candidate,
                    current_state,
                )
            trace_sep_state_out = torch.where(
                write_mask_expanded,
                trace_sep_state_candidate,
                current_state,
            )
            trace_sep_anchor_state_candidate = torch.zeros_like(current_anchor_state)
            if active_state_mask is not None:
                trace_sep_anchor_state_candidate = torch.where(
                    active_state_mask,
                    trace_sep_anchor_state_candidate,
                    current_anchor_state,
                )
            trace_sep_anchor_state_out = torch.where(
                write_mask_expanded,
                trace_sep_anchor_state_candidate,
                current_anchor_state,
            )
            trace_sep_initialized_out = torch.where(
                effective_write_mask,
                torch.ones_like(current_initialized),
                current_initialized,
            )
            return (
                trace_sep_state_out,
                trace_sep_anchor_state_out,
                trace_sep_initialized_out,
                trace_sep_state_candidate,
            )

        if num_img == self.num_img:
            if not self._enable_trace_sep_token:
                model_inputs = model_inputs.to(self.model.device)
                pixel_values = model_inputs["pixel_values"].to(dtype=self.model.dtype)
                input_ids = model_inputs["input_ids"]
                attention_mask = model_inputs["attention_mask"]

                paligemma = (
                    self.model.get_base_model()
                    if hasattr(self.model, "get_base_model")
                    else self.model
                )
                image_features = paligemma.get_image_features(pixel_values)
                image_features = image_features.view(
                    bs, num_img, 256, self.vlm_dim
                ).reshape(bs, num_img * 256, self.vlm_dim)

                llm_input_ids = input_ids
                image_token_index = paligemma.config.image_token_index
                if image_token_index >= paligemma.config.text_config.vocab_size:
                    llm_input_ids = input_ids.clone()
                    llm_input_ids[input_ids == image_token_index] = 0
                input_embeddings = paligemma.get_input_embeddings()(llm_input_ids)

                (
                    inputs_embeds,
                    _,
                    seq_lens,
                    _,
                ) = self._build_singlepath_memory_inputs(
                    image_features=image_features,
                    input_embeddings=input_embeddings,
                    attention_mask=attention_mask,
                    sep_state=None,
                )
                model_attention_mask = self._build_full_trace_attention_mask(
                    batch_size=bs,
                    seq_lens=seq_lens,
                    max_seq_len=inputs_embeds.shape[1],
                    device=inputs_embeds.device,
                    dtype=inputs_embeds.dtype,
                    trace_layout=False,
                )
                x = self._forward_groupattention_language_model(
                    paligemma=paligemma,
                    inputs_embeds=inputs_embeds,
                    attention_mask=model_attention_mask,
                    apply_group_residual=False,
                )
            else:
                model_inputs = model_inputs.to(self.model.device)
                pixel_values = model_inputs["pixel_values"].to(dtype=self.model.dtype)
                input_ids = model_inputs["input_ids"]
                attention_mask = model_inputs["attention_mask"]

                paligemma = (
                    self.model.get_base_model()
                    if hasattr(self.model, "get_base_model")
                    else self.model
                )
                image_features = paligemma.get_image_features(pixel_values)
                image_features = image_features.view(
                    bs, num_img, 256, self.vlm_dim
                )
                if (
                    self.enable_trace_memory_recon
                    and self._enable_trace_sep_token
                ):
                    trace_recon_target_current = self._extract_top_view_siglip_features(
                        paligemma=paligemma,
                        pixel_values=pixel_values,
                        batch_size=bs,
                        num_img=num_img,
                    )
                image_features = image_features.reshape(bs, num_img * 256, self.vlm_dim)

                llm_input_ids = input_ids
                image_token_index = paligemma.config.image_token_index
                if image_token_index >= paligemma.config.text_config.vocab_size:
                    llm_input_ids = input_ids.clone()
                    llm_input_ids[input_ids == image_token_index] = 0
                input_embeddings = paligemma.get_input_embeddings()(llm_input_ids)

                (
                    current_trace_sep_state,
                    current_trace_sep_anchor_state,
                    current_trace_sep_initialized,
                    init_trace_sep_state,
                    trace_sep_reference_features_out,
                ) = self._prepare_trace_sep_state(
                    input_embeddings=input_embeddings,
                    batch_size=bs,
                    top_view_features=image_features[:, :256, :],
                    trace_sep_reference_features_in=trace_sep_reference_features_in,
                    trace_sep_state_in=trace_sep_state_in,
                    trace_sep_anchor_state_in=trace_sep_anchor_state_in,
                    trace_sep_initialized_in=trace_sep_initialized_in,
                    trace_sep_reset_mask=trace_sep_reset_mask,
                )
                initial_trace_sep_initialized = current_trace_sep_initialized.clone()
                base_attention_mask = attention_mask
                (
                    inputs_embeds,
                    attention_mask,
                    seq_lens,
                    sep_positions,
                ) = self._build_singlepath_memory_inputs(
                    image_features=image_features,
                    input_embeddings=input_embeddings,
                    attention_mask=base_attention_mask,
                    sep_state=torch.where(
                        current_trace_sep_initialized.view(
                            bs,
                            int(self.trace_sep_num_tokens),
                            *([1] * (current_trace_sep_state.ndim - 2)),
                        ),
                        current_trace_sep_state,
                        init_trace_sep_state,
                    ),
                    anchor_tokens=self._prepare_trace_anchor_tokens(
                        top_view_features=trace_sep_reference_features_out,
                        batch_size=bs,
                        device=image_features.device,
                        dtype=image_features.dtype,
                        trace_anchor_tokens_in=trace_anchor_tokens_in,
                        trace_sep_reset_mask=trace_sep_reset_mask,
                        reuse_cached_anchor_tokens=not self.training,
                    ),
                )
                if self.training or self.trace_anchor_mode == "raw_topview":
                    trace_anchor_tokens_out = None
                else:
                    trace_anchor_tokens_out = self._prepare_trace_anchor_tokens(
                        top_view_features=trace_sep_reference_features_out,
                        batch_size=bs,
                        device=image_features.device,
                        dtype=image_features.dtype,
                        trace_anchor_tokens_in=trace_anchor_tokens_in,
                        trace_sep_reset_mask=trace_sep_reset_mask,
                        reuse_cached_anchor_tokens=True,
                    )
                model_attention_mask = self._build_full_trace_attention_mask(
                    batch_size=bs,
                    seq_lens=seq_lens,
                    max_seq_len=inputs_embeds.shape[1],
                    device=inputs_embeds.device,
                    dtype=inputs_embeds.dtype,
                    trace_layout=False,
                )
                x, layer_hidden_states = self._forward_groupattention_language_model(
                    paligemma=paligemma,
                    inputs_embeds=inputs_embeds,
                    attention_mask=model_attention_mask,
                    apply_group_residual=False,
                    return_layer_outputs=True,
                )
                sep_outputs = self._select_trace_sep_outputs(
                    final_hidden_states=x,
                    sep_positions=sep_positions,
                    layer_hidden_states=layer_hidden_states,
                )
                if trace_sep_allow_write:
                    if self.trace_sep_full_hidden_state:
                        proposed_sep_state = sep_outputs.to(
                            device=current_trace_sep_state.device,
                            dtype=current_trace_sep_state.dtype,
                        )
                    else:
                        proposed_sep_state = self.trace_sep_output_proj(
                            sep_outputs.to(
                                device=self.trace_sep_output_proj.weight.device,
                                dtype=self.trace_sep_output_proj.weight.dtype,
                            )
                        ).to(
                            device=current_trace_sep_state.device,
                            dtype=current_trace_sep_state.dtype,
                        )
                    (
                        trace_sep_state_out,
                        trace_sep_anchor_state_out,
                        trace_sep_initialized_out,
                        trace_sep_state_candidate,
                    ) = _update_trace_sep_state(
                        current_state=current_trace_sep_state,
                        current_anchor_state=current_trace_sep_anchor_state,
                        current_initialized=current_trace_sep_initialized,
                        init_state=init_trace_sep_state,
                        proposed_state=proposed_sep_state,
                        initial_initialized=initial_trace_sep_initialized,
                    )
        else:
            model_inputs = model_inputs.to(self.model.device)
            pixel_values = model_inputs["pixel_values"].to(dtype=self.model.dtype)
            input_ids = model_inputs["input_ids"]
            attention_mask = model_inputs["attention_mask"]

            paligemma = (
                self.model.get_base_model()
                if hasattr(self.model, "get_base_model")
                else self.model
            )
            image_features = paligemma.get_image_features(pixel_values)
            image_features = image_features.view(bs, num_img, 256, self.vlm_dim)
            if (
                self.enable_trace_memory_recon
                and self._enable_trace_sep_token
            ):
                trace_recon_target_current = self._extract_top_view_siglip_features(
                    paligemma=paligemma,
                    pixel_values=pixel_values,
                    batch_size=bs,
                    num_img=num_img,
                )
            image_features = image_features.reshape(bs, num_img * 256, self.vlm_dim)

            llm_input_ids = input_ids
            image_token_index = paligemma.config.image_token_index
            if image_token_index >= paligemma.config.text_config.vocab_size:
                llm_input_ids = input_ids.clone()
                llm_input_ids[input_ids == image_token_index] = 0
            input_embeddings = paligemma.get_input_embeddings()(llm_input_ids)

            trace_sep_state_out = None
            initial_trace_sep_initialized = None
            (
                inputs_embeds,
                padded_attention_mask,
                seq_lens,
                sep_positions,
                current_trace_sep_state,
                current_trace_sep_anchor_state,
                current_trace_sep_initialized,
                init_trace_sep_state,
                trace_sep_reference_features_out,
                trace_anchor_tokens_out,
            ) = self._run_trace_sep_feedback_loop(
                image_features=image_features,
                input_embeddings=input_embeddings,
                attention_mask=attention_mask,
                trace_sep_reference_features_in=trace_sep_reference_features_in,
                trace_anchor_tokens_in=trace_anchor_tokens_in,
                trace_sep_state_in=trace_sep_state_in,
                trace_sep_anchor_state_in=trace_sep_anchor_state_in,
                trace_sep_initialized_in=trace_sep_initialized_in,
                trace_sep_reset_mask=trace_sep_reset_mask,
                trace_xyz_points=trace_xyz_points,
            )
            if self.training or self.trace_anchor_mode == "raw_topview":
                trace_anchor_tokens_out = None
            if (
                self._enable_trace_sep_token
                and initial_trace_sep_initialized is None
                and current_trace_sep_initialized is not None
            ):
                initial_trace_sep_initialized = current_trace_sep_initialized.clone()
            model_attention_mask = self._build_full_trace_attention_mask(
                batch_size=bs,
                seq_lens=seq_lens,
                max_seq_len=inputs_embeds.shape[1],
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
                trace_layout=True,
                token_valid_mask=padded_attention_mask,
            )
            x, layer_hidden_states = self._forward_groupattention_language_model(
                paligemma=paligemma,
                inputs_embeds=inputs_embeds,
                attention_mask=model_attention_mask,
                apply_group_residual=False,
                return_layer_outputs=True,
            )
            if (
                trace_sep_allow_write
                and self._enable_trace_sep_token
                and all(
                    sep_pos is not None for sep_pos in sep_positions
                )
            ):
                sep_outputs = self._select_trace_sep_outputs(
                    final_hidden_states=x,
                    sep_positions=sep_positions,
                    layer_hidden_states=layer_hidden_states,
                )
                if self.trace_sep_full_hidden_state:
                    proposed_sep_state = sep_outputs.to(
                        device=current_trace_sep_state.device,
                        dtype=current_trace_sep_state.dtype,
                    )
                else:
                    proposed_sep_state = self.trace_sep_output_proj(
                        sep_outputs.to(
                            device=self.trace_sep_output_proj.weight.device,
                            dtype=self.trace_sep_output_proj.weight.dtype,
                        )
                    ).to(
                        device=current_trace_sep_state.device,
                        dtype=current_trace_sep_state.dtype,
                    )
                (
                    trace_sep_state_out,
                    trace_sep_anchor_state_out,
                    trace_sep_initialized_out,
                    trace_sep_state_candidate,
                ) = _update_trace_sep_state(
                    current_state=current_trace_sep_state,
                    current_anchor_state=current_trace_sep_anchor_state,
                    current_initialized=current_trace_sep_initialized,
                    init_state=init_trace_sep_state,
                    proposed_state=proposed_sep_state,
                    initial_initialized=initial_trace_sep_initialized,
                )
        if num_img == self.num_img:
            if not self._enable_trace_sep_token:
                pass

        if (
            self.enable_trace_memory_recon
            and self._enable_trace_sep_token
            and self.trace_memory_recon_query_proj is not None
            and self.trace_memory_recon_memory_proj is not None
            and self.trace_memory_recon_decoder is not None
            and self.trace_memory_recon_head is not None
        ):
            orig_total = self.num_img * 256
            memory_total = self._trace_sep_flat_token_count()
            recon_memory_end = orig_total + memory_total
            if memory_total > 0 and x.shape[1] >= recon_memory_end:
                top_view_tokens = x[:, :256, :]
                memory_tokens = x[:, orig_total:recon_memory_end, :]
                if os.environ.get(
                    "BRIDGEVLA_TRACE_MEMORY_RECON_DETACH_INPUT", "0"
                ).lower() in {"1", "true", "yes", "on"}:
                    top_view_tokens = top_view_tokens.detach()
                    memory_tokens = memory_tokens.detach()
                recon_dtype = next(
                    self.trace_memory_recon_query_proj.parameters()
                ).dtype
                recon_device = next(
                    self.trace_memory_recon_query_proj.parameters()
                ).device
                decoded_trace_tokens = self.trace_memory_recon_query_proj(
                    top_view_tokens.to(device=recon_device, dtype=recon_dtype)
                )
                memory_tokens = self.trace_memory_recon_memory_proj(
                    memory_tokens.to(device=recon_device, dtype=recon_dtype)
                )
                for recon_block in self.trace_memory_recon_decoder:
                    decoded_trace_tokens = recon_block(
                        decoded_trace_tokens,
                        memory_tokens,
                    )
                trace_recon_pred = self.trace_memory_recon_head(
                    decoded_trace_tokens
                )

        # get image tokens
        image_tokens= []

        # Process every batch
        for i in range(bs):
            # Get the ids and output of the current batch
            current_output = x[i]
            if num_img == self.num_img:
                current_ids = attention_mask[i]
                non_zero_indices = torch.nonzero(current_ids != 0, as_tuple=True)[0]
                non_zero_output = current_output[non_zero_indices]
                assert non_zero_output.shape[0] > 256 * self.num_img
                non_zero_output = non_zero_output[: 256 * self.num_img]
            else:
                non_zero_output = current_output[: 256 * self.num_img]
            
            # Add the processed output to the new output list
            image_tokens.append(non_zero_output)

        # concat all the output
        image_tokens = torch.stack(image_tokens)
        x = rearrange(image_tokens, 'b (c h1 h2) w -> b w c h1 h2', c=self.num_img, h1=self.num_pat_img, h2=self.num_pat_img) 
        pooled_feat = torch.max(torch.max(x, dim=-1)[0], dim=-1)[0]
        pooled_feat = pooled_feat.view(bs, -1)

        x = (
            x.transpose(1, 2)
            .clone()
            .view(
                bs * self.num_img, self.vlm_dim, self.num_pat_img, self.num_pat_img
            )
        )
        x=x.to(torch.float32)
        
        trans_heads = [head(x).view(bs, self.num_img, h, w) for head in self.up_heads]
        trans = trans_heads[0]


        if not forward_no_feat:
            if wpt_local is None:
                wpt_local_heads = [None] * self.num_action_heads
            elif wpt_local.ndim == 2:
                wpt_local_heads = [wpt_local] * self.num_action_heads
            elif (
                wpt_local.ndim == 3
                and wpt_local.shape[1] == self.num_action_heads
                and wpt_local.shape[2] == 3
            ):
                wpt_local_heads = [
                    wpt_local[:, head_idx, :]
                    for head_idx in range(self.num_action_heads)
                ]
            else:
                raise ValueError(f"Unsupported wpt_local shape: {tuple(wpt_local.shape)}")

            if rot_x_y is None:
                rot_x_y_heads = [None] * self.num_action_heads
            elif rot_x_y.ndim == 2:
                rot_x_y_heads = [rot_x_y] * self.num_action_heads
            elif (
                rot_x_y.ndim == 3
                and rot_x_y.shape[1] == self.num_action_heads
                and rot_x_y.shape[2] == 2
            ):
                rot_x_y_heads = [
                    rot_x_y[:, head_idx, :]
                    for head_idx in range(self.num_action_heads)
                ]
            else:
                raise ValueError(f"Unsupported rot_x_y shape: {tuple(rot_x_y.shape)}")

            if not self.training:
                wpt_local_heads = [
                    self.get_wpt(
                        out={"trans": head_trans.clone().detach()},
                        dyn_cam_info=None,
                    )
                    for head_trans in trans_heads
                ]

            head_outputs = []
            for head_idx in range(self.num_action_heads):
                head_wpt_local = wpt_local_heads[head_idx]
                if head_wpt_local is None:
                    raise RuntimeError("Action head requires waypoint supervision.")

                wpt_img = self.get_pt_loc_on_img(
                    head_wpt_local.unsqueeze(1),
                    dyn_cam_info=None,
                )
                wpt_img = wpt_img.reshape(bs * self.num_img, 2)

                if self.training:
                    wpt_img = mvt_utils.add_uni_noi(
                        wpt_img,
                        self.wpt_img_aug * self.img_size,
                    )
                    wpt_img = torch.clamp(wpt_img, 0, self.img_size - 1)

                _wpt_img = wpt_img / self.img_patch_size
                assert (
                    0 <= _wpt_img.min() and _wpt_img.max() <= x.shape[-1]
                ), print(_wpt_img, x.shape)

                selected_feat = select_feat_from_hm(_wpt_img.unsqueeze(1), x)[0]
                selected_feat = selected_feat.view(bs, -1)
                head_feat = torch.cat((pooled_feat, selected_feat), dim=-1)

                if self.rot_ver == 0:
                    head_out = {
                        "feat": self.feat_fc_heads[head_idx](head_feat),
                    }
                elif self.rot_ver == 1:
                    feat_ex_rot = self.feat_fc_ex_rot_heads[head_idx](head_feat)
                    feat_rot = self.feat_fc_init_bn_heads[head_idx](head_feat)
                    feat_x = self.feat_fc_x_heads[head_idx](feat_rot)

                    if self.training:
                        if rot_x_y_heads[head_idx] is None:
                            raise RuntimeError("Rotation supervision is missing.")
                        rot_x = rot_x_y_heads[head_idx][..., 0].view(bs, 1)
                    else:
                        rot_x = feat_x.argmax(dim=1, keepdim=True)

                    rot_x_pe = self.feat_fc_pe_heads[head_idx](rot_x)
                    feat_y = self.feat_fc_y_heads[head_idx](feat_rot + rot_x_pe)

                    if self.training:
                        rot_y = rot_x_y_heads[head_idx][..., 1].view(bs, 1)
                    else:
                        rot_y = feat_y.argmax(dim=1, keepdim=True)
                    rot_y_pe = self.feat_fc_pe_heads[head_idx](rot_y)
                    feat_z = self.feat_fc_z_heads[head_idx](
                        feat_rot + rot_x_pe + rot_y_pe
                    )
                    head_out = {
                        "feat_ex_rot": feat_ex_rot,
                        "feat_x": feat_x,
                        "feat_y": feat_y,
                        "feat_z": feat_z,
                    }
                else:
                    raise AssertionError("Unsupported rotation version.")

                head_out["trans"] = trans_heads[head_idx]
                head_outputs.append(head_out)

            out = dict(head_outputs[0])
            out["head_outputs"] = head_outputs
            out["trans_heads"] = trans_heads
        
        else:
            out = {
                "head_outputs": [
                    {"trans": head_trans}
                    for head_trans in trans_heads
                ],
                "trans_heads": trans_heads,
            }

        out.update({"trans": trans})
        if (
            trace_sep_state_out is not None
            and self.memory_heatmap_probe is not None
            and trace_sep_allow_write
        ):
            probe_tokens = x.permute(0, 2, 3, 1).reshape(
                bs, self.num_img, -1, x.shape[1]
            )
            out["memory_heatmap_predictions"] = self.memory_heatmap_probe(
                trace_sep_state_out, probe_tokens
            )
        if trace_recon_pred is not None:
            out["trace_recon_pred"] = trace_recon_pred
        if trace_recon_target_current is not None:
            out["trace_recon_target_current"] = trace_recon_target_current
        if trace_sep_state_out is not None:
            out["trace_sep_state_out"] = trace_sep_state_out
            if self.memory_position_probe is not None and trace_sep_allow_write:
                out["memory_position_predictions"] = self.memory_position_probe(
                    trace_sep_state_out
                )
        if trace_sep_anchor_state_out is not None:
            out["trace_sep_anchor_state_out"] = trace_sep_anchor_state_out
        if trace_sep_initialized_out is not None:
            out["trace_sep_initialized_out"] = trace_sep_initialized_out
        if trace_sep_reference_features_out is not None:
            out["trace_sep_reference_features_out"] = trace_sep_reference_features_out
        if trace_anchor_tokens_out is not None:
            out["trace_anchor_tokens_out"] = trace_anchor_tokens_out
        if trace_sep_state_candidate is not None:
            out["trace_sep_state_candidate"] = trace_sep_state_candidate

        return out





    def get_wpt(self, out, dyn_cam_info, y_q=None, head_idx=0):
        """
        Estimate the q-values given output from mvt
        :param out: output from mvt
        """
        nc = self.num_img
        h = w = self.img_size
        if "head_outputs" in out:
            trans = out["head_outputs"][head_idx]["trans"]
        elif "trans_heads" in out:
            trans = out["trans_heads"][head_idx]
        else:
            trans = out["trans"]

        bs = trans.shape[0]

        q_trans = trans.view(bs, nc, h * w)
        hm = torch.nn.functional.softmax(q_trans, 2)
        hm = hm.view(bs, nc, h, w)

        if dyn_cam_info is None:
            dyn_cam_info_itr = (None,) * bs
        else:
            dyn_cam_info_itr = dyn_cam_info

        pred_wpt = [
            self.renderer.get_max_3d_frm_hm_cube(
                hm[i : i + 1],
                fix_cam=True,
                dyn_cam_info=dyn_cam_info_itr[i : i + 1]
                if not (dyn_cam_info_itr[i] is None)
                else None,
            )
            for i in range(bs)
        ]
        pred_wpt = torch.cat(pred_wpt, 0)
        if self.use_point_renderer:
            pred_wpt = pred_wpt.squeeze(1)

        assert y_q is None

        return pred_wpt


    def free_mem(self):
        """
        Could be used for freeing up the memory once a batch of testing is done
        """
        print("Freeing up some memory")
        self.renderer.free_mem()
