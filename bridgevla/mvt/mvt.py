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
Adapted from https://github.com/NVlabs/RVT/blob/master/rvt/mvt/mvt.py
Therefore, the code is also under the NVIDIA Source Code License

Author: Peiyan Li
Email: peiyan.li@cripac.ia.ac.cn
'''
import copy
import contextlib
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from torch import nn
import bridgevla.mvt.utils as mvt_utils
import bridgevla.utils.cotracker_trace as cotracker_trace_utils
import bridgevla.utils.ee_trace as ee_trace_utils
from bridgevla.utils.trace_memory import get_trace_memory_mode
from bridgevla.mvt.mvt_single import MVT as MVTSingle
from bridgevla.mvt.config import get_cfg_defaults


def _runtime_env_enabled(name, default=False):
    value = os.environ.get(name, "1" if default else "0")
    return value.strip().lower() in {"1", "true", "yes", "on"}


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
        stage_two,
        st_sca,
        st_wpt_loc_aug,
        st_wpt_loc_inp_no_noise,
        img_aug_2,
        renderer_device,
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

        from point_renderer.rvt_renderer import RVTBoxRenderer as BoxRenderer

        global BoxRenderer

        # creating a dictonary of all the input parameters
        args = copy.deepcopy(locals())
        del args["self"]
        del args["__class__"]
        del args["stage_two"]
        del args["st_sca"]
        del args["st_wpt_loc_aug"]
        del args["st_wpt_loc_inp_no_noise"]
        del args["img_aug_2"]

        self.rot_ver = rot_ver
        self.num_rot = num_rot
        self.stage_two = stage_two
        self.st_sca = st_sca
        self.st_wpt_loc_aug = st_wpt_loc_aug
        self.st_wpt_loc_inp_no_noise = st_wpt_loc_inp_no_noise
        self.img_aug_2 = img_aug_2
        self.num_action_heads = max(1, int(num_action_heads))
        self.trace_memory_mode = get_trace_memory_mode()

        # for verifying the input
        self.feat_ver = feat_ver
        self.img_feat_dim = img_feat_dim

        def _build_renderer():
            return BoxRenderer(
                device=renderer_device,
                img_size=(img_size, img_size),
                three_views=rend_three_views,
                with_depth=add_depth,
            )

        stage1_img_size = os.environ.get("BRIDGEVLA_RENDER_ORTHO_IMG_SIZE_W", "")
        self.renderer = _build_renderer()
        print(
            "[BridgeVLA][MVT_RENDER] "
            f"stage_two={self.stage_two} st_sca={self.st_sca} "
            f"view_preset={os.environ.get('BRIDGEVLA_RENDER_VIEW_PRESET', '')} "
            f"stage1_img_size_w={stage1_img_size or '<renderer-default>'} "
            "stage2_img_size_w=<shared-stage1> "
            f"stage1_num_img={self.renderer.num_img} "
            f"stage2_num_img={self.renderer.num_img}",
            flush=True,
        )
        self.num_img = self.renderer.num_img
        self.img_size = img_size
        self.mvt1 = MVTSingle(
            **args,
            renderer=self.renderer,
        )  # we have merged mvt1 and mvt2
        if self.trace_memory_mode == "stage_only" and not self.mvt1._enable_trace_sep_token:
            raise ValueError(
                "stage_only memory requires BRIDGEVLA_ENABLE_TRACE_MEMORY_TOKEN=1"
            )
        print(f"[BridgeVLA][MEMORY] mode={self.trace_memory_mode}", flush=True)

    def _renderer_for_stage(self, mvt1_or_mvt2):
        assert isinstance(mvt1_or_mvt2, bool)
        return self.renderer

    @contextlib.contextmanager
    def _using_mvt1_renderer(self, renderer):
        old_renderer = self.mvt1.renderer
        self.mvt1.renderer = renderer
        try:
            yield
        finally:
            self.mvt1.renderer = old_renderer



    def get_pt_loc_on_img(
        self,
        pt,
        mvt1_or_mvt2,
        dyn_cam_info,
        out=None,
        head_idx=0,
    ):
        """
        :param pt: point for which location on image is to be found. the point
            shoud be in the same reference frame as wpt_local (see forward()),
            even for mvt2
        :param out: output from mvt, when using mvt2, we also need to provide the
            origin location where where the point cloud needs to be shifted
            before estimating the location in the image
        """
        assert len(pt.shape) == 3
        bs, _np, x = pt.shape
        assert x == 3

        assert isinstance(mvt1_or_mvt2, bool)
        if mvt1_or_mvt2:
            assert out is None
            with self._using_mvt1_renderer(self._renderer_for_stage(True)):
                out = self.mvt1.get_pt_loc_on_img(pt, dyn_cam_info)
        else:
            assert self.stage_two
            assert out is not None
            if "wpt_local1_heads" in out:
                loc = out["wpt_local1_heads"][head_idx]
            else:
                loc = out["wpt_local1"]
            assert loc.shape == (bs, 3)
            pt, _ = mvt_utils.trans_pc(pt, loc=loc, sca=self.st_sca)
            pt = pt.view(bs, _np, 3)
            with self._using_mvt1_renderer(self._renderer_for_stage(False)):
                out = self.mvt1.get_pt_loc_on_img(pt, dyn_cam_info)

        return out



    def get_wpt(self, out, mvt1_or_mvt2, dyn_cam_info, y_q=None, head_idx=0):
        """
        Estimate the q-values given output from mvt
        :param out: output from mvt
        :param y_q: refer to the definition in mvt_single.get_wpt
        """
        assert isinstance(mvt1_or_mvt2, bool)
        if mvt1_or_mvt2:
            with self._using_mvt1_renderer(self._renderer_for_stage(True)):
                wpt = self.mvt1.get_wpt(
                    out, dyn_cam_info, y_q, head_idx=head_idx,
                )
        else:
            assert self.stage_two
            with self._using_mvt1_renderer(self._renderer_for_stage(False)):
                wpt = self.mvt1.get_wpt(
                    out["mvt2"], dyn_cam_info, y_q, head_idx=head_idx
                )
            if "rev_trans_heads" in out:
                rev_trans = out["rev_trans_heads"][head_idx]
            else:
                rev_trans = out["rev_trans"]
            wpt = rev_trans(wpt)

        return wpt



    def render(
        self,
        pc,
        img_feat,
        img_aug,
        mvt1_or_mvt2,
        dyn_cam_info,
        ee_trace_points=None,
        cotracker_trace_overlays=None,
        trace_reference_img=None,
        trace_reference_pc=None,
        trace_reference_img_feat=None,
    ):
        assert isinstance(mvt1_or_mvt2, bool)

        mvt = self.mvt1
        renderer = self._renderer_for_stage(mvt1_or_mvt2)

        def _render_projected_views(pc_src, img_feat_src):
            with torch.no_grad():
                if dyn_cam_info is None:
                    dyn_cam_info_itr = (None,) * len(pc_src)
                else:
                    dyn_cam_info_itr = dyn_cam_info

                if mvt.add_corr:
                    if mvt.norm_corr:
                        rendered = []
                        for _pc, _img_feat, _dyn_cam_info in zip(
                            pc_src, img_feat_src, dyn_cam_info_itr
                        ):
                            max_pc = 1.0 if len(_pc) == 0 else torch.max(torch.abs(_pc))
                            rendered.append(
                                renderer(
                                    _pc,
                                    torch.cat((_pc / max_pc, _img_feat), dim=-1),
                                    fix_cam=True,
                                    dyn_cam_info=(_dyn_cam_info,)
                                    if not (_dyn_cam_info is None)
                                    else None,
                                ).unsqueeze(0)
                            )
                    else:
                        rendered = [
                            renderer(
                                _pc,
                                torch.cat((_pc, _img_feat), dim=-1),
                                fix_cam=True,
                                dyn_cam_info=(_dyn_cam_info,)
                                if not (_dyn_cam_info is None)
                                else None,
                            ).unsqueeze(0)
                            for (_pc, _img_feat, _dyn_cam_info) in zip(
                                pc_src, img_feat_src, dyn_cam_info_itr
                            )
                        ]
                else:
                    rendered = [
                        renderer(
                            _pc,
                            _img_feat,
                            fix_cam=True,
                            dyn_cam_info=(_dyn_cam_info,)
                            if not (_dyn_cam_info is None)
                            else None,
                        ).unsqueeze(0)
                        for (_pc, _img_feat, _dyn_cam_info) in zip(
                            pc_src, img_feat_src, dyn_cam_info_itr
                        )
                    ]

            rendered = torch.cat(rendered, 0)
            return rendered.permute(0, 1, 4, 2, 3)

        img = _render_projected_views(pc, img_feat)

        # image augmentation
        if img_aug != 0:
            stdv = img_aug * torch.rand(1, device=img.device)
            # values in [-stdv, stdv]
            noise = stdv * ((2 * torch.rand(*img.shape, device=img.device)) - 1)
            img = torch.clamp(img + noise, -1, 1)

        trace_enabled_for_pass = bool(getattr(mvt, "enable_ee_trace", False))
        cotracker_enabled_for_pass = bool(
            getattr(mvt, "enable_cotracker_trace", False)
        )
        include_trace_group_in_input = True
        if not mvt1_or_mvt2:
            include_trace_group_in_input = (
                os.environ.get(
                    "BRIDGEVLA_INCLUDE_STAGE2_TRACE_GROUP_INPUT",
                    "1",
                ).strip().lower()
                in {"1", "true", "yes", "on"}
            )
        trace_group_enabled_for_pass = (
            trace_enabled_for_pass or cotracker_enabled_for_pass
        )
        trace_reference_base_img = None
        if trace_group_enabled_for_pass:
            if _runtime_env_enabled("BRIDGEVLA_TRACE_GROUP_CURRENT_BASE"):
                # Use the current projected RGB-D view as the trace group's
                # background. This is independent of the cached initial-frame
                # reference used by the default full-trace path.
                trace_reference_base_img = img.clone()
            elif (
                isinstance(trace_reference_img, torch.Tensor)
                and tuple(trace_reference_img.shape) == tuple(img.shape)
            ):
                trace_reference_base_img = trace_reference_img.to(
                    device=img.device,
                    dtype=img.dtype,
                ).clone()
                has_reference = torch.any(
                    trace_reference_base_img.abs() > 0,
                    dim=(1, 2, 3, 4),
                )
                if not bool(has_reference.all()):
                    trace_reference_base_img = torch.where(
                        has_reference.view(-1, 1, 1, 1, 1),
                        trace_reference_base_img,
                        img,
                    )
            elif (
                isinstance(trace_reference_pc, (list, tuple))
                and isinstance(trace_reference_img_feat, (list, tuple))
                and len(trace_reference_pc) == len(pc)
                and len(trace_reference_img_feat) == len(img_feat)
            ):
                trace_reference_base_img = _render_projected_views(
                    trace_reference_pc,
                    trace_reference_img_feat,
                ).to(device=img.device, dtype=img.dtype)
            else:
                trace_reference_base_img = img.clone()
            if _runtime_env_enabled("BRIDGEVLA_TRACE_GROUP_BLACK_BASE"):
                # Keep the auxiliary trace group visually isolated from RGB.
                trace_reference_base_img = torch.zeros_like(img)
        trace_img = (
            trace_reference_base_img.clone()
            if trace_reference_base_img is not None
            else None
        )
        trace_draw_count = 0
        mvt.xyz_trace_points = None
        xyz_trace_tokens_enabled = _runtime_env_enabled(
            "BRIDGEVLA_ENABLE_XYZ_TRACE_TOKENS"
        )
        if (
            trace_enabled_for_pass
            and ee_trace_points is not None
            and xyz_trace_tokens_enabled
        ):
            _, trace_draw_count, mvt.xyz_trace_points = (
                ee_trace_utils.overlay_ee_traces(
                    img=trace_img.clone(),
                    trace_points=ee_trace_points,
                    renderer=renderer,
                    render_views=getattr(
                        mvt, "ee_trace_render_views", "top,front,right"
                    ),
                    replace_prob=getattr(mvt, "ee_trace_replace_prob", 1.0),
                    view_replace_prob=getattr(
                        mvt, "ee_trace_view_replace_prob", 1.0
                    ),
                    per_trace_drop_prob=getattr(
                        mvt, "ee_trace_per_trace_drop_prob", 0.0
                    ),
                    sync_views=getattr(mvt, "ee_trace_sync_views", False),
                    min_motion=getattr(mvt, "ee_trace_min_motion", 1.0),
                    min_length=getattr(mvt, "ee_trace_min_length", 20.0),
                    alpha=getattr(mvt, "ee_trace_alpha", 1.0),
                    linewidth=getattr(mvt, "ee_trace_linewidth", 2),
                    arrow_length=getattr(mvt, "ee_trace_arrow_length", 0),
                    arrow_angle=getattr(mvt, "ee_trace_arrow_angle", 35.0),
                    dyn_cam_info=dyn_cam_info,
                    return_draw_count=True,
                    apply_pixel_jitter=bool(self.training and mvt1_or_mvt2),
                    pixel_jitter_min=getattr(
                        mvt, "ee_trace_train_jitter_min_px", 0.0
                    ),
                    pixel_jitter_max=getattr(
                        mvt, "ee_trace_train_jitter_max_px", 0.0
                    ),
                    alpha_decay=getattr(mvt, "ee_trace_alpha_decay", False),
                    draw_pixels=False,
                    return_selected_traces=True,
                )
            )
        if (
            trace_enabled_for_pass
            and ee_trace_points is not None
            and not xyz_trace_tokens_enabled
        ):
            trace_img_candidate, trace_draw_count = ee_trace_utils.overlay_ee_traces(
                img=trace_img.clone(),
                trace_points=ee_trace_points,
                renderer=renderer,
                render_views=getattr(mvt, "ee_trace_render_views", "top,front,right"),
                replace_prob=getattr(mvt, "ee_trace_replace_prob", 1.0),
                view_replace_prob=getattr(mvt, "ee_trace_view_replace_prob", 1.0),
                per_trace_drop_prob=getattr(
                    mvt, "ee_trace_per_trace_drop_prob", 0.0
                ),
                sync_views=getattr(mvt, "ee_trace_sync_views", False),
                min_motion=getattr(mvt, "ee_trace_min_motion", 1.0),
                min_length=getattr(mvt, "ee_trace_min_length", 20.0),
                alpha=getattr(mvt, "ee_trace_alpha", 1.0),
                linewidth=getattr(mvt, "ee_trace_linewidth", 2),
                arrow_length=getattr(mvt, "ee_trace_arrow_length", 0),
                arrow_angle=getattr(mvt, "ee_trace_arrow_angle", 35.0),
                dyn_cam_info=dyn_cam_info,
                return_draw_count=True,
                apply_pixel_jitter=bool(self.training and mvt1_or_mvt2),
                pixel_jitter_min=getattr(
                    mvt,
                    "ee_trace_train_jitter_min_px",
                    0.0,
                ),
                pixel_jitter_max=getattr(
                    mvt,
                    "ee_trace_train_jitter_max_px",
                    0.0,
                ),
                alpha_decay=getattr(mvt, "ee_trace_alpha_decay", False),
            )
            if os.environ.get("BRIDGEVLA_TRACE_DEBUG_DRAW", "0") == "1":
                trace_sizes = []
                for sample_trace in ee_trace_points:
                    sample_traces = sample_trace
                    if isinstance(sample_trace, dict):
                        sample_traces = sample_trace.get("traces", None)
                    if sample_traces is None:
                        trace_sizes.append(None)
                        continue
                    trace_sizes.append(
                        [
                            None if t is None else int(len(t))
                            for t in sample_traces
                        ]
                    )
                print(
                    "[trace-debug]",
                    "stage=" + ("mvt1" if mvt1_or_mvt2 else "mvt2"),
                    f"draw_count={int(trace_draw_count)}",
                    f"trace_sizes={trace_sizes}",
                    flush=True,
                )
            if trace_draw_count > 0:
                trace_img = trace_img_candidate

        cotracker_draw_count = 0
        if (
            cotracker_enabled_for_pass
            and cotracker_trace_overlays is not None
        ):
            cotracker_base_img = trace_img if trace_img is not None else img.clone()
            cotracker_trace_img, cotracker_draw_count = (
                cotracker_trace_utils.blend_cotracker_overlays(
                    img=cotracker_base_img,
                    overlay_img=cotracker_trace_overlays,
                    alpha=getattr(mvt, "cotracker_trace_alpha", 1.0),
                )
            )
            if cotracker_draw_count > 0:
                trace_img = cotracker_trace_img
            if (
                os.environ.get("BRIDGEVLA_TRACE_DEBUG_DRAW", "0") == "1"
                and cotracker_draw_count > 0
            ):
                print(
                    "[cotracker-trace-debug]",
                    "stage=" + ("mvt1" if mvt1_or_mvt2 else "mvt2"),
                    f"draw_count={int(cotracker_draw_count)}",
                    flush=True,
                )

        # Keep the trace-image branch shape-stable while removing all visual
        # trace information. Trace memory is built separately from
        # ee_trace_points, so this mode isolates the memory-only ablation
        # without changing the VLM image-token layout.
        if _runtime_env_enabled("BRIDGEVLA_DISABLE_TRACE_GROUP_INPUT"):
            trace_img = torch.zeros_like(img)
            include_trace_group_in_input = True

        if mvt.add_corr:
            mvt.img = img[:, :, 3:].clone().detach()
            mvt.trace_img = (
                trace_img[:, :, 3:].clone().detach()
                if trace_img is not None
                else None
            )
        else:
            mvt.img = img.clone().detach()
            mvt.trace_img = trace_img.clone().detach() if trace_img is not None else None
        mvt.trace_reference_img = (
            trace_reference_base_img.clone().detach()
            if trace_reference_base_img is not None
            else None
        )

        if mvt.add_pixel_loc:
            bs = img.shape[0]
            pixel_loc = mvt.pixel_loc.to(img.device)
            img = torch.cat(
                (img, pixel_loc.unsqueeze(0).repeat(bs, 1, 1, 1, 1)), dim=2
            )
            if trace_img is not None:
                trace_img = torch.cat(
                    (trace_img, pixel_loc.unsqueeze(0).repeat(bs, 1, 1, 1, 1)),
                    dim=2,
                )

        if trace_img is not None and include_trace_group_in_input:
            img = torch.cat((img, trace_img), dim=1)

        mvt.input_img = img.clone().detach()

        return img

    def uses_lora_checkpoint(self):
        return self.mvt1.uses_lora_checkpoint()

    def get_lora_metadata(self):
        return self.mvt1.get_lora_metadata()

    def _stage_two_anchor_from_wpt_local(self, wpt_local):
        if wpt_local is None:
            return None
        if wpt_local.ndim == 2:
            return wpt_local
        if wpt_local.ndim == 3:
            return wpt_local.mean(dim=1)
        raise ValueError(
            f"Unsupported waypoint shape for stage_two anchor: {tuple(wpt_local.shape)}"
        )

    def _stage_two_anchor_from_stage_one_out(self, out, dyn_cam_info=None):
        if self.num_action_heads <= 1:
            return self.get_wpt(
                out,
                y_q=None,
                mvt1_or_mvt2=True,
                dyn_cam_info=dyn_cam_info,
            )
        head_wpts = [
            self.get_wpt(
                out,
                y_q=None,
                mvt1_or_mvt2=True,
                dyn_cam_info=dyn_cam_info,
                head_idx=head_idx,
            )
            for head_idx in range(self.num_action_heads)
        ]
        return torch.stack(head_wpts, dim=1).mean(dim=1)

    @staticmethod
    def _select_action_head_conditioning(value, head_idx):
        if value is None:
            return None
        if value.ndim == 3:
            return value[:, head_idx, :]
        return value

    def _build_stage_two_trace_points(
        self,
        ee_trace_points,
        stage_two_anchor,
        head_idx,
    ):
        if ee_trace_points is None:
            return None

        trace_points_stage_two = []
        for sample_idx, sample_trace in enumerate(ee_trace_points):
            if sample_trace is None:
                trace_points_stage_two.append(None)
                continue
            color_order = None
            sample_traces = sample_trace
            if isinstance(sample_trace, dict):
                color_order = sample_trace.get("color_order", None)
                sample_traces = sample_trace.get("traces", None)
            if sample_traces is None or len(sample_traces) == 0:
                trace_points_stage_two.append(None)
                continue

            if _runtime_env_enabled("BRIDGEVLA_STAGE2_FULL_TRACE_GROUP"):
                transformed_traces = []
                for trace in sample_traces:
                    transformed_trace, _ = mvt_utils.trans_pc(
                        trace,
                        loc=stage_two_anchor[sample_idx : sample_idx + 1],
                        sca=self.st_sca,
                    )
                    transformed_traces.append(transformed_trace)
                sample_color_order = (
                    tuple(int(color) for color in color_order[: len(transformed_traces)])
                    if isinstance(color_order, (list, tuple))
                    else None
                )
                trace_points_stage_two.append(
                    {"traces": transformed_traces, "color_order": sample_color_order}
                )
            else:
                trace_idx = min(int(head_idx), len(sample_traces) - 1)
                selected_trace = sample_traces[trace_idx]
                selected_trace, _ = mvt_utils.trans_pc(
                    selected_trace,
                    loc=stage_two_anchor[sample_idx : sample_idx + 1],
                    sca=self.st_sca,
                )

                if isinstance(color_order, (list, tuple)) and len(color_order) > trace_idx:
                    sample_color_order = (int(color_order[trace_idx]),)
                elif isinstance(color_order, (list, tuple)) and len(color_order) > 0:
                    sample_color_order = (int(color_order[-1]),)
                else:
                    sample_color_order = None

                trace_points_stage_two.append(
                    {
                        "traces": [selected_trace],
                        "color_order": sample_color_order,
                    }
                )
        return trace_points_stage_two

    def verify_inp(
        self,
        pc,
        img_feat,
        img_aug,
        wpt_local,
        rot_x_y,
    ):
        bs = len(pc)
        assert bs == len(img_feat)

        if not self.training:
            # no img_aug when not training
            assert img_aug == 0
            # assert rot_x_y is None, f"rot_x_y={rot_x_y}"

        if self.training:
            assert (
                (not self.feat_ver == 1)
                or (not wpt_local is None)
            )

            if self.rot_ver == 0:
                assert rot_x_y is None, f"rot_x_y={rot_x_y}"
            elif self.rot_ver == 1:
                if self.num_action_heads > 1 and rot_x_y.ndim == 3:
                    assert rot_x_y.shape == (
                        bs,
                        self.num_action_heads,
                        2,
                    ), f"rot_x_y.shape={rot_x_y.shape}"
                else:
                    assert rot_x_y.shape == (bs, 2), f"rot_x_y.shape={rot_x_y.shape}"
                assert (rot_x_y >= 0).all() and (
                    rot_x_y < self.num_rot
                ).all(), f"rot_x_y={rot_x_y}"
            else:
                assert False

        for _pc, _img_feat in zip(pc, img_feat):
            np, x1 = _pc.shape
            np2, x2 = _img_feat.shape

            assert np == np2
            assert x1 == 3
            assert x2 == self.img_feat_dim


        if not (wpt_local is None):
            if self.num_action_heads > 1 and wpt_local.ndim == 3:
                bs5, head_count, x6 = wpt_local.shape
                assert bs == bs5
                assert head_count == self.num_action_heads
                assert x6 == 3, (
                    f"Does not support wpt_local of shape {wpt_local.shape}"
                )
            else:
                bs5, x6 = wpt_local.shape
                assert bs == bs5
                assert x6 == 3, (
                    f"Does not support wpt_local of shape {wpt_local.shape}"
                )

        if self.training:
            assert (not self.stage_two) or (not wpt_local is None)

    def forward(
        self,
        pc,
        img_feat,
        img_aug=0,
        wpt_local=None,
        rot_x_y=None,
        language_goal=None,
        ee_trace_points=None,
        cotracker_trace_overlays=None,
        trace_reference_img_in=None,
        trace_reference_pc_in=None,
        trace_reference_img_feat_in=None,
        **kwargs,
    ):
        """
        :param pc: list of tensors, each tensor of shape (num_points, 3)
        :param img_feat: list tensors, each tensor of shape
            (bs, num_points, img_feat_dim)
        :param proprio: tensor of shape (bs, priprio_dim)
        :param lang_emb: tensor of shape (bs, lang_len, lang_dim)
        :param img_aug: (float) magnitude of augmentation in rgb image
        :param wpt_local: gt location of the wpt in 3D, tensor of shape
            (bs, 3)
        :param rot_x_y: (bs, 2) rotation in x and y direction
        :param language_goal: str (bs,)language instruction
        """
        self.verify_inp(
            pc=pc,
            img_feat=img_feat,
            img_aug=img_aug,
            wpt_local=wpt_local,
            rot_x_y=rot_x_y,
        )
        with torch.no_grad():
            if self.training and (self.img_aug_2 != 0):
                for x in img_feat:
                    stdv = self.img_aug_2 * torch.rand(1, device=x.device)
                    # values in [-stdv, stdv]
                    noise = stdv * ((2 * torch.rand(*x.shape, device=x.device)) - 1)
                    x = x + noise
           
            img = self.render(
                pc=pc,
                img_feat=img_feat,
                img_aug=img_aug,
                mvt1_or_mvt2=True,
                dyn_cam_info=None,
                ee_trace_points=ee_trace_points,
                cotracker_trace_overlays=cotracker_trace_overlays,
                trace_reference_img=trace_reference_img_in,
                trace_reference_pc=trace_reference_pc_in,
                trace_reference_img_feat=trace_reference_img_feat_in,
            )
        if self.training:
            wpt_local_stage_one = wpt_local  
            wpt_local_stage_one = wpt_local_stage_one.clone().detach()
        else:
            wpt_local_stage_one = wpt_local
        
   
        coarse_kwargs = dict(kwargs)
        if self.trace_memory_mode == "stage_only":
            # Reset only temporal memory; initial-scene references remain cached.
            coarse_kwargs["trace_sep_state_in"] = None
            coarse_kwargs["trace_sep_anchor_state_in"] = None
            coarse_kwargs["trace_sep_initialized_in"] = None
            coarse_kwargs["trace_sep_write_mask"] = None
        coarse_kwargs["trace_sep_allow_write"] = True
        # XYZ trace tokens are a coarse-stage-only alternative to drawing the
        # same trace segments into the auxiliary image group.
        coarse_kwargs["trace_xyz_points"] = (
            getattr(self.mvt1, "xyz_trace_points", None)
            if _runtime_env_enabled("BRIDGEVLA_ENABLE_XYZ_TRACE_TOKENS")
            else None
        )
        with self._using_mvt1_renderer(self._renderer_for_stage(True)):
            out = self.mvt1(
                img=img,
                wpt_local=wpt_local_stage_one,
                rot_x_y=rot_x_y,
                language_goal=language_goal,
                forward_no_feat=True,
                # forward_no_feat=False,
                **coarse_kwargs,
            )
        out["mvt1_ori_img"]=img.clone().detach()
        out["mvt1_input_img"] = getattr(self.mvt1, "input_img", None)
        out["mvt1_trace_img"] = getattr(self.mvt1, "trace_img", None)
        out["trace_reference_img_out"] = getattr(self.mvt1, "trace_reference_img", None)
        trace_reference_pc_eff = []
        trace_reference_img_feat_eff = []
        if not isinstance(trace_reference_pc_in, (list, tuple)):
            trace_reference_pc_in = [None] * len(pc)
        if not isinstance(trace_reference_img_feat_in, (list, tuple)):
            trace_reference_img_feat_in = [None] * len(pc)
        for sample_idx, (pc_sample, img_feat_sample) in enumerate(zip(pc, img_feat)):
            ref_pc_sample = (
                trace_reference_pc_in[sample_idx]
                if sample_idx < len(trace_reference_pc_in)
                else None
            )
            ref_img_feat_sample = (
                trace_reference_img_feat_in[sample_idx]
                if sample_idx < len(trace_reference_img_feat_in)
                else None
            )
            if ref_pc_sample is None or ref_img_feat_sample is None:
                ref_pc_sample = pc_sample
                ref_img_feat_sample = img_feat_sample
            trace_reference_pc_eff.append(ref_pc_sample)
            trace_reference_img_feat_eff.append(ref_img_feat_sample)
        def visualize_tensor(tensor, save_path=None):
            """
            Visualize a tensor of shape (3, 3, 224, 224) as three separate images.
            Each image will show the three channels (RGB) of the corresponding view.
            
            Args:
                tensor: torch.Tensor of shape (3, 3, 224, 224)
                save_path: str, path to save the visualization. If None, only display the image.
            """
            # Convert tensor to numpy array
            tensor_np = tensor.detach().cpu().numpy()
            
            # Create a figure with 3 subplots
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Normalize the values to [0, 1] range
            tensor_np = (tensor_np - tensor_np.min()) / (tensor_np.max() - tensor_np.min())
            
            # Plot each view
            for i in range(3):
                # Transpose from (3, 224, 224) to (224, 224, 3) for RGB display
                img = np.transpose(tensor_np[i], (1, 2, 0))
                axes[i].imshow(img)
                axes[i].set_title(f'View {i+1}')
                axes[i].axis('off')
            
            plt.tight_layout()
            
            if save_path is not None:
                # Create directory if it doesn't exist
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Image saved to {save_path}")
            
            plt.show()
        # visualize_tensor(img[0,:,3:6], save_path="/PATH_TO_SAVE_DIR/debug.png")
        if self.stage_two:
            fine_kwargs = dict(kwargs)
            fine_kwargs["trace_sep_state_in"] = out.get(
                "trace_sep_state_out",
                fine_kwargs.get("trace_sep_state_in", None),
            )
            fine_kwargs["trace_sep_anchor_state_in"] = out.get(
                "trace_sep_anchor_state_out",
                fine_kwargs.get("trace_sep_anchor_state_in", None),
            )
            fine_kwargs["trace_sep_initialized_in"] = out.get(
                "trace_sep_initialized_out",
                fine_kwargs.get("trace_sep_initialized_in", None),
            )
            fine_kwargs["trace_sep_reference_features_in"] = out.get(
                "trace_sep_reference_features_out",
                fine_kwargs.get("trace_sep_reference_features_in", None),
            )
            fine_kwargs["trace_anchor_tokens_in"] = out.get(
                "trace_anchor_tokens_out",
                fine_kwargs.get("trace_anchor_tokens_in", None),
            )
            fine_kwargs["trace_reference_img_in"] = out.get(
                "trace_reference_img_out",
                fine_kwargs.get("trace_reference_img_in", None),
            )
            fine_kwargs["trace_sep_reset_mask"] = None
            fine_kwargs["trace_sep_allow_write"] = False
            fine_kwargs["trace_xyz_points"] = None

            if self.num_action_heads > 1:
                out_mvt2_head_outputs = []
                out_mvt2_trans_heads = []
                wpt_local1_heads = []
                rev_trans_heads = []
                mvt2_ori_img_heads = []
                mvt2_input_img_heads = []
                mvt2_trace_img_heads = []

                enable_stage_two_trace = os.environ.get(
                    "BRIDGEVLA_ENABLE_STAGE2_TRACE", "0"
                ).strip().lower() in {"1", "true", "yes", "on"}

                for head_idx in range(self.num_action_heads):
                    with torch.no_grad():
                        if self.training:
                            stage_two_anchor = self._select_action_head_conditioning(
                                wpt_local_stage_one,
                                head_idx,
                            )
                            stage_two_anchor_noisy = mvt_utils.add_uni_noi(
                                stage_two_anchor.clone().detach(),
                                2 * self.st_wpt_loc_aug,
                            )
                            pc_head, rev_trans_head = mvt_utils.trans_pc(
                                pc,
                                loc=stage_two_anchor_noisy,
                                sca=self.st_sca,
                            )
                            trace_reference_pc_head, _ = mvt_utils.trans_pc(
                                trace_reference_pc_eff,
                                loc=stage_two_anchor_noisy,
                                sca=self.st_sca,
                            )
                            head_wpt_local = self._select_action_head_conditioning(
                                wpt_local,
                                head_idx,
                            )
                            if self.st_wpt_loc_inp_no_noise:
                                wpt_local2_head, _ = mvt_utils.trans_pc(
                                    head_wpt_local,
                                    loc=stage_two_anchor_noisy,
                                    sca=self.st_sca,
                                )
                            else:
                                wpt_local2_head, _ = mvt_utils.trans_pc(
                                    head_wpt_local,
                                    loc=stage_two_anchor,
                                    sca=self.st_sca,
                                )
                        else:
                            stage_two_anchor = self.get_wpt(
                                out,
                                y_q=None,
                                mvt1_or_mvt2=True,
                                dyn_cam_info=None,
                                head_idx=head_idx,
                            )
                            pc_head, rev_trans_head = mvt_utils.trans_pc(
                                pc,
                                loc=stage_two_anchor,
                                sca=self.st_sca,
                            )
                            trace_reference_pc_head, _ = mvt_utils.trans_pc(
                                trace_reference_pc_eff,
                                loc=stage_two_anchor,
                                sca=self.st_sca,
                            )
                            stage_two_anchor_noisy = stage_two_anchor
                            wpt_local2_head = None

                        ee_trace_points_stage_two = None
                        if enable_stage_two_trace and ee_trace_points is not None:
                            ee_trace_points_stage_two = self._build_stage_two_trace_points(
                                ee_trace_points=ee_trace_points,
                                stage_two_anchor=stage_two_anchor_noisy,
                                head_idx=head_idx,
                            )

                        img_head = self.render(
                            pc=pc_head,
                            img_feat=img_feat,
                            img_aug=img_aug,
                            mvt1_or_mvt2=False,
                            dyn_cam_info=None,
                            ee_trace_points=ee_trace_points_stage_two,
                            cotracker_trace_overlays=None,
                            trace_reference_pc=trace_reference_pc_head,
                            trace_reference_img_feat=trace_reference_img_feat_eff,
                        )

                    rot_x_y_head = self._select_action_head_conditioning(
                        rot_x_y,
                        head_idx,
                    )
                    with self._using_mvt1_renderer(self._renderer_for_stage(False)):
                        out_mvt2_head = self.mvt1(
                            img=img_head,
                            wpt_local=wpt_local2_head,
                            rot_x_y=rot_x_y_head,
                            language_goal=language_goal,
                            forward_no_feat=False,
                            **fine_kwargs,
                        )
                    head_output = dict(out_mvt2_head["head_outputs"][head_idx])
                    out_mvt2_head_outputs.append(head_output)
                    out_mvt2_trans_heads.append(head_output["trans"])
                    wpt_local1_heads.append(stage_two_anchor_noisy)
                    rev_trans_heads.append(rev_trans_head)
                    mvt2_ori_img_heads.append(img_head.clone().detach())
                    mvt2_input_img_heads.append(getattr(self.mvt1, "input_img", None))
                    mvt2_trace_img_heads.append(getattr(self.mvt1, "trace_img", None))

                out["wpt_local1_heads"] = wpt_local1_heads
                out["rev_trans_heads"] = rev_trans_heads
                out["wpt_local1"] = wpt_local1_heads[0]
                out["rev_trans"] = rev_trans_heads[0]
                out["mvt2"] = {
                    "head_outputs": out_mvt2_head_outputs,
                    "trans_heads": out_mvt2_trans_heads,
                    "trans": out_mvt2_trans_heads[0],
                }
                out["mvt2_ori_img_heads"] = mvt2_ori_img_heads
                out["mvt2_input_img_heads"] = mvt2_input_img_heads
                out["mvt2_trace_img_heads"] = mvt2_trace_img_heads
                out["mvt2_ori_img"] = mvt2_ori_img_heads[0]
                out["mvt2_input_img"] = mvt2_input_img_heads[0]
                out["mvt2_trace_img"] = mvt2_trace_img_heads[0]
                return out

            with torch.no_grad():
                # adding then noisy location for training
                if self.training:
                    stage_two_anchor = self._stage_two_anchor_from_wpt_local(
                        wpt_local_stage_one
                    )
                    # noise is added so that the wpt_local2 is not exactly at
                    # the center of the pc
                    wpt_local_stage_one_noisy = mvt_utils.add_uni_noi(
                        stage_two_anchor.clone().detach(), 2 * self.st_wpt_loc_aug
                    )
                    pc, rev_trans = mvt_utils.trans_pc(
                        pc, loc=wpt_local_stage_one_noisy, sca=self.st_sca
                    )
                    trace_reference_pc_stage_two, _ = mvt_utils.trans_pc(
                        trace_reference_pc_eff,
                        loc=wpt_local_stage_one_noisy,
                        sca=self.st_sca,
                    )

                    if self.st_wpt_loc_inp_no_noise:
                        wpt_local2, _ = mvt_utils.trans_pc(
                            wpt_local, loc=wpt_local_stage_one_noisy, sca=self.st_sca
                        )
                    else:
                        wpt_local2, _ = mvt_utils.trans_pc(
                            wpt_local, loc=stage_two_anchor, sca=self.st_sca
                        )

                else:
                    stage_two_anchor = self._stage_two_anchor_from_stage_one_out(
                        out,
                        dyn_cam_info=None,
                    )
                    pc, rev_trans = mvt_utils.trans_pc(
                        pc, loc=stage_two_anchor, sca=self.st_sca
                    )
                    trace_reference_pc_stage_two, _ = mvt_utils.trans_pc(
                        trace_reference_pc_eff,
                        loc=stage_two_anchor,
                        sca=self.st_sca,
                    )
                    # bad name!
                    wpt_local_stage_one_noisy = stage_two_anchor

                    # must pass None to mvt2 while in eval
                    wpt_local2 = None

                enable_stage_two_trace = os.environ.get(
                    "BRIDGEVLA_ENABLE_STAGE2_TRACE", "0"
                ).strip().lower() in {"1", "true", "yes", "on"}
                ee_trace_points_stage_two = None
                if enable_stage_two_trace and ee_trace_points is not None:
                    ee_trace_points_stage_two = self._build_stage_two_trace_points(
                        ee_trace_points=ee_trace_points,
                        stage_two_anchor=wpt_local_stage_one_noisy,
                        head_idx=0,
                    )

                img = self.render(
                    pc=pc,
                    img_feat=img_feat,
                    img_aug=img_aug,
                    mvt1_or_mvt2=False,
                    dyn_cam_info=None,
                    ee_trace_points=ee_trace_points_stage_two,
                    cotracker_trace_overlays=None,
                    trace_reference_pc=trace_reference_pc_stage_two,
                    trace_reference_img_feat=trace_reference_img_feat_eff,
                )

            with self._using_mvt1_renderer(self._renderer_for_stage(False)):
                out_mvt2 = self.mvt1(
                    img=img,
                    wpt_local=wpt_local2,
                    rot_x_y=rot_x_y,
                    language_goal=language_goal,
                    forward_no_feat=False,
                    **fine_kwargs,
                )

            out["wpt_local1"] = wpt_local_stage_one_noisy
            out["rev_trans"] = rev_trans 
            out["mvt2"] = out_mvt2
            if (
                os.environ.get("BRIDGEVLA_MEMORY_HEATMAP_PROBE_TARGET_FRAME", "stage2")
                .strip().lower() == "stage2"
                and "memory_heatmap_predictions" in out_mvt2
            ):
                out["memory_heatmap_predictions"] = out_mvt2[
                    "memory_heatmap_predictions"
                ]
            out["mvt2_ori_img"]=img.clone().detach()
            out["mvt2_input_img"] = getattr(self.mvt1, "input_img", None)
            out["mvt2_trace_img"] = getattr(self.mvt1, "trace_img", None)

        return out




if __name__ == "__main__":
    cfg = get_cfg_defaults()
    mvt = MVT(**cfg)
    breakpoint()
