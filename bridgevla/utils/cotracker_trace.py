import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

import bridgevla.mvt.utils as mvt_utils
import bridgevla.utils.rvt_utils as rvt_utils
from bridgevla.mvt.augmentation import apply_se3_aug_con_with_transform
from bridgevla.utils.ee_trace import resolve_render_view_indices
from bridgevla.utils.trace_overlay import TraceOverlayProcessor, list_image_paths


_DEFAULT_VIEW_NAMES = ("top", "front", "right")
_GEMBENCH_DEFAULT_CAMERAS = ("front", "left_shoulder", "right_shoulder", "wrist")
_VIEW_TO_CAMERA = {
    "top": "left_shoulder",
    "front": "front",
    "right": "right_shoulder",
}


def _warn_once(flag_name: str, message: str) -> None:
    if os.environ.get(flag_name, "0") == "1":
        return
    print(message, flush=True)
    os.environ[flag_name] = "1"


def _to_numpy_uint8_rgb(image_like) -> Optional[np.ndarray]:
    if image_like is None:
        return None
    if torch.is_tensor(image_like):
        arr = image_like.detach().cpu().numpy()
    else:
        arr = np.asarray(image_like)

    if arr.ndim >= 4:
        arr = arr[-1]
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 3 or arr.shape[-1] not in (1, 3):
        return None
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    if arr.dtype == np.uint8:
        return arr

    arr = arr.astype(np.float32)
    if arr.min() < 0.0:
        arr = (arr + 1.0) * 0.5
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8)


def _pil_to_overlay_tensor(
    image: Image.Image,
    image_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if image.mode == "RGBA":
        image = image.convert("RGB")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).to(device=device, dtype=dtype)


def blend_cotracker_overlays(
    img: torch.Tensor,
    overlay_img: torch.Tensor,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, int]:
    if overlay_img is None:
        return img, 0

    alpha = float(max(0.0, min(1.0, alpha)))
    out = img.clone()
    rgb_slice = slice(3, 6) if out.shape[2] >= 6 else slice(0, 3)
    base_rgb = out[:, :, rgb_slice]
    mask = overlay_img.sum(dim=2, keepdim=True) > 0
    draw_count = int(mask.any(dim=-1).any(dim=-1).sum().item())
    if draw_count <= 0:
        return out, 0

    blended = base_rgb * (1.0 - alpha) + overlay_img * alpha
    out[:, :, rgb_slice] = torch.where(mask, blended, base_rgb)
    return out, draw_count


def _to_batch_items(value, batch_size: int):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == batch_size:
            return list(value)
        if batch_size == 1:
            return [value]
        return None
    if torch.is_tensor(value):
        flat = value.detach().cpu().view(-1)
        if flat.numel() == batch_size:
            return flat.tolist()
        if batch_size == 1:
            return [flat.tolist()]
        return None
    if isinstance(value, np.ndarray):
        if value.ndim == 0 and batch_size == 1:
            return [value.item()]
        flat = value.reshape(-1)
        if flat.size == batch_size:
            return flat.tolist()
        if batch_size == 1:
            return [value.tolist()]
        return None
    return [value] if batch_size == 1 else None


def _decode_camera_order(csv_or_seq) -> List[str]:
    if csv_or_seq is None:
        return list(_GEMBENCH_DEFAULT_CAMERAS)
    if isinstance(csv_or_seq, str):
        order = [x.strip() for x in csv_or_seq.split(",") if x.strip()]
        return order or list(_GEMBENCH_DEFAULT_CAMERAS)
    if isinstance(csv_or_seq, (list, tuple)):
        order = [str(x).strip() for x in csv_or_seq if str(x).strip()]
        return order or list(_GEMBENCH_DEFAULT_CAMERAS)
    return list(_GEMBENCH_DEFAULT_CAMERAS)


class CoTrackerTraceGenerator:
    def __init__(
        self,
        enable: bool = False,
        render_views: str = "top,front,right",
        alpha: float = 1.0,
        begin_track_step: int = 12,
        redraw_frequency: int = 25,
        num_points: int = 5,
        buffer_size: int = 12,
        window_size: int = 12,
        grid_size: int = 40,
        min_motion: float = 1.0,
        cotracker_root: str = "",
        cotracker_checkpoint: str = "",
    ):
        self.enabled = bool(enable)
        self.render_views = render_views
        self.alpha = float(alpha)
        self.begin_track_step = int(begin_track_step)
        self.redraw_frequency = int(redraw_frequency)
        self.num_points = int(num_points)
        self.buffer_size = int(buffer_size)
        self.window_size = int(window_size)
        self.grid_size = int(grid_size)
        self.min_motion = float(min_motion)
        self.cotracker_root = cotracker_root
        self.cotracker_checkpoint = cotracker_checkpoint

        self._predictor = None
        self._predictor_device = None
        self._train_data_root = None
        self._episode_image_dir_cache: Dict[Tuple[str, int, str], List[Path]] = {}
        self._train_task_envs: Dict[str, object] = {}
        self._train_episode_cache = OrderedDict()
        self._train_episode_cache_size = 16
        self._eval_processors: Dict[str, TraceOverlayProcessor] = {}
        self._projected_frame_cache = OrderedDict()
        self._projected_frame_cache_size = 128
        self._last_training_source_batch: Optional[torch.Tensor] = None

    def set_training_data_root(self, data_root: str) -> None:
        self._train_data_root = data_root

    def __del__(self):
        for env in self._train_task_envs.values():
            try:
                env.close()
            except Exception:
                pass

    def reset_eval_history(self) -> None:
        self._eval_processors = {}

    def get_last_training_source_batch(self) -> Optional[torch.Tensor]:
        return self._last_training_source_batch

    def _get_cotracker_root(self) -> str:
        return self.cotracker_root or os.environ.get("BRIDGEVLA_COTRACKER_ROOT", "")

    def _get_cotracker_checkpoint(self) -> str:
        return self.cotracker_checkpoint or os.environ.get(
            "BRIDGEVLA_COTRACKER_CHECKPOINT", ""
        )

    def _ensure_predictor(self, device: torch.device) -> bool:
        if not self.enabled:
            return False
        device_str = str(device)
        if self._predictor is not None and self._predictor_device == device_str:
            return True

        checkpoint = self._get_cotracker_checkpoint()
        root = self._get_cotracker_root()
        if root and os.path.isdir(root) and root not in sys.path:
            sys.path.insert(0, root)

        try:
            from cotracker.predictor import CoTrackerPredictor
        except Exception as exc:
            _warn_once(
                "BRIDGEVLA_COTRACKER_IMPORT_WARNED",
                f"[cotracker-trace] unable to import CoTracker: {exc}",
            )
            return False

        if not checkpoint or not os.path.exists(checkpoint):
            _warn_once(
                "BRIDGEVLA_COTRACKER_CKPT_WARNED",
                "[cotracker-trace] missing checkpoint; set "
                "BRIDGEVLA_COTRACKER_CHECKPOINT or exp_cfg.rvt.cotracker_trace_checkpoint",
            )
            return False

        predictor = CoTrackerPredictor(checkpoint=str(checkpoint)).to(device)
        predictor.eval()
        self._predictor = predictor
        self._predictor_device = device_str
        self.reset_eval_history()
        return True

    def _new_processor(self, device: torch.device) -> Optional[TraceOverlayProcessor]:
        if not self._ensure_predictor(device):
            return None
        return TraceOverlayProcessor(
            cotracker_predictor=self._predictor,
            device=device,
            begin_track_step=self.begin_track_step,
            redraw_frequency=self.redraw_frequency,
            num_points=self.num_points,
            buffer_size=self.buffer_size,
            window_size=self.window_size,
            grid_size=self.grid_size,
            min_motion=self.min_motion,
        )

    def _render_projected_views_from_obs_dict(
        self,
        obs_dict: Dict[str, np.ndarray],
        renderer,
        scene_bounds,
        place_with_mean: bool,
        image_size: int,
        device: torch.device,
        aug_transform: Optional[Dict[str, torch.Tensor]] = None,
        action_gripper_pose: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, Image.Image]]:
        if renderer is None:
            return None

        cameras = ("front", "left_shoulder", "right_shoulder", "wrist")
        obs = []
        pcd = []
        for cam in cameras:
            rgb = obs_dict.get(f"{cam}_rgb", None)
            xyz = obs_dict.get(f"{cam}_point_cloud", None)
            if rgb is None or xyz is None:
                return None
            rgb_t = torch.from_numpy(np.asarray(rgb)).unsqueeze(0).to(
                device=device, dtype=torch.float32
            )
            rgb_t = (rgb_t / 255.0) * 2.0 - 1.0
            xyz_t = torch.from_numpy(np.asarray(xyz)).unsqueeze(0).to(
                device=device, dtype=torch.float32
            )
            obs.append([rgb_t, xyz_t])
            pcd.append(xyz_t)

        pc, img_feat = rvt_utils.get_pc_img_feat(obs, pcd)
        if aug_transform is not None and action_gripper_pose is not None:
            action_gripper_pose = torch.as_tensor(
                np.asarray(action_gripper_pose, dtype=np.float32),
                device=device,
                dtype=torch.float32,
            ).view(1, 7)
            pc = apply_se3_aug_con_with_transform(
                pcd=pc,
                action_gripper_pose=action_gripper_pose,
                aug_transform=aug_transform,
                ver=2,
            )[2]
        pc, img_feat = rvt_utils.move_pc_in_bound(
            pc, img_feat, scene_bounds, no_op=False
        )
        if len(pc) == 0:
            return None

        pc = [
            mvt_utils.place_pc_in_cube(
                _pc,
                with_mean_or_bounds=place_with_mean,
                scene_bounds=None if place_with_mean else scene_bounds,
            )[0]
            for _pc in pc
        ]

        rendered = renderer(
            pc[0],
            img_feat[0],
            fix_cam=True,
            dyn_cam_info=None,
        )
        rendered = rendered.permute(0, 3, 1, 2)
        rgb = rendered[:, 3:6] if rendered.shape[1] >= 6 else rendered[:, :3]

        view_names = list(_DEFAULT_VIEW_NAMES[: rgb.shape[0]])
        out = {}
        for view_idx, view_name in enumerate(view_names):
            arr = rgb[view_idx].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            arr = (arr * 255.0).astype(np.uint8)
            image = Image.fromarray(arr, mode="RGB")
            if image.size != (image_size, image_size):
                image = image.resize((image_size, image_size), Image.BILINEAR)
            out[view_name] = image
        return out

    def render_projected_views_from_pc_img_feat(
        self,
        pc,
        img_feat,
        renderer,
        image_size: int,
    ) -> Optional[Dict[str, Image.Image]]:
        if renderer is None or pc is None or img_feat is None or len(pc) == 0:
            return None
        rendered = renderer(
            pc[0],
            img_feat[0],
            fix_cam=True,
            dyn_cam_info=None,
        )
        rendered = rendered.permute(0, 3, 1, 2)
        rgb = rendered[:, 3:6] if rendered.shape[1] >= 6 else rendered[:, :3]
        out: Dict[str, Image.Image] = {}
        for view_idx, view_name in enumerate(_DEFAULT_VIEW_NAMES[: rgb.shape[0]]):
            arr = rgb[view_idx].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            arr = (arr * 255.0).astype(np.uint8)
            image = Image.fromarray(arr, mode="RGB")
            if image.size != (image_size, image_size):
                image = image.resize((image_size, image_size), Image.BILINEAR)
            out[view_name] = image
        return out

    def _overlay_from_frames(
        self,
        frame_images: Sequence[Image.Image],
        image_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        processor = self._new_processor(device)
        if processor is None or len(frame_images) == 0:
            return None

        processor.reset()
        for image in frame_images:
            processor.process_image(image)

        overlay = processor.render_current_trace(
            size=(image_size, image_size),
            background="black",
        )
        if overlay is None:
            return None
        return _pil_to_overlay_tensor(overlay, image_size, device, dtype)

    def _resolve_view_names(self, num_img: int) -> List[str]:
        indices = resolve_render_view_indices(self.render_views, num_img)
        names = list(_DEFAULT_VIEW_NAMES)
        return [names[idx] for idx in indices if idx < len(names)]

    def build_training_overlays(
        self,
        tasks,
        replay_sample,
        num_img: int,
        image_size: int,
        device: torch.device,
        dtype: torch.dtype,
        renderer=None,
        scene_bounds=None,
        place_with_mean: bool = True,
        aug_transform: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Optional[torch.Tensor]:
        if not self.enabled or not self._ensure_predictor(device):
            return None
        return replay_sample["cotracker_overlays"].to(device=device, dtype=dtype)

    def _extract_eval_image(self, observation, camera_name: str) -> Optional[Image.Image]:
        key = f"{camera_name}_rgb"
        if key not in observation:
            return None
        image = _to_numpy_uint8_rgb(observation[key])
        if image is None:
            return None
        return Image.fromarray(image, mode="RGB")

    def build_eval_overlays(
        self,
        observation,
        step: int,
        num_img: int,
        image_size: int,
        device: torch.device,
        dtype: torch.dtype,
        rendered_views: Optional[Dict[str, Image.Image]] = None,
    ) -> Optional[torch.Tensor]:
        if not self.enabled or not self._ensure_predictor(device):
            return None

        if step == 0:
            self.reset_eval_history()

        view_names = self._resolve_view_names(num_img)
        if not view_names:
            return None

        overlay_batch = torch.zeros(
            (1, num_img, 3, image_size, image_size),
            device=device,
            dtype=dtype,
        )
        has_any = False
        for view_name in view_names:
            image = None
            if rendered_views is not None:
                image = rendered_views.get(view_name, None)
            if image is None:
                camera_name = _VIEW_TO_CAMERA.get(view_name, view_name)
                image = self._extract_eval_image(observation, camera_name)
            if image is None:
                continue
            processor = self._eval_processors.get(view_name, None)
            if processor is None:
                processor = self._new_processor(device)
                if processor is None:
                    continue
                self._eval_processors[view_name] = processor
            processor.process_image(image)
            overlay = processor.render_current_trace(
                size=(image_size, image_size),
                background="black",
            )
            if overlay is None:
                continue
            view_idx = _DEFAULT_VIEW_NAMES.index(view_name)
            overlay_batch[0, view_idx] = _pil_to_overlay_tensor(
                overlay,
                image_size=image_size,
                device=device,
                dtype=dtype,
            )
            has_any = True
        return overlay_batch if has_any else None
