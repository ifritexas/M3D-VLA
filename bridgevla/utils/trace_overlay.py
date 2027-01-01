import colorsys
import json
import os
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw


def numeric_image_sort_key(path: Path) -> Tuple[int, str]:
    stem = path.stem
    try:
        return int(stem), path.name
    except ValueError:
        return 10**18, path.name


def ensure_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.symlink_to(src)


def hsv_palette(num_points: int) -> List[Tuple[int, int, int]]:
    colors: List[Tuple[int, int, int]] = []
    for point_idx in range(max(1, num_points)):
        r, g, b = colorsys.hsv_to_rgb(point_idx / max(1, num_points), 1.0, 1.0)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors


class TraceOverlayProcessor:
    def __init__(
        self,
        cotracker_predictor,
        device: torch.device,
        begin_track_step: int = 12,
        redraw_frequency: int = 25,
        num_points: int = 5,
        buffer_size: int = 12,
        window_size: int = 12,
        grid_size: int = 40,
        min_motion: float = 1.0,
    ):
        self.cotracker_predictor = cotracker_predictor
        self.device = device
        self.begin_track_step = begin_track_step
        self.redraw_frequency = redraw_frequency
        self.num_points = num_points
        self.buffer_size = buffer_size
        self.window_size = window_size
        self.grid_size = grid_size
        self.min_motion = min_motion

        self.step = 0
        self.traced = False
        self.trace_buffer: Optional[np.ndarray] = None
        self.image_buffer: Deque[np.ndarray] = deque(maxlen=self.buffer_size)
        self._trace_dirty = True

    def reset(self) -> None:
        self.step = 0
        self.traced = False
        self.trace_buffer = None
        self.image_buffer.clear()
        self._trace_dirty = True

    def process_image(self, image: Image.Image) -> Tuple[Image.Image, bool]:
        self.step += 1
        image = image.convert("RGB")
        image_array = np.array(image, dtype=np.uint8).transpose(2, 0, 1)[None, :]
        self.image_buffer.append(image_array)
        self._trace_dirty = True

        trace = self._get_current_trace()
        if trace is None:
            self.traced = False
            return image, False

        image_overlaid = self._visualize_trace(image.copy(), trace)
        return image_overlaid, True

    def render_current_trace(
        self,
        size: Optional[Tuple[int, int]] = None,
        background: str = "black",
    ) -> Optional[Image.Image]:
        trace = self._get_current_trace()
        if trace is None:
            return None

        if trace.shape[0] < 2 or trace.shape[1] == 0:
            return None

        if size is None:
            if not self.image_buffer:
                return None
            _, _, height, width = self.image_buffer[-1].shape
            size = (width, height)

        width, height = int(size[0]), int(size[1])
        if background == "transparent":
            canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            canvas = self._visualize_trace_rgba(canvas, trace)
        else:
            canvas = Image.new("RGB", (width, height), (0, 0, 0))
            canvas = self._visualize_trace(canvas, trace)
        return canvas

    def _get_current_trace(self) -> Optional[np.ndarray]:
        if self._trace_dirty:
            self._refresh_trace()
        if not self.traced or self.trace_buffer is None:
            return None
        return self.trace_buffer[-self.window_size :]

    def _refresh_trace(self) -> None:
        self._trace_dirty = False
        self.traced = False
        self.trace_buffer = None
        # TraceVLA-style behavior for our setting: whenever the model needs an
        # input frame, rerun dense tracking on the current rolling history
        # window, then draw only the final frame with the sampled active tracks.
        if len(self.image_buffer) < max(2, self.begin_track_step):
            return
        self._run_cotracker()

    def _run_cotracker(self) -> None:
        video = torch.from_numpy(np.concatenate(list(self.image_buffer), axis=0)).unsqueeze(0).float()
        video = video.to(device=self.device)
        with torch.no_grad():
            pred_tracks, pred_visibility = self.cotracker_predictor(video, grid_size=self.grid_size)

        trace = pred_tracks[0].detach().cpu().numpy()
        height, width = video.shape[-2:]
        trace = self._filter_points(trace, (height, width))
        if trace.shape[0] < 2 or trace.shape[1] == 0:
            return

        distance = np.mean(np.sum(np.abs(trace[1:] - trace[:-1]), axis=-1), axis=0)
        moving_ids = np.where(distance > self.min_motion)[0]
        if moving_ids.shape[0] <= self.num_points:
            return

        sampled_ids = np.random.choice(moving_ids, size=self.num_points, replace=False)
        sampled_ids = np.sort(sampled_ids)
        self.traced = True
        self.trace_buffer = trace[:, sampled_ids]

    @staticmethod
    def _filter_points(
        trace: np.ndarray,
        img_shape: Tuple[int, int],
    ) -> np.ndarray:
        height, width = img_shape
        in_bounds = (
            (trace[..., 0] >= 0)
            & (trace[..., 0] < width)
            & (trace[..., 1] >= 0)
            & (trace[..., 1] < height)
        )
        valid_points_mask = np.all(in_bounds, axis=0)
        return trace[:, valid_points_mask, :]

    @staticmethod
    def _visualize_trace(
        image: Image.Image,
        trace: np.ndarray,
        linewidth: int = 2,
        arrow_length: int = 6,
        arrow_angle: int = 40,
    ) -> Image.Image:
        draw = ImageDraw.Draw(image)
        num_steps_to_trace, num_points, _ = trace.shape
        colors = hsv_palette(num_points)

        for point_idx in range(num_points):
            color = colors[point_idx]
            for step_idx in range(num_steps_to_trace - 1):
                start_point = tuple(trace[step_idx, point_idx])
                end_point = tuple(trace[step_idx + 1, point_idx])
                draw.line([start_point, end_point], fill=color, width=linewidth)

        if num_steps_to_trace < 2:
            return image

        angle_rad = np.deg2rad(arrow_angle)
        for point_idx in range(num_points):
            final_point = np.array(trace[-1, point_idx], dtype=np.float32)
            prev_point = np.array(trace[-2, point_idx], dtype=np.float32)
            direction = final_point - prev_point
            norm = np.linalg.norm(direction)
            if norm == 0:
                continue
            direction = direction / norm
            color = colors[point_idx]
            left_wing = np.array(
                [
                    final_point[0] - arrow_length * np.cos(angle_rad) * direction[0]
                    + arrow_length * np.sin(angle_rad) * direction[1],
                    final_point[1] - arrow_length * np.cos(angle_rad) * direction[1]
                    - arrow_length * np.sin(angle_rad) * direction[0],
                ]
            )
            right_wing = np.array(
                [
                    final_point[0] - arrow_length * np.cos(angle_rad) * direction[0]
                    - arrow_length * np.sin(angle_rad) * direction[1],
                    final_point[1] - arrow_length * np.cos(angle_rad) * direction[1]
                    + arrow_length * np.sin(angle_rad) * direction[0],
                ]
            )
            draw.polygon(
                [tuple(final_point), tuple(left_wing), tuple(right_wing)],
                fill=color,
                outline=color,
            )
        return image

    @staticmethod
    def _visualize_trace_rgba(
        image: Image.Image,
        trace: np.ndarray,
        linewidth: int = 2,
        arrow_length: int = 6,
        arrow_angle: int = 40,
    ) -> Image.Image:
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        draw = ImageDraw.Draw(image, "RGBA")
        num_steps_to_trace, num_points, _ = trace.shape
        colors = hsv_palette(num_points)
        rgba_colors = [tuple(color) + (255,) for color in colors]

        for point_idx in range(num_points):
            color = rgba_colors[point_idx]
            for step_idx in range(num_steps_to_trace - 1):
                start_point = tuple(trace[step_idx, point_idx])
                end_point = tuple(trace[step_idx + 1, point_idx])
                draw.line([start_point, end_point], fill=color, width=linewidth)

        if num_steps_to_trace < 2:
            return image

        angle_rad = np.deg2rad(arrow_angle)
        for point_idx in range(num_points):
            final_point = np.array(trace[-1, point_idx], dtype=np.float32)
            prev_point = np.array(trace[-2, point_idx], dtype=np.float32)
            direction = final_point - prev_point
            norm = np.linalg.norm(direction)
            if norm == 0:
                continue
            direction = direction / norm
            color = rgba_colors[point_idx]
            left_wing = np.array(
                [
                    final_point[0] - arrow_length * np.cos(angle_rad) * direction[0]
                    + arrow_length * np.sin(angle_rad) * direction[1],
                    final_point[1] - arrow_length * np.cos(angle_rad) * direction[1]
                    - arrow_length * np.sin(angle_rad) * direction[0],
                ]
            )
            right_wing = np.array(
                [
                    final_point[0] - arrow_length * np.cos(angle_rad) * direction[0]
                    - arrow_length * np.sin(angle_rad) * direction[1],
                    final_point[1] - arrow_length * np.cos(angle_rad) * direction[1]
                    + arrow_length * np.sin(angle_rad) * direction[0],
                ]
            )
            draw.polygon(
                [tuple(final_point), tuple(left_wing), tuple(right_wing)],
                fill=color,
                outline=color,
            )
        return image


def create_episode_mirror(src_episode_dir: Path, dst_episode_dir: Path) -> None:
    dst_episode_dir.mkdir(parents=True, exist_ok=True)
    for child in src_episode_dir.iterdir():
        dst_child = dst_episode_dir / child.name
        if child.name.startswith("front_trace_"):
            continue
        ensure_symlink(child, dst_child)


def save_trace_manifest(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def list_episode_dirs(episodes_dir: Path) -> List[Path]:
    def episode_sort_key(path: Path) -> Tuple[int, str]:
        name = path.name
        if name.startswith("episode"):
            try:
                return int(name[len("episode") :]), name
            except ValueError:
                pass
        return 10**18, name

    return sorted(
        [path for path in episodes_dir.iterdir() if path.is_dir() and path.name.startswith("episode")],
        key=episode_sort_key,
    )


def list_image_paths(image_dir: Path) -> List[Path]:
    return sorted(
        [path for path in image_dir.iterdir() if path.is_file()],
        key=numeric_image_sort_key,
    )


def process_episode_directory(
    processor: TraceOverlayProcessor,
    src_episode_dir: Path,
    dst_episode_dir: Path,
    camera_name: str,
    overwrite: bool = False,
) -> Dict:
    create_episode_mirror(src_episode_dir, dst_episode_dir)

    src_image_dir = src_episode_dir / f"{camera_name}_rgb"
    dst_image_dir = dst_episode_dir / f"{camera_name}_trace_rgb"
    dst_image_dir.mkdir(parents=True, exist_ok=True)
    meta_path = dst_episode_dir / f"{camera_name}_trace_meta.json"
    flags_path = dst_episode_dir / f"{camera_name}_trace_has_trace.npy"

    if meta_path.exists() and flags_path.exists() and not overwrite:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    image_paths = list_image_paths(src_image_dir)
    processor.reset()

    has_trace_flags: List[bool] = []
    written_frames = 0
    for image_path in image_paths:
        dst_image_path = dst_image_dir / image_path.name
        if dst_image_path.exists() and not overwrite:
            has_trace_flags.append(False)
            continue

        image = Image.open(image_path).convert("RGB")
        image_overlaid, has_trace = processor.process_image(image)
        image_overlaid.save(dst_image_path)
        has_trace_flags.append(bool(has_trace))
        written_frames += 1

    np.save(flags_path, np.array(has_trace_flags, dtype=np.bool_))

    episode_manifest = {
        "camera_name": camera_name,
        "episode": src_episode_dir.name,
        "num_frames": len(image_paths),
        "num_overlay_frames": int(np.sum(has_trace_flags)),
        "overlay_dir": str(dst_image_dir),
        "source_dir": str(src_image_dir),
        "written_frames": written_frames,
    }
    save_trace_manifest(meta_path, episode_manifest)
    return episode_manifest


def build_task_manifest(
    source_task_dir: Path,
    output_task_dir: Path,
    camera_name: str,
    episode_manifests: Iterable[Dict],
    config: Dict,
) -> Dict:
    episode_manifests = list(episode_manifests)
    return {
        "camera_name": camera_name,
        "source_task_dir": str(source_task_dir),
        "output_task_dir": str(output_task_dir),
        "num_episodes": len(episode_manifests),
        "num_frames": int(sum(item["num_frames"] for item in episode_manifests)),
        "num_overlay_frames": int(sum(item["num_overlay_frames"] for item in episode_manifests)),
        "config": config,
        "episodes": episode_manifests,
    }
