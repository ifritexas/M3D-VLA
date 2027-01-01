import json
import math
import os
import pickle
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageDraw

import bridgevla.mvt.utils as mvt_utils


_DEFAULT_VIEW_NAMES = ("top", "front", "right")
_LOW_DIM_PICKLE = "low_dim_obs.pkl"
_TRACE_JOINT_COLORS = (
    (64, 160, 255),
    (255, 64, 64),
    (64, 255, 64),
    (255, 220, 64),
)
_TRACE_SHARED_SEGMENT_COLORS_RGB = (
    (255, 64, 64),
    (64, 255, 64),
    (64, 160, 255),
)
_TRACE_SHARED_SEGMENT_COLORS_YPB = (
    (255, 220, 64),
    (192, 96, 255),
    (160, 100, 48),
)
_TRACE_BLUE_COLOR = (64, 160, 255)
_TRACE_OUTLINE_COLOR = (0, 0, 0)
_TRACE_OUTLINE_INNER_COLOR = (255, 255, 255)
_TRACE_EE_VISUAL_KEYS = ("Panda_gripper_visual_pose",)
_DEFAULT_RETAIN_CLOSED_TRACE_SEGMENTS = 3
_DEFAULT_CLOSED_SEGMENT_ALPHAS_NEWEST_FIRST = (1.0, 0.7, 0.4)
_DEFAULT_FULL_OPEN_GRIPPER_THRESHOLD = 0.95
_EVAL_VISIBLE_TRACE_MIN_POINTS = 2
# Joint-augmented trace points are still supported, but the default mode now
# uses only the end-effector / gripper-center trace.
_TRACE_JOINT_INDICES = (6, 4, 3)
_TRACE_JOINT_ONLY_INDICES = (6, 4, 3)
_TRACE_POSE_VISUAL_KEYS = (
    "Panda_link6_visual_pose",
    "Panda_link4_visual_pose",
    "Panda_link3_visual_pose",
    "Panda_gripper_visual_pose",
)
_TRACE_POSE_JOINT_ONLY_VISUAL_KEYS = (
    "Panda_link6_visual_pose",
    "Panda_link4_visual_pose",
    "Panda_link3_visual_pose",
)
# Exact RLBench Panda joint origins/fixed transforms from the official
# `rlbench/urdfs/panda/panda.urdf`. We need these exact values because
# `gripper_matrix` is the world pose of `Panda_tip`, not a simplified TCP.
_PANDA_JOINT_ORIGINS = (
    ((-0.267962, -0.006392, 1.083032), (-3.141593, 3.141593, -3.141593)),
    ((0.0, -0.0, 0.0), (1.570796, 3.141593, -3.141593)),
    ((0.0, -0.316, 0.0), (-1.570797, 3.141593, -3.141593)),
    ((0.0825, -0.0, -0.0), (-1.570796, 3.141593, 3.141593)),
    ((-0.082081, 0.383554, -0.000219), (1.570796, 3.141591, -3.141592)),
    ((0.0, -0.0, 0.0), (-1.570795, 3.141593, 3.141593)),
    ((0.088, 0.0, 0.0), (-1.570797, 3.141593, -3.141593)),
)
_PANDA_TIP_FIXED_TRANSFORMS = (
    ((-0.0, -0.0, 0.107), (-3.141592, 3.141593, -1.570795)),
    ((0.001418, -0.001408, 0.109935), (-3.141592, 3.141591, -2.356195)),
)


def _dedupe_preserve_order(items):
    out = []
    seen = set()
    for item in items:
        if item in seen:
            continue
        out.append(item)
        seen.add(item)
    return out


def _parse_trace_color_triplet(raw_value):
    digits = []
    current = []
    for ch in str(raw_value):
        if ch.isdigit():
            current.append(ch)
        elif current:
            digits.append("".join(current))
            current = []
    if current:
        digits.append("".join(current))
    if len(digits) != 3:
        return None
    try:
        return tuple(max(0, min(255, int(item))) for item in digits)
    except ValueError:
        return None


@lru_cache(maxsize=None)
def _shared_trace_segment_colors_from_env(raw_value):
    raw_value = "" if raw_value is None else str(raw_value).strip()
    if raw_value == "":
        return _TRACE_SHARED_SEGMENT_COLORS_YPB
    colors = []
    for item in raw_value.replace("/", ";").split(";"):
        item = item.strip()
        if not item:
            continue
        triplet = _parse_trace_color_triplet(item)
        if triplet is not None:
            colors.append(triplet)
    return tuple(colors) if colors else _TRACE_SHARED_SEGMENT_COLORS_YPB


def _default_shared_trace_segment_colors_for_style(style):
    style = "" if style is None else str(style).strip().lower()
    if style in {
        "ypb",
        "yellow_purple_brown",
        "yellow-purple-brown",
        "yellowpurplebrown",
    }:
        return _TRACE_SHARED_SEGMENT_COLORS_YPB
    return _TRACE_SHARED_SEGMENT_COLORS_RGB


def _shared_trace_segment_colors():
    raw_value = os.environ.get("BRIDGEVLA_EE_TRACE_SHARED_SEGMENT_COLORS", "")
    raw_value = "" if raw_value is None else str(raw_value).strip()
    if raw_value != "":
        return _shared_trace_segment_colors_from_env(raw_value)
    return _default_shared_trace_segment_colors_for_style(_trace_color_style())


def resolve_render_view_indices(render_views, num_img):
    if isinstance(render_views, str):
        names = [x.strip() for x in render_views.split(",") if x.strip()]
    elif render_views is None:
        names = []
    else:
        names = [str(x).strip() for x in render_views if str(x).strip()]

    if num_img == 3:
        if not names:
            names = list(_DEFAULT_VIEW_NAMES)
        mapping = {name: idx for idx, name in enumerate(_DEFAULT_VIEW_NAMES)}
        indices = [mapping[name] for name in names if name in mapping]
    else:
        if not names:
            indices = list(range(num_img))
        else:
            indices = []
            for name in names:
                if name.isdigit():
                    idx = int(name)
                    if 0 <= idx < num_img:
                        indices.append(idx)

    indices = _dedupe_preserve_order(indices)
    if not indices:
        indices = list(range(num_img))
    return indices


def _sample_prob(prob, device):
    if prob >= 1.0:
        return True
    if prob <= 0.0:
        return False
    return bool(torch.rand((), device=device).item() < prob)


def _trace_point_mode():
    return os.environ.get(
        "BRIDGEVLA_EE_TRACE_POINT_MODE",
        "ee",
    ).strip().lower()


def _use_ee_two_joint_trace():
    return _trace_point_mode() in {
        "ee_two_joints",
        "ee-two-joints",
        "ee_2joints",
        "ee-2joints",
        "ee2j",
        "ee+2joints",
        "two_joints",
    }


def _use_joint_augmented_trace():
    return _trace_point_mode() not in {
        "ee",
        "ee_only",
        "ee-only",
        "tip",
        "gripper",
    }


def _trace_joint_indices_from_point_mode():
    if _use_ee_two_joint_trace():
        return (6, 4)
    return _TRACE_JOINT_ONLY_INDICES


def _trace_color_palette():
    if _use_joint_augmented_trace():
        return _TRACE_JOINT_COLORS
    return _shared_trace_segment_colors()


def _trace_color_count_from_point_mode():
    if _use_ee_two_joint_trace():
        return len(_shared_trace_segment_colors())
    return len(_trace_color_palette())


def _shared_trace_color_capacity():
    return max(
        1,
        min(
            _retained_closed_trace_segments(),
            len(_shared_trace_segment_colors()),
        ),
    )


def _assign_segment_color_slots_in_order(num_segments, capacity):
    num_segments = max(0, int(num_segments))
    capacity = max(1, int(capacity))
    active_slots = []
    assigned_slots = []
    for _ in range(num_segments):
        if len(active_slots) < capacity:
            color_slot = len(active_slots)
        else:
            color_slot = active_slots.pop(0)
        assigned_slots.append(int(color_slot))
        active_slots.append(int(color_slot))
    return assigned_slots


def _fixed_trace_color_order_enabled():
    return os.environ.get(
        "BRIDGEVLA_EE_TRACE_FIXED_COLOR_ORDER",
        os.environ.get("BRIDGEVLA_EVAL_EE_TRACE_FIXED_COLOR_ORDER", "0"),
    ).strip().lower() in {"1", "true", "yes", "on"}


def _trace_color_style():
    return os.environ.get(
        "BRIDGEVLA_EE_TRACE_COLOR_STYLE",
        "rgb",
    ).strip().lower()


def _use_outlined_white_trace():
    return _trace_color_style() in {
        "outline_white",
        "outlined_white",
        "white_outline",
        "black_white",
        "bw",
    }


def _use_single_blue_trace():
    return _trace_color_style() in {
        "blue",
        "single_blue",
        "blue_only",
        "solid_blue",
    }


def _ignore_gripper_close_for_trace():
    """Render one continuous EE history instead of closed-gripper segments."""
    return os.environ.get(
        "BRIDGEVLA_EE_TRACE_IGNORE_GRIPPER_CLOSE", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}


def _trace_slot_coexist_enabled():
    """Keep the evicted slot visible until the replacement segment opens."""
    raw = os.environ.get("BRIDGEVLA_EE_TRACE_SLOT_COEXIST", "0")
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _tensor_rgb_to_pil(rgb_tensor):
    rgb = rgb_tensor.detach().cpu().clamp(0, 1)
    rgb = (rgb.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _pil_to_tensor_rgb(image, device, dtype):
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).to(device=device, dtype=dtype)


def _filter_projected_points(projected_points, image_size, min_motion):
    coords = []
    prev = None
    for xy in projected_points.detach().cpu().tolist():
        x, y = float(xy[0]), float(xy[1])
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        if not (0.0 <= x <= image_size - 1 and 0.0 <= y <= image_size - 1):
            continue
        pt = (x, y)
        if prev is None:
            coords.append(pt)
            prev = pt
            continue
        if math.dist(prev, pt) >= min_motion:
            coords.append(pt)
            prev = pt
    return coords


def _filter_projected_points_with_distance(
    projected_points,
    point_distances,
    image_size,
    min_motion,
):
    coords = []
    distances = []
    prev = None
    point_distances = np.asarray(point_distances, dtype=np.float32).reshape(-1)
    for idx, xy in enumerate(projected_points.detach().cpu().tolist()):
        x, y = float(xy[0]), float(xy[1])
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        if not (0.0 <= x <= image_size - 1 and 0.0 <= y <= image_size - 1):
            continue
        pt = (x, y)
        if prev is not None and math.dist(prev, pt) < min_motion:
            continue
        coords.append(pt)
        distances.append(float(point_distances[min(idx, len(point_distances) - 1)]))
        prev = pt
    return coords, distances


def _trace_polyline_length(coords):
    if len(coords) < 2:
        return 0.0
    return float(sum(math.dist(start, end) for start, end in zip(coords[:-1], coords[1:])))


def _assign_eval_visible_trace_slot(
    segment,
    assigned_slot_queue,
    capacity,
    segments_for_slots=None,
):
    if segment is None:
        return None
    if assigned_slot_queue is None:
        assigned_slot_queue = []
    color_slot = segment.get("color_slot", None)
    if color_slot is not None:
        color_slot = int(color_slot)
        if capacity <= 0:
            return color_slot
        if 0 <= color_slot < capacity:
            if color_slot not in assigned_slot_queue:
                assigned_slot_queue.append(color_slot)
            return color_slot

    if capacity <= 0:
        color_slot = 0
    elif len(assigned_slot_queue) < capacity:
        color_slot = next(
            slot for slot in range(capacity) if slot not in assigned_slot_queue
        )
    else:
        # Let a newly closed segment overlap its pending evictee. Both traces
        # deliberately share the oldest color until the new one opens.
        if _trace_slot_coexist_enabled():
            color_slot = int(assigned_slot_queue[0])
            evictee = None
            if segments_for_slots is not None:
                for other_segment in segments_for_slots:
                    if (
                        other_segment is not None
                        and other_segment is not segment
                        and other_segment.get("color_slot", None) == color_slot
                        and not other_segment.get("evicted", False)
                    ):
                        evictee = other_segment
                        break
            if evictee is not None:
                segment["pending_slot_evictee"] = evictee
                segment["color_slot"] = int(color_slot)
                return int(color_slot)
        color_slot = int(assigned_slot_queue.pop(0))
    if segments_for_slots is not None:
        for other_segment in segments_for_slots:
            if other_segment is None or other_segment is segment:
                continue
            if other_segment.get("color_slot", None) == color_slot:
                other_segment["color_slot"] = None
                other_segment["evicted"] = True
    segment["color_slot"] = int(color_slot)
    assigned_slot_queue.append(int(color_slot))
    return int(color_slot)


def _sync_eval_trace_slot_queue(segments, assigned_slot_queue, capacity):
    if assigned_slot_queue is None:
        return
    capacity = max(0, int(capacity))
    valid_slots = []
    for segment in segments or []:
        if segment is None:
            continue
        color_slot = segment.get("color_slot", None)
        if color_slot is None:
            continue
        color_slot = int(color_slot)
        if capacity > 0 and not (0 <= color_slot < capacity):
            segment["color_slot"] = None
            continue
        if color_slot not in valid_slots:
            valid_slots.append(color_slot)
        elif not _trace_slot_coexist_enabled():
            segment["color_slot"] = None
    assigned_slot_queue[:] = [
        int(slot) for slot in assigned_slot_queue if int(slot) in valid_slots
    ]
    for slot in valid_slots:
        if slot not in assigned_slot_queue:
            assigned_slot_queue.append(int(slot))


def _polyline_segment_lengths(points):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim == 0 or len(points) < 2:
        return np.zeros((0,), dtype=np.float32)
    deltas = points[1:] - points[:-1]
    deltas = deltas.reshape(deltas.shape[0], -1)
    return np.linalg.norm(deltas, axis=1).astype(np.float32)


def _polyline_distances_to_end(points):
    points = np.asarray(points, dtype=np.float32)
    distances = np.zeros((len(points),), dtype=np.float32)
    segment_lengths = _polyline_segment_lengths(points)
    running = 0.0
    for idx in range(len(segment_lengths) - 1, -1, -1):
        running += float(segment_lengths[idx])
        distances[idx] = running
    return distances


def _crop_polyline_by_max_length(points, max_length):
    points = np.asarray(points, dtype=np.float32)
    if len(points) == 0 or max_length <= 0.0:
        return points
    if len(points) == 1:
        return points

    segment_lengths = _polyline_segment_lengths(points)
    total_length = float(np.sum(segment_lengths))
    if total_length <= max_length:
        return points

    remaining = float(max_length)
    kept_points = [points[-1]]
    for seg_idx in range(len(segment_lengths) - 1, -1, -1):
        seg_len = float(segment_lengths[seg_idx])
        start = points[seg_idx]
        end = points[seg_idx + 1]
        if seg_len <= 1e-8:
            continue
        if remaining < seg_len:
            start_t = 1.0 - (remaining / seg_len)
            new_start = start + (end - start) * start_t
            kept_points.append(new_start.astype(np.float32))
            break
        kept_points.append(start)
        remaining -= seg_len
        if remaining <= 1e-8:
            break

    kept_points.reverse()
    return np.stack(kept_points, axis=0).astype(np.float32)


def _crop_aligned_trace_history_by_max_length(points, max_length, ref_trace_idx=-1):
    if points is None or max_length <= 0.0 or len(points) == 0:
        return points

    if torch.is_tensor(points):
        if points.dim() == 2:
            cropped = _crop_polyline_by_max_length(
                points.detach().cpu().numpy(),
                max_length,
            )
            return torch.as_tensor(
                cropped,
                device=points.device,
                dtype=points.dtype,
            )
        if points.dim() != 3 or points.shape[0] <= 1 or points.shape[1] <= 0:
            return points
        ref_points = points[:, ref_trace_idx, :]
        segment_lengths = torch.linalg.norm(
            ref_points[1:] - ref_points[:-1],
            dim=-1,
        )
        total_length = float(segment_lengths.sum().item())
        if total_length <= max_length:
            return points

        remaining = float(max_length)
        cut_seg_idx = None
        interp_t = 0.0
        for seg_idx in range(len(segment_lengths) - 1, -1, -1):
            seg_len = float(segment_lengths[seg_idx].item())
            if seg_len <= 1e-8:
                continue
            if remaining < seg_len:
                cut_seg_idx = seg_idx
                interp_t = 1.0 - (remaining / seg_len)
                break
            remaining -= seg_len
            if remaining <= 1e-8:
                cut_seg_idx = seg_idx
                interp_t = 0.0
                break
        if cut_seg_idx is None:
            return points
        if interp_t <= 1e-8:
            return points[cut_seg_idx:]
        new_start = points[cut_seg_idx] + (
            points[cut_seg_idx + 1] - points[cut_seg_idx]
        ) * interp_t
        return torch.cat(
            [new_start.unsqueeze(0), points[cut_seg_idx + 1 :]],
            dim=0,
        )

    points = np.asarray(points, dtype=np.float32)
    if points.ndim == 2:
        return _crop_polyline_by_max_length(points, max_length)
    if points.ndim != 3 or points.shape[0] <= 1 or points.shape[1] <= 0:
        return points

    ref_points = points[:, ref_trace_idx, :]
    segment_lengths = _polyline_segment_lengths(ref_points)
    total_length = float(np.sum(segment_lengths))
    if total_length <= max_length:
        return points

    remaining = float(max_length)
    cut_seg_idx = None
    interp_t = 0.0
    for seg_idx in range(len(segment_lengths) - 1, -1, -1):
        seg_len = float(segment_lengths[seg_idx])
        if seg_len <= 1e-8:
            continue
        if remaining < seg_len:
            cut_seg_idx = seg_idx
            interp_t = 1.0 - (remaining / seg_len)
            break
        remaining -= seg_len
        if remaining <= 1e-8:
            cut_seg_idx = seg_idx
            interp_t = 0.0
            break
    if cut_seg_idx is None:
        return points
    if interp_t <= 1e-8:
        return points[cut_seg_idx:]
    new_start = points[cut_seg_idx] + (
        points[cut_seg_idx + 1] - points[cut_seg_idx]
    ) * interp_t
    return np.concatenate(
        [new_start[None].astype(np.float32), points[cut_seg_idx + 1 :]],
        axis=0,
    )


def _distance_to_alpha(distance, max_distance, min_alpha255, max_alpha255):
    if max_distance <= 1e-6:
        return max_alpha255
    t = 1.0 - min(1.0, max(0.0, float(distance) / float(max_distance)))
    return int(round(min_alpha255 + t * (max_alpha255 - min_alpha255)))


def _gripper_is_open(value):
    try:
        if torch.is_tensor(value):
            arr = value.detach().cpu().numpy()
        else:
            arr = np.asarray(value)
        scalar = float(arr.reshape(-1)[-1])
    except Exception:
        return True
    if not np.isfinite(scalar):
        return True
    raw_threshold = os.environ.get("BRIDGEVLA_EE_TRACE_FULL_OPEN_THRESHOLD", "")
    try:
        threshold = float(raw_threshold) if raw_threshold != "" else _DEFAULT_FULL_OPEN_GRIPPER_THRESHOLD
    except ValueError:
        threshold = _DEFAULT_FULL_OPEN_GRIPPER_THRESHOLD
    threshold = max(0.0, min(1.0, threshold))
    return scalar >= threshold


def _stale_trace_gap_keyframes():
    raw = os.environ.get("BRIDGEVLA_EE_TRACE_STALE_GAP_KEYFRAMES", "").strip()
    if raw == "":
        return 5
    try:
        return max(0, int(raw))
    except ValueError:
        return 5


def _stale_trace_world_update_eps():
    raw = os.environ.get("BRIDGEVLA_EE_TRACE_STALE_WORLD_UPDATE_EPS", "").strip()
    if raw == "":
        return 1e-4
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 1e-4


def _split_trace_on_stationary_enabled():
    raw = os.environ.get("BRIDGEVLA_EE_TRACE_SPLIT_ON_STATIONARY", "1")
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _trace_points_are_unchanged(points_seq, previous_idx, current_idx, trace_idx=None):
    if points_seq is None:
        return False
    if torch.is_tensor(points_seq):
        points_seq = points_seq.detach().cpu().numpy()
    points_seq = np.asarray(points_seq, dtype=np.float32)
    if points_seq.ndim == 2:
        points_seq = points_seq[:, None, :]
    if points_seq.ndim != 3 or points_seq.shape[-1] < 3:
        return False

    previous_idx = int(previous_idx)
    current_idx = int(current_idx)
    if (
        previous_idx < 0
        or current_idx < 0
        or previous_idx >= points_seq.shape[0]
        or current_idx >= points_seq.shape[0]
    ):
        return False

    if trace_idx is None:
        previous = points_seq[previous_idx, :, :3]
        current = points_seq[current_idx, :, :3]
    else:
        trace_idx = int(trace_idx)
        if trace_idx < 0 or trace_idx >= points_seq.shape[1]:
            return False
        previous = points_seq[previous_idx, trace_idx : trace_idx + 1, :3]
        current = points_seq[current_idx, trace_idx : trace_idx + 1, :3]

    if previous.shape != current.shape or previous.size == 0:
        return False
    if not np.isfinite(previous).all() or not np.isfinite(current).all():
        return False
    distances = np.linalg.norm(current - previous, axis=-1)
    return bool(np.all(distances <= _stale_trace_world_update_eps()))


def _trace_values_are_unchanged(previous, current):
    if previous is None or current is None:
        return False
    previous = np.asarray(previous, dtype=np.float32)
    current = np.asarray(current, dtype=np.float32)
    if previous.ndim == 1:
        previous = previous[None, :]
    if current.ndim == 1:
        current = current[None, :]
    if previous.shape != current.shape or previous.ndim != 2 or previous.shape[-1] < 3:
        return False
    if not np.isfinite(previous[:, :3]).all() or not np.isfinite(current[:, :3]).all():
        return False
    distances = np.linalg.norm(current[:, :3] - previous[:, :3], axis=-1)
    return bool(np.all(distances <= _stale_trace_world_update_eps()))


def _split_trace_range_on_stationary_updates(
    points_seq,
    start_idx,
    end_idx,
    trace_idx=None,
):
    """Split one closed interval when motion stops, even if the gripper stays closed.

    The repeated pose is kept as the terminal point of the completed segment. A
    later changed pose starts the next segment, which lets slot coexist retain
    the completed trace while the new trace is being established.
    """
    start_idx = int(start_idx)
    end_idx = int(end_idx)
    if (
        not _split_trace_on_stationary_enabled()
        or points_seq is None
        or end_idx <= start_idx
    ):
        return [(start_idx, end_idx)]

    ranges = []
    current_start = start_idx
    waiting_for_motion = False
    for idx in range(start_idx + 1, end_idx + 1):
        unchanged = _trace_points_are_unchanged(
            points_seq,
            previous_idx=idx - 1,
            current_idx=idx,
            trace_idx=trace_idx,
        )
        if unchanged:
            if not waiting_for_motion:
                ranges.append((current_start, idx))
                waiting_for_motion = True
            continue

        if waiting_for_motion:
            current_start = idx
            waiting_for_motion = False

    if not waiting_for_motion and current_start <= end_idx:
        ranges.append((current_start, end_idx))
    return ranges or [(start_idx, end_idx)]


def _split_trace_range_on_stale_updates(points_seq, trace_idx, start_idx, end_idx):
    trace_idx = int(trace_idx)
    start_idx = int(start_idx)
    end_idx = int(end_idx)
    stationary_ranges = _split_trace_range_on_stationary_updates(
        points_seq,
        start_idx=start_idx,
        end_idx=end_idx,
        trace_idx=trace_idx,
    )
    gap_limit = _stale_trace_gap_keyframes()
    if gap_limit <= 0:
        return stationary_ranges

    points_seq = np.asarray(points_seq, dtype=np.float32)
    ranges = []
    for range_start, range_end in stationary_ranges:
        if range_end <= range_start:
            ranges.append((int(range_start), int(range_end)))
            continue

        current_start = int(range_start)
        last_update_idx = int(range_start)
        last_update_point = points_seq[range_start, trace_idx, :3].astype(np.float32)
        for idx in range(range_start + 1, range_end + 1):
            point = points_seq[idx, trace_idx, :3].astype(np.float32)
            if float(np.linalg.norm(point - last_update_point)) <= _stale_trace_world_update_eps():
                continue
            if idx - last_update_idx > gap_limit:
                if last_update_idx >= current_start:
                    ranges.append((int(current_start), int(last_update_idx)))
                current_start = int(idx)
            last_update_idx = int(idx)
            last_update_point = point

        if last_update_idx >= current_start:
            ranges.append((int(current_start), int(last_update_idx)))
    return ranges or [(int(start_idx), int(end_idx))]


def _normalize_gripper_open_sequence(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if arr.size == 0:
        return None
    return arr.astype(np.float32).reshape(-1)


def _normalize_gripper_open_sequence_per_trace(value, expected_num_traces=None):
    if value is None:
        return None
    if torch.is_tensor(value):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if arr.size == 0:
        return None
    arr = arr.astype(np.float32)
    if arr.ndim == 1:
        return [arr.reshape(-1)]
    if arr.ndim != 2:
        return None

    if expected_num_traces is not None:
        expected_num_traces = int(expected_num_traces)
        if arr.shape[1] == expected_num_traces:
            return [arr[:, idx].reshape(-1) for idx in range(expected_num_traces)]
        if arr.shape[0] == expected_num_traces:
            return [arr[idx].reshape(-1) for idx in range(expected_num_traces)]

    if arr.shape[1] <= arr.shape[0]:
        return [arr[:, idx].reshape(-1) for idx in range(arr.shape[1])]
    return [arr[idx].reshape(-1) for idx in range(arr.shape[0])]


def _disabled_trace_arm_indices(num_traces):
    """Return explicit trace axes disabled by the runtime configuration.

    RMBench explicit TCP sequences use axis order ``[left_gripper,
    right_gripper]``.  This only filters trace inputs; action targets remain
    two-arm targets.
    """
    num_traces = max(0, int(num_traces))
    raw_value = os.environ.get("BRIDGEVLA_EE_TRACE_DISABLED_ARM", "")
    tokens = {
        token.strip().lower()
        for token in str(raw_value).replace(";", ",").split(",")
        if token.strip()
    }
    if not tokens or tokens & {"0", "none", "off", "false", "no"}:
        return set()

    disabled = set()
    for token in tokens:
        if token in {"left", "left_arm", "robot_left", "robot-left"}:
            disabled.add(0)
        elif token in {"right", "right_arm", "robot_right", "robot-right"}:
            disabled.add(1)
        elif token in {"both", "all", "both_arms", "all_arms"}:
            disabled.update(range(num_traces))
    return {idx for idx in disabled if 0 <= idx < num_traces}


def _filter_trace_points_by_disabled_arms(points, num_traces=None):
    if points is None:
        return points
    arr = np.asarray(points)
    if arr.ndim == 2 and arr.shape[-1] >= 3:
        trace_count = int(arr.shape[0])
        disabled = _disabled_trace_arm_indices(
            trace_count if num_traces is None else num_traces
        )
        if not disabled:
            return arr
        keep = [idx for idx in range(trace_count) if idx not in disabled]
        return arr[keep]
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        trace_count = int(arr.shape[1])
        disabled = _disabled_trace_arm_indices(
            trace_count if num_traces is None else num_traces
        )
        if not disabled:
            return arr
        keep = [idx for idx in range(trace_count) if idx not in disabled]
        return arr[:, keep, :]
    return arr


def _filter_trace_gripper_open_by_disabled_arms(value, num_traces):
    if value is None:
        return value
    if torch.is_tensor(value):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if arr.size == 0:
        return arr
    num_traces = int(num_traces)
    disabled = _disabled_trace_arm_indices(num_traces)
    if not disabled:
        return arr
    keep = [idx for idx in range(num_traces) if idx not in disabled]
    if arr.ndim == 1 and arr.shape[0] == num_traces:
        return arr[keep]
    if arr.ndim >= 2 and arr.shape[-1] == num_traces:
        return np.take(arr, keep, axis=-1)
    if arr.ndim >= 2 and arr.shape[-2] == num_traces:
        return np.take(arr, keep, axis=-2)
    return arr


def _extract_batch_sequence(value, batch_idx):
    if value is None:
        return None
    if torch.is_tensor(value):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if arr.size == 0:
        return None
    if arr.ndim == 1:
        return arr.astype(np.float32)
    if batch_idx >= arr.shape[0]:
        return None
    return np.asarray(arr[batch_idx], dtype=np.float32)


def _closed_trace_range(gripper_open_seq, sample_frame):
    seq = _normalize_gripper_open_sequence(gripper_open_seq)
    if seq is None or len(seq) == 0:
        return None
    end_idx = int(max(0, min(int(sample_frame), len(seq) - 1)))
    if _gripper_is_open(seq[end_idx]):
        return None
    start_idx = end_idx
    while start_idx > 0 and not _gripper_is_open(seq[start_idx - 1]):
        start_idx -= 1
    return start_idx, end_idx


def _retained_closed_trace_segments():
    raw = os.environ.get("BRIDGEVLA_EE_TRACE_RETAIN_CLOSED_SEGMENTS", "")
    if raw == "":
        return _DEFAULT_RETAIN_CLOSED_TRACE_SEGMENTS
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_RETAIN_CLOSED_TRACE_SEGMENTS


def _closed_segment_alpha_schedule(num_segments, default_alpha):
    raw = os.environ.get("BRIDGEVLA_EE_TRACE_CLOSED_SEGMENT_ALPHAS", "").strip()
    if raw:
        newest_first = []
        for item in raw.replace(";", ",").split(","):
            item = item.strip()
            if not item:
                continue
            try:
                newest_first.append(max(0.0, min(1.0, float(item))))
            except ValueError:
                continue
    else:
        newest_first = list(_DEFAULT_CLOSED_SEGMENT_ALPHAS_NEWEST_FIRST)
    if not newest_first:
        newest_first = [float(default_alpha)]

    while len(newest_first) < int(num_segments):
        newest_first.append(newest_first[-1])
    newest_first = newest_first[: int(num_segments)]
    return list(reversed(newest_first))


def _subsample_history_segment(
    start_idx,
    end_idx,
    history_stride,
    window_size,
    apply_window=True,
):
    start_idx = int(start_idx)
    end_idx = int(end_idx)
    history_stride = max(1, int(history_stride))
    if end_idx < start_idx:
        return []

    indices = list(range(start_idx, end_idx + 1, history_stride))
    if not indices or indices[-1] != end_idx:
        indices.append(end_idx)
    if apply_window and int(window_size) > 0 and len(indices) > int(window_size):
        indices = indices[-int(window_size) :]
    return indices


def _closed_segment_ranges(gripper_open_seq, sample_frame, trace_points_seq=None):
    seq = _normalize_gripper_open_sequence(gripper_open_seq)
    if seq is None or len(seq) == 0:
        return []

    sample_frame = int(max(0, min(int(sample_frame), len(seq) - 1)))
    segments = []
    seg_start = None
    for idx in range(sample_frame + 1):
        is_open = _gripper_is_open(seq[idx])
        if not is_open and seg_start is None:
            seg_start = idx
        elif is_open and seg_start is not None:
            seg_end = idx - 1
            if seg_end >= seg_start:
                segments.append((seg_start, seg_end))
            seg_start = None
    if seg_start is not None and seg_start <= sample_frame:
        segments.append((seg_start, sample_frame))
    if trace_points_seq is None:
        return segments

    split_segments = []
    for start_idx, end_idx in segments:
        split_segments.extend(
            _split_trace_range_on_stationary_updates(
                trace_points_seq,
                start_idx=start_idx,
                end_idx=end_idx,
            )
        )
    return split_segments


def _history_index_segments(
    sample_frame,
    history_stride,
    window_size,
    gripper_open_seq=None,
    trace_points_seq=None,
    return_segment_ids=False,
):
    sample_frame = int(sample_frame)
    history_stride = max(1, int(history_stride))
    window_size = int(window_size)

    if _ignore_gripper_close_for_trace():
        indices = _subsample_history_segment(0, sample_frame, history_stride, window_size)
        if return_segment_ids:
            return [(0, indices)] if indices else None
        return [indices] if indices else None

    normalized_seq = _normalize_gripper_open_sequence(gripper_open_seq)
    closed_ranges = _closed_segment_ranges(
        normalized_seq,
        sample_frame,
        trace_points_seq=trace_points_seq,
    )
    if closed_ranges:
        max_segments = _retained_closed_trace_segments()
        # While the newest closed segment is still active, retain its pending
        # evictee too. The following open frame returns to normal capacity.
        visible_count = max_segments
        if (
            _trace_slot_coexist_enabled()
            and
            len(closed_ranges) > max_segments
            and int(closed_ranges[-1][1]) == sample_frame
        ):
            visible_count += 1
        closed_ranges_with_ids = list(enumerate(closed_ranges))[-visible_count:]
        segments = []
        for segment_id, (start, end) in closed_ranges_with_ids:
            segment = _subsample_history_segment(
                start,
                end,
                history_stride,
                window_size,
                apply_window=False,
            )
            if not segment:
                continue
            segments.append((segment_id, segment) if return_segment_ids else segment)
        return segments or None
    if normalized_seq is not None and len(normalized_seq) > 0:
        return None

    indices = _subsample_history_segment(0, sample_frame, history_stride, window_size)
    if return_segment_ids:
        return [(0, indices)] if indices else None
    return [indices] if indices else None


def _history_indices(sample_frame, history_stride, window_size, gripper_open_seq=None):
    segments = _history_index_segments(
        sample_frame=sample_frame,
        history_stride=history_stride,
        window_size=window_size,
        gripper_open_seq=gripper_open_seq,
    )
    if not segments:
        return None
    return [idx for segment in segments for idx in segment]


def _extract_eval_gripper_open(observation):
    if not isinstance(observation, dict):
        return None

    direct_value = observation.get("ee_trace_gripper_open", None)
    per_trace = _normalize_gripper_open_sequence_per_trace(direct_value)
    if per_trace is not None:
        return all(_gripper_is_open(seq[-1]) for seq in per_trace if len(seq) > 0)

    candidates = []
    for key in ("left_current_gripper_pose", "right_current_gripper_pose"):
        pose = _flatten_last_vector(observation.get(key, None))
        if pose is None or pose.shape[0] < 8:
            candidates = []
            break
        candidates.append(np.float32(pose[7]))
    if candidates:
        return all(_gripper_is_open(value) for value in candidates)

    gripper = _flatten_last_vector(observation.get("gripper", None))
    if gripper is not None and gripper.shape[0] >= 8:
        return _gripper_is_open(gripper[7])

    gripper_pose = _flatten_last_vector(observation.get("gripper_pose", None))
    if gripper_pose is not None and gripper_pose.shape[0] >= 8:
        return _gripper_is_open(gripper_pose[7])

    low_dim_state = _flatten_last_vector(observation.get("low_dim_state", None))
    if low_dim_state is None:
        return None
    if low_dim_state.shape[0] >= 29:
        return _gripper_is_open(low_dim_state[21])
    if low_dim_state.shape[0] >= 8:
        return _gripper_is_open(low_dim_state[7])
    return _gripper_is_open(low_dim_state[0])


def _extract_eval_trace_gripper_open(observation, expected_num_traces=None):
    if not isinstance(observation, dict):
        return None

    direct_value = observation.get("ee_trace_gripper_open", None)
    per_trace = _normalize_gripper_open_sequence_per_trace(
        direct_value,
        expected_num_traces=expected_num_traces,
    )
    if per_trace is not None:
        return np.asarray([seq[-1] for seq in per_trace], dtype=np.float32)

    candidates = []
    for key in ("left_current_gripper_pose", "right_current_gripper_pose"):
        pose = _flatten_last_vector(observation.get(key, None))
        if pose is None or pose.shape[0] < 8:
            candidates = []
            break
        candidates.append(np.float32(pose[7]))
    if candidates:
        return np.asarray(candidates, dtype=np.float32)
    return None


def _sample_trace_color_order(device):
    if _fixed_trace_color_order_enabled():
        return tuple(range(_trace_color_count_from_point_mode()))
    perm = torch.randperm(_trace_color_count_from_point_mode(), device=device).tolist()
    return tuple(int(idx) for idx in perm)


def _trace_outline_linewidth(linewidth):
    linewidth = max(1, int(linewidth))
    return max(linewidth + 4, int(round(linewidth * 2.25)))


def _draw_trace_line(draw, start, end, color, linewidth, alpha255):
    alpha255 = max(0, min(255, int(alpha255)))
    if _use_outlined_white_trace():
        draw.line(
            [start, end],
            fill=_TRACE_OUTLINE_COLOR + (alpha255,),
            width=_trace_outline_linewidth(linewidth),
        )
        draw.line(
            [start, end],
            fill=_TRACE_OUTLINE_INNER_COLOR + (alpha255,),
            width=max(1, int(linewidth)),
        )
        return
    draw.line([start, end], fill=tuple(color) + (alpha255,), width=linewidth)


def _draw_distance_alpha_line(draw, start, end, start_distance, end_distance, max_distance, color, linewidth, min_alpha255, max_alpha255):
    dx = float(end[0]) - float(start[0])
    dy = float(end[1]) - float(start[1])
    length = math.hypot(dx, dy)
    steps = max(1, int(math.ceil(length)))
    prev = (float(start[0]), float(start[1]))
    for step_idx in range(steps):
        t0 = step_idx / steps
        t1 = (step_idx + 1) / steps
        curr = (float(start[0]) + dx * t1, float(start[1]) + dy * t1)
        distance = float(start_distance) + (float(end_distance) - float(start_distance)) * ((t0 + t1) * 0.5)
        alpha255 = _distance_to_alpha(
            distance,
            max_distance,
            min_alpha255,
            max_alpha255,
        )
        _draw_trace_line(draw, prev, curr, color, linewidth, alpha255)
        prev = curr


def _draw_trace_arrow(draw, end, left, right, color, alpha255):
    alpha255 = max(0, min(255, int(alpha255)))
    if _use_outlined_white_trace():
        outline = _TRACE_OUTLINE_COLOR + (alpha255,)
        inner = _TRACE_OUTLINE_INNER_COLOR + (alpha255,)
        cx = (float(end[0]) + float(left[0]) + float(right[0])) / 3.0
        cy = (float(end[1]) + float(left[1]) + float(right[1])) / 3.0

        def scale_point(point, scale):
            return (
                cx + (float(point[0]) - cx) * scale,
                cy + (float(point[1]) - cy) * scale,
            )

        draw.polygon(
            [
                scale_point(end, 1.28),
                scale_point(left, 1.28),
                scale_point(right, 1.28),
            ],
            fill=outline,
        )
        draw.polygon([end, left, right], fill=inner)
        return
    draw.polygon([end, left, right], fill=tuple(color) + (alpha255,))


def _draw_arrow_trace(
    image,
    coords,
    alpha,
    linewidth,
    arrow_length,
    arrow_angle,
    color=(255, 0, 0),
    point_distances=None,
    alpha_decay=False,
):
    if len(coords) < 2:
        return image

    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    max_alpha255 = max(0, min(255, int(round(float(alpha) * 255.0))))
    for start, end in zip(coords[:-1], coords[1:]):
        _draw_trace_line(draw, start, end, color, linewidth, max_alpha255)

    if arrow_length > 0:
        end = coords[-1]
        prev = coords[-2]
        dx = end[0] - prev[0]
        dy = end[1] - prev[1]
        if dx == 0.0 and dy == 0.0:
            return image

        theta = math.atan2(dy, dx)
        half_angle = math.radians(arrow_angle)
        left = (
            end[0] - arrow_length * math.cos(theta - half_angle),
            end[1] - arrow_length * math.sin(theta - half_angle),
        )
        right = (
            end[0] - arrow_length * math.cos(theta + half_angle),
            end[1] - arrow_length * math.sin(theta + half_angle),
        )
        _draw_trace_arrow(draw, end, left, right, color, max_alpha255)
    return Image.alpha_composite(base, overlay).convert("RGB")


def _sample_trace_pixel_jitter(device, min_px, max_px):
    min_px = max(0.0, float(min_px))
    max_px = max(0.0, float(max_px))
    if max_px <= 0.0:
        return None
    if max_px < min_px:
        min_px, max_px = max_px, min_px
    radius = min_px
    if max_px > min_px:
        radius = min_px + (max_px - min_px) * float(
            torch.rand((), device=device).item()
        )
    angle = float(torch.rand((), device=device).item()) * (2.0 * math.pi)
    return radius * math.cos(angle), radius * math.sin(angle)


def _offset_polyline(coords, dx, dy):
    if not coords:
        return coords
    return [(float(x) + dx, float(y) + dy) for x, y in coords]


def _rot_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ],
        dtype=np.float32,
    )


def _rot_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float32,
    )


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _transform_from_xyz_rpy(xyz, rpy):
    tx = np.eye(4, dtype=np.float32)
    rot = _rot_z(rpy[2]) @ _rot_y(rpy[1]) @ _rot_x(rpy[0])
    tx[:3, :3] = rot
    tx[:3, 3] = np.asarray(xyz, dtype=np.float32)
    return tx


def _transform_from_quat_xyzw(quat_xyzw):
    quat_xyzw = np.asarray(quat_xyzw, dtype=np.float32).reshape(4)
    norm = np.linalg.norm(quat_xyzw)
    if norm < 1e-8:
        return np.eye(3, dtype=np.float32)
    x, y, z, w = quat_xyzw / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _pose_to_matrix(pose_xyzw):
    pose_xyzw = np.asarray(pose_xyzw, dtype=np.float32).reshape(-1)
    tf = np.eye(4, dtype=np.float32)
    tf[:3, :3] = _transform_from_quat_xyzw(pose_xyzw[3:7])
    tf[:3, 3] = pose_xyzw[:3]
    return tf


def _transform_about_z(theta):
    tf = np.eye(4, dtype=np.float32)
    tf[:3, :3] = _rot_z(float(theta))
    return tf


def _panda_joint_positions_in_tip_frame(joint_positions):
    joint_positions = np.asarray(joint_positions, dtype=np.float32).reshape(-1)
    if joint_positions.shape[0] < 7:
        return None
    if not _use_joint_augmented_trace():
        return np.zeros((1, 3), dtype=np.float32)

    link_indices = _trace_joint_indices_from_point_mode()
    base_tf = np.eye(4, dtype=np.float32)
    link_tfs = {}
    for joint_idx, (xyz, rpy) in enumerate(_PANDA_JOINT_ORIGINS, start=1):
        base_tf = base_tf @ _transform_from_xyz_rpy(xyz, rpy)
        base_tf = base_tf @ _transform_about_z(joint_positions[joint_idx - 1])
        if joint_idx in link_indices:
            link_tfs[joint_idx] = base_tf.copy()

    tip_tf = base_tf.copy()
    for xyz, rpy in _PANDA_TIP_FIXED_TRANSFORMS:
        tip_tf = tip_tf @ _transform_from_xyz_rpy(xyz, rpy)
    tip_tf_inv = np.linalg.inv(tip_tf).astype(np.float32)

    trace_points = []
    for link_idx in link_indices:
        link_tf = link_tfs.get(link_idx, None)
        if link_tf is None:
            return None
        link_origin_h = np.concatenate(
            [link_tf[:3, 3].astype(np.float32), np.ones((1,), dtype=np.float32)],
            axis=0,
        )
        tip_point = tip_tf_inv @ link_origin_h
        trace_points.append(tip_point[:3].astype(np.float32))
    trace_points.append(np.zeros((3,), dtype=np.float32))
    return np.stack(trace_points, axis=0).astype(np.float32)


def _joint_positions_to_world_trace_points(joint_positions, gripper_matrix):
    tip_points = _panda_joint_positions_in_tip_frame(joint_positions)
    if tip_points is None:
        return None
    world_tip = np.asarray(gripper_matrix, dtype=np.float32).reshape(4, 4)
    tip_points_h = np.concatenate(
        [tip_points, np.ones((tip_points.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    world_points = (world_tip @ tip_points_h.T).T[:, :3]
    return world_points.astype(np.float32)


def _trace_pose_keys_from_point_mode():
    if _use_ee_two_joint_trace():
        return (
            "Panda_link6_visual_pose",
            "Panda_link4_visual_pose",
            "Panda_gripper_visual_pose",
        )
    if _use_joint_augmented_trace():
        return _TRACE_POSE_VISUAL_KEYS
    return _TRACE_EE_VISUAL_KEYS


def _pose_info_lookup(pose_info, key):
    if not isinstance(pose_info, dict):
        return None
    value = pose_info.get(key, None)
    if value is not None:
        return value
    if key.endswith("_visual_pose"):
        return pose_info.get(key.replace("_visual_pose", "_respondable_pose"), None)
    return None


def _pose_sequence_to_numpy(value, batch_idx=None):
    if value is None:
        return None
    if torch.is_tensor(value):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if arr.size == 0 or arr.shape[-1] < 3:
        return None
    if batch_idx is not None and arr.ndim >= 3:
        if batch_idx >= arr.shape[0]:
            return None
        arr = arr[batch_idx]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr.astype(np.float32)


def _world_trace_points_from_pose_info(
    pose_info,
    sample_frame,
    history_stride,
    window_size,
    batch_idx=None,
    gripper_open_seq=None,
    return_segment_ids=False,
):
    trace_keys = _trace_pose_keys_from_point_mode()
    per_trace_points = []
    max_steps = None
    for key in trace_keys:
        pose_seq = _pose_sequence_to_numpy(
            _pose_info_lookup(pose_info, key),
            batch_idx=batch_idx,
        )
        if pose_seq is None or pose_seq.shape[-1] < 3:
            return None
        if max_steps is None:
            max_steps = int(pose_seq.shape[0])
        else:
            max_steps = min(max_steps, int(pose_seq.shape[0]))
        per_trace_points.append(pose_seq[:, :3])

    if not per_trace_points or max_steps is None or max_steps <= 0:
        return None

    sample_frame = int(max(0, min(int(sample_frame), max_steps - 1)))
    segment_infos = _history_index_segments(
        sample_frame=sample_frame,
        history_stride=history_stride,
        window_size=window_size,
        gripper_open_seq=gripper_open_seq,
        trace_points_seq=np.stack(
            [points[:max_steps] for points in per_trace_points],
            axis=1,
        ),
        return_segment_ids=True,
    )
    if not segment_infos:
        return (None, None) if return_segment_ids else None

    world_segments = []
    segment_ids = []
    for segment_id, indices in segment_infos:
        if not indices:
            continue
        world_segments.append(
            np.stack([points[indices] for points in per_trace_points], axis=1).astype(
                np.float32
            )
        )
        segment_ids.append(int(segment_id))
    if not world_segments:
        return (None, None) if return_segment_ids else None
    world_points = world_segments[0] if len(world_segments) == 1 else world_segments
    if return_segment_ids:
        return world_points, tuple(segment_ids)
    return world_points


def _world_trace_points_from_explicit_sequence_independent(
    points_seq,
    sample_frame,
    history_stride,
    window_size,
    gripper_open_seq,
    return_segment_ids=False,
):
    points_seq = np.asarray(points_seq, dtype=np.float32)
    if points_seq.size == 0:
        return (None, None) if return_segment_ids else None
    if points_seq.ndim != 3 or points_seq.shape[-1] < 3:
        return (None, None) if return_segment_ids else None

    max_steps = int(points_seq.shape[0])
    num_traces = int(points_seq.shape[1])
    if max_steps <= 0 or num_traces <= 0:
        return (None, None) if return_segment_ids else None

    per_trace_open = _normalize_gripper_open_sequence_per_trace(
        gripper_open_seq,
        expected_num_traces=num_traces,
    )
    if not per_trace_open or len(per_trace_open) < num_traces:
        return (None, None) if return_segment_ids else None

    sample_frame = int(max(0, min(int(sample_frame), max_steps - 1)))
    all_segments = []
    for trace_idx in range(num_traces):
        closed_ranges = _closed_segment_ranges(per_trace_open[trace_idx], sample_frame)
        for start_idx, end_idx in closed_ranges:
            split_ranges = _split_trace_range_on_stale_updates(
                points_seq,
                trace_idx,
                start_idx,
                end_idx,
            )
            for split_start_idx, split_end_idx in split_ranges:
                indices = _subsample_history_segment(
                    split_start_idx,
                    split_end_idx,
                    history_stride,
                    window_size,
                    apply_window=False,
                )
                valid_indices = [idx for idx in indices if 0 <= int(idx) < max_steps]
                if not valid_indices:
                    continue
                all_segments.append(
                    (
                        int(valid_indices[-1]),
                        int(trace_idx),
                        points_seq[valid_indices, trace_idx : trace_idx + 1, :3].astype(
                            np.float32
                        ),
                    )
                )

    if not all_segments:
        return (None, None) if return_segment_ids else None

    all_segments.sort(key=lambda item: (int(item[0]), int(item[1])))
    assigned_slots = _assign_segment_color_slots_in_order(
        num_segments=len(all_segments),
        capacity=_shared_trace_color_capacity(),
    )
    capacity = _retained_closed_trace_segments()
    visible_count = capacity
    if (
        _trace_slot_coexist_enabled()
        and len(all_segments) > capacity
        and int(all_segments[-1][0]) == sample_frame
    ):
        visible_count += 1
    retained = list(zip(all_segments, assigned_slots))[-visible_count:]
    world_segments = [segment for (_, _, segment), _ in retained]
    trace_source_ids = tuple(int(color_slot) for _, color_slot in retained)
    world_points = world_segments[0] if len(world_segments) == 1 else world_segments
    if return_segment_ids:
        return world_points, trace_source_ids
    return world_points


def _world_trace_points_from_explicit_sequence(
    points_seq,
    sample_frame,
    history_stride,
    window_size,
    gripper_open_seq=None,
    return_segment_ids=False,
):
    points_seq = np.asarray(points_seq, dtype=np.float32)
    if points_seq.size == 0:
        return (None, None) if return_segment_ids else None
    if points_seq.ndim == 2 and points_seq.shape[-1] >= 3:
        points_seq = points_seq[:, None, :3]
    if points_seq.ndim != 3 or points_seq.shape[-1] < 3:
        return (None, None) if return_segment_ids else None

    max_steps = int(points_seq.shape[0])
    if max_steps <= 0:
        return (None, None) if return_segment_ids else None
    sample_frame = int(max(0, min(int(sample_frame), max_steps - 1)))
    segment_infos = _history_index_segments(
        sample_frame=sample_frame,
        history_stride=history_stride,
        window_size=window_size,
        gripper_open_seq=gripper_open_seq,
        trace_points_seq=points_seq,
        return_segment_ids=True,
    )
    if not segment_infos:
        return (None, None) if return_segment_ids else None

    world_segments = []
    segment_ids = []
    for segment_id, indices in segment_infos:
        valid_indices = [idx for idx in indices if 0 <= int(idx) < max_steps]
        if not valid_indices:
            continue
        world_segments.append(points_seq[valid_indices, :, :3].astype(np.float32))
        segment_ids.append(int(segment_id))
    if not world_segments:
        return (None, None) if return_segment_ids else None
    world_points = world_segments[0] if len(world_segments) == 1 else world_segments
    if return_segment_ids:
        return world_points, tuple(segment_ids)
    return world_points


def _eval_world_trace_points_from_pose_info(pose_info):
    trace_keys = _trace_pose_keys_from_point_mode()
    points = []
    for key in trace_keys:
        pose_seq = _pose_sequence_to_numpy(_pose_info_lookup(pose_info, key))
        if pose_seq is None or len(pose_seq) == 0 or pose_seq.shape[-1] < 3:
            return None
        points.append(pose_seq.reshape(-1, pose_seq.shape[-1])[-1, :3])
    if not points:
        return None
    return np.stack(points, axis=0).astype(np.float32)


def _to_batch_int_list(value, batch_size):
    if value is None:
        return [0] * batch_size

    if torch.is_tensor(value):
        tensor = value.detach().cpu()
        tensor = tensor.reshape(batch_size, -1)
        return [int(x) for x in tensor[:, -1].tolist()]

    arr = np.asarray(value)
    arr = arr.reshape(batch_size, -1)
    return [int(x) for x in arr[:, -1].tolist()]


def _training_trace_disabled_keyframe_counts():
    raw_value = os.environ.get("RMBENCH_EE_TRACE_DISABLED_KEYFRAME_COUNTS", "")
    disabled_counts = set()
    for item in str(raw_value or "").replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            disabled_counts.add(int(item))
        except ValueError:
            raise ValueError(
                "RMBENCH_EE_TRACE_DISABLED_KEYFRAME_COUNTS must be a "
                f"comma-separated list of integers, got {raw_value!r}."
            )
    return disabled_counts


def _normalize_task_name(task):
    if isinstance(task, (list, tuple)) and len(task) == 1:
        task = task[0]
    if isinstance(task, bytes):
        return task.decode("utf-8")
    return str(task)


def _flatten_last_vector(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if arr.size == 0:
        return None
    return arr.reshape(-1, arr.shape[-1])[-1].astype(np.float32)


def _last_matrix4x4(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if arr.size == 0:
        return None
    if arr.shape[-2:] == (4, 4):
        return arr.reshape(-1, 4, 4)[-1].astype(np.float32)
    if arr.shape[-1] == 16:
        return arr.reshape(-1, 16)[-1].reshape(4, 4).astype(np.float32)
    return None


def _trace_debug_enabled():
    return os.environ.get("EE_TRACE_DEBUG", "0") == "1"


def _trace_debug_jsonl_path():
    return (
        os.environ.get("BRIDGEVLA_EE_TRACE_DEBUG_JSONL", "")
        or os.environ.get("EE_TRACE_DEBUG_JSONL", "")
    ).strip()


def _write_trace_debug_jsonl(record):
    path = _trace_debug_jsonl_path()
    if not path:
        return
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
    except Exception as exc:
        if _trace_debug_enabled():
            print("[EE_TRACE_DEBUG] failed to write jsonl", path, repr(exc), flush=True)


def _trace_color_label(color):
    color = tuple(int(v) for v in color)
    if color == (255, 64, 64):
        return "red"
    if color == (64, 255, 64):
        return "green"
    if color == (64, 160, 255):
        return "blue"
    if color == (255, 220, 64):
        return "yellow"
    if color == (192, 96, 255):
        return "purple"
    if color == (160, 100, 48):
        return "brown"
    return "custom"


class EETraceGenerator:
    def __init__(
        self,
        enable=False,
        render_views="top,front,right",
        replace_prob=1.0,
        view_replace_prob=1.0,
        per_trace_drop_prob=0.0,
        sync_views=False,
        episode_sampling=False,
        resample_each_access=True,
        history_stride=5,
        window_size=40,
        max_length=0.0,
        distance_window=0.75,
        min_motion=1.0,
        min_length=20.0,
        alpha=1.0,
        alpha_decay=False,
        linewidth=2,
        arrow_length=0,
        arrow_angle=35.0,
    ):
        self.enabled = bool(enable)
        self.render_views = render_views
        self.replace_prob = float(replace_prob)
        self.view_replace_prob = float(view_replace_prob)
        self.per_trace_drop_prob = float(per_trace_drop_prob)
        self.sync_views = bool(sync_views)
        self.episode_sampling = bool(episode_sampling)
        self.resample_each_access = bool(resample_each_access)
        self.history_stride = max(1, int(history_stride))
        # A non-positive window size means "keep the whole available segment".
        self.window_size = max(0, int(window_size))
        self.max_length = max(0.0, float(max_length))
        # distance_window is accepted for old configs, but active trace
        # sampling is time-window based via history_stride/window_size.
        self.min_motion = float(min_motion)
        self.min_length = float(min_length)
        self.alpha = float(max(0.0, min(1.0, alpha)))
        self.alpha_decay = bool(alpha_decay)
        self.linewidth = max(1, int(linewidth))
        self.arrow_length = max(0, int(arrow_length))
        self.arrow_angle = float(arrow_angle)

        self._train_data_root = None
        self._eval_history = []
        self._eval_uses_observation_pose = False
        self._train_episode_trace_cache = {}
        self._train_trace_drop_cache = {}
        self._eval_episode_trace_enabled = None
        self._train_trace_color_cache = {}
        self._eval_trace_color_order = None
        self._eval_prev_gripper_open = None
        self._eval_closed_trace_segments = []
        self._eval_closed_trace_segment_ids = []
        self._eval_next_trace_segment_id = 0
        self._eval_waiting_for_motion = False
        self._eval_last_closed_world_point = None
        self._eval_independent_trace_segments = []
        self._eval_active_trace_segments = []
        self._eval_prev_gripper_open_per_trace = None
        self._eval_independent_trace_color_queue = []
        self._eval_last_sample_independent_segments = []

    def set_training_data_root(self, data_root):
        self._train_data_root = data_root

    def reset_eval_history(self):
        self._eval_history = []
        self._eval_uses_observation_pose = False
        self._eval_episode_trace_enabled = None
        self._eval_trace_color_order = None
        self._eval_prev_gripper_open = None
        self._eval_closed_trace_segments = []
        self._eval_closed_trace_segment_ids = []
        self._eval_next_trace_segment_id = 0
        self._eval_waiting_for_motion = False
        self._eval_last_closed_world_point = None
        self._eval_independent_trace_segments = []
        self._eval_active_trace_segments = []
        self._eval_prev_gripper_open_per_trace = None
        self._eval_independent_trace_color_queue = []
        self._eval_last_sample_independent_segments = []

    def reset_training_episode_cache(self):
        self._train_episode_trace_cache = {}
        self._train_trace_drop_cache = {}
        self._train_trace_color_cache = {}

    def _sample_episode_enabled(self, cache_key, device):
        if self.resample_each_access:
            return bool(_sample_prob(self.replace_prob, device))
        cached = self._train_episode_trace_cache.get(cache_key, None)
        if cached is not None:
            return cached
        enabled = _sample_prob(self.replace_prob, device)
        self._train_episode_trace_cache[cache_key] = bool(enabled)
        return bool(enabled)

    def _get_training_trace_color_order(self, cache_key, device):
        if self.resample_each_access:
            return _sample_trace_color_order(device)
        cached = self._train_trace_color_cache.get(cache_key, None)
        if cached is not None:
            return cached
        order = _sample_trace_color_order(device)
        self._train_trace_color_cache[cache_key] = order
        return order

    def _get_training_trace_drop_mask(self, cache_key, num_traces, prob, device):
        num_traces = max(0, int(num_traces))
        prob = float(prob)
        if num_traces <= 0:
            return tuple()
        if self.resample_each_access:
            return tuple(_sample_prob(prob, device) for _ in range(num_traces))
        cached = self._train_trace_drop_cache.get(cache_key, None)
        if cached is not None:
            if len(cached) >= num_traces:
                return tuple(cached[:num_traces])
            extension = tuple(
                _sample_prob(prob, device) for _ in range(num_traces - len(cached))
            )
            mask = tuple(cached) + extension
            self._train_trace_drop_cache[cache_key] = mask
            return mask

        mask = tuple(_sample_prob(prob, device) for _ in range(num_traces))
        self._train_trace_drop_cache[cache_key] = mask
        return mask

    def _trace_alpha_values_from_world_points(self, world_points):
        segments = EETraceGenerator._iter_world_trace_segments(
            world_points,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        if not segments:
            return None
        segment_alphas = _closed_segment_alpha_schedule(len(segments), self.alpha)
        alpha_values = []
        for segment_alpha, segment in zip(segment_alphas, segments):
            if segment.ndim != 3 or segment.shape[0] == 0:
                continue
            num_traces = int(segment.shape[1])
            alpha_values.extend([float(segment_alpha)] * num_traces)
        return tuple(alpha_values) if alpha_values else None

    def _trace_color_order_for_segments(self, base_order, segment_ids, world_points):
        if base_order is None or segment_ids is None:
            return base_order
        base_order = tuple(base_order)
        if not base_order:
            return base_order

        segments = EETraceGenerator._iter_world_trace_segments(
            world_points,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        if len(segments) != len(segment_ids):
            return base_order

        color_order = []
        for segment_id, segment in zip(segment_ids, segments):
            if segment.ndim != 3 or segment.shape[0] == 0:
                continue
            num_traces = int(segment.shape[1])
            if num_traces <= 1:
                segment_id = int(segment_id)
                if segment_id < 0:
                    segment_color = -1
                else:
                    segment_color = base_order[segment_id % len(base_order)]
                color_order.append(segment_color)
            else:
                for trace_idx in range(num_traces):
                    color_order.append(base_order[int(trace_idx) % len(base_order)])
        return tuple(int(color) for color in color_order)

    def record_eval_prediction(self, world_point):
        if (not self.enabled) or self._eval_uses_observation_pose:
            return
        # The joint-trace variant needs joint angles plus the current tip pose.
        # A predicted waypoint alone is not enough to reconstruct arm-joint
        # locations, so we simply skip this fallback history path.
        return

    def build_training_traces(
        self,
        tasks,
        replay_sample,
        pcs,
        place_with_mean,
        scene_bounds,
        aug_transform=None,
    ):
        if not self.enabled:
            return None
        # Real-robot datasets can provide an explicit TCP trajectory without
        # the RLBench ``pose_info`` object.  Route that representation through
        # the same segment/slot logic instead of requiring an RLBench episode
        # root on disk.
        if (
            replay_sample.get("pose_info", None) is not None
            or replay_sample.get("ee_trace_world_points_seq", None) is not None
        ):
            return self._build_training_traces_from_pose_info(
                tasks=tasks,
                replay_sample=replay_sample,
                pcs=pcs,
                place_with_mean=place_with_mean,
                scene_bounds=scene_bounds,
                aug_transform=aug_transform,
            )
        raise ValueError("Supply ee_trace_world_points_seq and gripper_open_seq")
    def _build_training_traces_from_pose_info(
        self,
        tasks,
        replay_sample,
        pcs,
        place_with_mean,
        scene_bounds,
        aug_transform=None,
    ):
        pose_info = replay_sample.get("pose_info", None)
        if (
            pose_info is None
            and replay_sample.get("ee_trace_world_points_seq", None) is None
        ):
            return None

        batch_size = len(pcs)
        episode_indices = _to_batch_int_list(
            replay_sample.get("episode_idx"),
            batch_size,
        )
        episode_num_keyframes = _to_batch_int_list(
            replay_sample.get("episode_num_keyframes"), batch_size
        )
        sample_frames = _to_batch_int_list(
            replay_sample.get(
                "trace_sample_frame",
                replay_sample.get("source_frame", replay_sample.get("sample_frame")),
            ),
            batch_size,
        )

        trace_points = []
        disabled_keyframe_counts = _training_trace_disabled_keyframe_counts()
        for batch_idx, (task, episode_idx, num_keyframes, sample_frame, pc) in enumerate(
            zip(tasks, episode_indices, episode_num_keyframes, sample_frames, pcs)
        ):
            if int(num_keyframes) in disabled_keyframe_counts:
                trace_points.append(None)
                continue
            task_name = _normalize_task_name(task)
            episode_cache_key = (task_name, int(episode_idx))
            if self.episode_sampling:
                if not self._sample_episode_enabled(episode_cache_key, pc.device):
                    trace_points.append(None)
                    continue

            gripper_open_seq = _extract_batch_sequence(
                replay_sample.get("gripper_open_seq", None),
                batch_idx,
            )
            explicit_points_seq = _extract_batch_sequence(
                replay_sample.get("ee_trace_world_points_seq", None),
                batch_idx,
            )
            independent_trace_mode = False
            if explicit_points_seq is not None and not _use_joint_augmented_trace():
                explicit_points_arr = np.asarray(explicit_points_seq, dtype=np.float32)
                original_num_traces = (
                    int(explicit_points_arr.shape[1])
                    if explicit_points_arr.ndim == 3
                    else None
                )
                if original_num_traces is not None:
                    explicit_points_arr = _filter_trace_points_by_disabled_arms(
                        explicit_points_arr,
                        num_traces=original_num_traces,
                    )
                    gripper_open_seq = _filter_trace_gripper_open_by_disabled_arms(
                        gripper_open_seq,
                        num_traces=original_num_traces,
                    )
                explicit_open = _normalize_gripper_open_sequence_per_trace(
                    gripper_open_seq,
                    expected_num_traces=(
                        int(explicit_points_arr.shape[1])
                        if explicit_points_arr.ndim == 3
                        else None
                    ),
                )
                if (
                    explicit_points_arr.ndim == 3
                    and explicit_points_arr.shape[1] > 1
                    and explicit_open is not None
                    and len(explicit_open) >= int(explicit_points_arr.shape[1])
                    and not _ignore_gripper_close_for_trace()
                ):
                    world_points, segment_ids = (
                        _world_trace_points_from_explicit_sequence_independent(
                            points_seq=explicit_points_arr,
                            sample_frame=sample_frame,
                            history_stride=self.history_stride,
                            window_size=self.window_size,
                            gripper_open_seq=gripper_open_seq,
                            return_segment_ids=True,
                        )
                    )
                    independent_trace_mode = True
                else:
                    world_points, segment_ids = _world_trace_points_from_explicit_sequence(
                        points_seq=explicit_points_arr,
                        sample_frame=sample_frame,
                        history_stride=self.history_stride,
                        window_size=self.window_size,
                        gripper_open_seq=gripper_open_seq,
                        return_segment_ids=True,
                    )
            else:
                world_points, segment_ids = _world_trace_points_from_pose_info(
                    pose_info=pose_info,
                    sample_frame=sample_frame,
                    history_stride=self.history_stride,
                    window_size=self.window_size,
                    batch_idx=batch_idx,
                    gripper_open_seq=gripper_open_seq,
                    return_segment_ids=True,
                )
            if world_points is None:
                trace_points.append(None)
                continue

            if isinstance(world_points, (list, tuple)):
                world_points = [
                    torch.as_tensor(segment, device=pc.device, dtype=pc.dtype)
                    for segment in world_points
                    if segment is not None and len(segment) > 0
                ]
            else:
                world_points = torch.as_tensor(
                    world_points,
                    device=pc.device,
                    dtype=pc.dtype,
                )
            if world_points is None or len(world_points) == 0:
                trace_points.append(None)
                continue
            world_points = self._apply_aug_transform_to_world_points(
                world_points,
                aug_transform,
                batch_idx,
            )
            local_traces = self._localize_world_trace(
                pc=pc,
                world_points=world_points,
                place_with_mean=place_with_mean,
                scene_bounds=scene_bounds,
            )
            if local_traces is None:
                trace_points.append(None)
                continue
            trace_points.append(
                self._attach_trace_color_order(
                    local_traces,
                    self._trace_color_order_for_segments(
                        self._get_training_trace_color_order(
                            episode_cache_key,
                            pc.device,
                        ),
                        segment_ids,
                        world_points,
                    ),
                    self._get_training_trace_drop_mask(
                        episode_cache_key,
                        len(local_traces),
                        self.per_trace_drop_prob,
                        pc.device,
                    ),
                    None
                    if independent_trace_mode
                    else self._trace_alpha_values_from_world_points(world_points),
                )
            )
        return trace_points

    def build_eval_traces(
        self,
        observation,
        pcs,
        place_with_mean,
        scene_bounds,
        step,
    ):
        debug = _trace_debug_enabled()
        if not self.enabled:
            return None

        if step == 0:
            self.reset_eval_history()
            if self.episode_sampling:
                sample_device = pcs[0].device if len(pcs) > 0 else torch.device("cpu")
                self._eval_episode_trace_enabled = _sample_prob(
                    self.replace_prob, sample_device
                )
            if len(pcs) > 0:
                self._eval_trace_color_order = _sample_trace_color_order(pcs[0].device)

        if self.episode_sampling and not bool(self._eval_episode_trace_enabled):
            return None

        trace_observation = observation
        explicit_points = observation.get("ee_trace_world_points", None)
        if explicit_points is not None:
            explicit_points_arr = np.asarray(
                explicit_points.detach().cpu().numpy()
                if torch.is_tensor(explicit_points)
                else explicit_points,
                dtype=np.float32,
            )
            if explicit_points_arr.ndim >= 3:
                explicit_points_arr = explicit_points_arr.reshape(
                    -1,
                    explicit_points_arr.shape[-2],
                    explicit_points_arr.shape[-1],
                )[-1]
            if explicit_points_arr.ndim == 2 and explicit_points_arr.shape[-1] >= 3:
                original_num_traces = int(explicit_points_arr.shape[0])
                if _disabled_trace_arm_indices(original_num_traces):
                    trace_observation = dict(observation)
                    trace_observation["ee_trace_gripper_open"] = (
                        _filter_trace_gripper_open_by_disabled_arms(
                            observation.get("ee_trace_gripper_open", None),
                            num_traces=original_num_traces,
                        )
                    )

        obs_world_points = self._get_eval_world_points_from_observation(
            trace_observation
        )
        if debug:
            low_dim = _flatten_last_vector(observation.get("low_dim_state", None))
            print(
                "[EE_TRACE_DEBUG] eval step",
                step,
                "low_dim_len",
                None if low_dim is None else int(low_dim.shape[0]),
                "obs_world_points",
                None if obs_world_points is None else tuple(obs_world_points.shape),
                flush=True,
            )
        if obs_world_points is not None:
            self._eval_uses_observation_pose = True
            eval_trace_gripper_open = _extract_eval_trace_gripper_open(
                trace_observation,
                expected_num_traces=(
                    int(obs_world_points.shape[0])
                    if isinstance(obs_world_points, np.ndarray)
                    and obs_world_points.ndim == 2
                    else None
                ),
            )
            if (
                isinstance(obs_world_points, np.ndarray)
                and obs_world_points.ndim == 2
                and obs_world_points.shape[0] > 1
                and eval_trace_gripper_open is not None
                and len(eval_trace_gripper_open) >= int(obs_world_points.shape[0])
                and not _ignore_gripper_close_for_trace()
            ):
                self._append_eval_independent_history(
                    obs_world_points,
                    eval_trace_gripper_open,
                    step=step,
                )
            else:
                self._append_eval_history(
                    obs_world_points,
                    gripper_open=_extract_eval_gripper_open(observation),
                )
        else:
            self._eval_uses_observation_pose = False

        world_points, segment_ids, independent_trace_mode = self._sample_eval_history(
            return_segment_ids=True
        )
        if debug:
            sampled_shape = None
            if torch.is_tensor(world_points):
                sampled_shape = tuple(world_points.shape)
            elif isinstance(world_points, (list, tuple)):
                sampled_shape = [
                    tuple(item.shape) if torch.is_tensor(item) else None
                    for item in world_points
                ]
            print(
                "[EE_TRACE_DEBUG] eval history",
                sum(len(segment) for segment in self._eval_closed_trace_segments),
                "segments",
                len(self._eval_closed_trace_segments),
                "sampled",
                sampled_shape,
                flush=True,
            )
        if world_points is None:
            return None

        trace_color_order = self._trace_color_order_for_segments(
            self._eval_trace_color_order,
            segment_ids,
            world_points,
        )
        alpha_values = (
            None
            if independent_trace_mode
            else self._trace_alpha_values_from_world_points(world_points)
        )
        debug_metadata = None
        if _trace_debug_jsonl_path():
            world_segments = self._iter_world_trace_segments(
                world_points,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            color_offset = 0
            segment_records = []
            for segment_idx, segment in enumerate(world_segments):
                if segment.ndim != 3:
                    continue
                num_segment_traces = int(segment.shape[1])
                trace_colors = []
                for trace_offset in range(num_segment_traces):
                    color_order_idx = None
                    if trace_color_order is not None and color_offset < len(trace_color_order):
                        color_order_idx = int(trace_color_order[color_offset])
                    trace_colors.append(color_order_idx)
                    color_offset += 1
                segment_records.append(
                    {
                        "segment_idx": int(segment_idx),
                        "segment_id": (
                            int(segment_ids[segment_idx])
                            if segment_ids is not None and segment_idx < len(segment_ids)
                            else None
                        ),
                        "length": int(segment.shape[0]),
                        "num_traces": num_segment_traces,
                        "trace_color_order": trace_colors,
                        "trace_idx_hint": (
                            int(trace_colors[0])
                            if independent_trace_mode and len(trace_colors) == 1
                            else None
                        ),
                        "world_start": segment[0, :, :3].reshape(-1).tolist(),
                        "world_end": segment[-1, :, :3].reshape(-1).tolist(),
                    }
                )
            raw_independent_segments = None
            if independent_trace_mode:
                active_ids = {
                    id(segment)
                    for segment in self._eval_active_trace_segments
                    if segment is not None
                }
                raw_independent_segments = []
                for segment in sorted(
                    self._eval_independent_trace_segments,
                    key=lambda item: (
                        int(item.get("end_step", 0)),
                        int(item.get("trace_idx", 0)),
                    ),
                )[-12:]:
                    raw_independent_segments.append(
                        {
                            "trace_idx": int(segment.get("trace_idx", -1)),
                            "points_len": int(len(segment.get("points", []))),
                            "end_step": int(segment.get("end_step", -1)),
                            "color_slot": (
                                None
                                if segment.get("color_slot", None) is None
                                else int(segment.get("color_slot"))
                            ),
                            "active": bool(id(segment) in active_ids),
                        }
                    )
            debug_metadata = {
                "step": int(step),
                "independent_trace_mode": bool(independent_trace_mode),
                "base_color_order": (
                    [int(v) for v in self._eval_trace_color_order]
                    if self._eval_trace_color_order is not None
                    else None
                ),
                "segment_ids": (
                    [int(v) for v in segment_ids] if segment_ids is not None else None
                ),
                "color_order": (
                    [int(v) for v in trace_color_order]
                    if trace_color_order is not None
                    else None
                ),
                "segments": segment_records,
                "raw_independent_segments": raw_independent_segments,
            }
            _write_trace_debug_jsonl({"event": "eval_sample", **debug_metadata})

        trace_points = []
        for pc in pcs:
            local_traces = self._localize_world_trace(
                pc=pc,
                world_points=world_points,
                place_with_mean=place_with_mean,
                scene_bounds=scene_bounds,
            )
            trace_points.append(
                self._attach_trace_color_order(
                    local_traces,
                    trace_color_order,
                    alpha_values=alpha_values,
                    debug_metadata=debug_metadata,
                    independent_segments_for_slots=(
                        self._eval_last_sample_independent_segments
                        if independent_trace_mode
                        else None
                    ),
                    independent_slot_queue=(
                        self._eval_independent_trace_color_queue
                        if independent_trace_mode
                        else None
                    ),
                    independent_slot_segments=(
                        self._eval_independent_trace_segments
                        if independent_trace_mode
                        else None
                    ),
                )
            )
        return trace_points

    def _start_eval_closed_trace_segment(self):
        self._eval_history = []
        self._eval_closed_trace_segments.append(self._eval_history)
        self._eval_closed_trace_segment_ids.append(self._eval_next_trace_segment_id)
        self._eval_next_trace_segment_id += 1
        self._eval_waiting_for_motion = False
        self._eval_last_closed_world_point = None
        self._trim_eval_closed_trace_segments(retain_pending=True)

    def _trim_eval_closed_trace_segments(self, retain_pending=False):
        max_segments = _retained_closed_trace_segments()
        keep_limit = max_segments
        if retain_pending and _trace_slot_coexist_enabled():
            keep_limit += 1
        if len(self._eval_closed_trace_segments) > keep_limit:
            self._eval_closed_trace_segments = self._eval_closed_trace_segments[
                -keep_limit:
            ]
            self._eval_closed_trace_segment_ids = self._eval_closed_trace_segment_ids[
                -keep_limit:
            ]

    def _append_eval_history(self, world_point, gripper_open=None):
        world_point = np.asarray(world_point, dtype=np.float32)
        if _ignore_gripper_close_for_trace():
            if not self._eval_closed_trace_segments:
                self._start_eval_closed_trace_segment()
            self._eval_history.append(world_point)
            self._eval_prev_gripper_open = False
            self._eval_last_closed_world_point = world_point.copy()
            return
        if gripper_open is True:
            # Keep eval closed-segment boundaries aligned with training-time
            # slicing: the first "open" frame must not be appended to the
            # preceding closed segment.
            self._trim_eval_closed_trace_segments(retain_pending=False)
            self._eval_history = []
            self._eval_prev_gripper_open = True
            self._eval_waiting_for_motion = False
            self._eval_last_closed_world_point = None
            return
        if (
            not self._eval_closed_trace_segments
            or self._eval_prev_gripper_open is None
            or bool(self._eval_prev_gripper_open)
        ):
            self._start_eval_closed_trace_segment()

        if self._eval_waiting_for_motion:
            if _trace_values_are_unchanged(
                self._eval_last_closed_world_point,
                world_point,
            ):
                self._eval_prev_gripper_open = False
                return
            self._start_eval_closed_trace_segment()
        elif self._eval_history and _trace_values_are_unchanged(
            self._eval_history[-1],
            world_point,
        ):
            # Keep one terminal duplicate for the completed segment. Do not
            # create another segment until the trace moves again.
            self._eval_history.append(world_point)
            self._eval_waiting_for_motion = True
            self._eval_last_closed_world_point = world_point.copy()
            self._trim_eval_closed_trace_segments(retain_pending=False)
            self._eval_prev_gripper_open = False
            return

        # Keep one entry per closed frame so eval history-stride sampling stays
        # aligned with training, which also counts frames rather than unique
        # poses inside a closed segment.
        self._eval_history.append(world_point)
        self._eval_last_closed_world_point = world_point.copy()
        self._eval_prev_gripper_open = False

    def _append_eval_independent_history(
        self,
        world_points,
        gripper_open_per_trace,
        step,
    ):
        world_points = np.asarray(world_points, dtype=np.float32)
        if world_points.ndim != 2 or world_points.shape[-1] < 3:
            return
        num_traces = int(world_points.shape[0])
        gripper_open_per_trace = np.asarray(gripper_open_per_trace, dtype=np.float32).reshape(-1)
        if gripper_open_per_trace.shape[0] < num_traces:
            return

        if (
            self._eval_prev_gripper_open_per_trace is None
            or len(self._eval_prev_gripper_open_per_trace) != num_traces
        ):
            self._eval_prev_gripper_open_per_trace = [True] * num_traces
            self._eval_active_trace_segments = [None] * num_traces

        for trace_idx in range(num_traces):
            is_open = _gripper_is_open(gripper_open_per_trace[trace_idx])
            if is_open:
                current_segment = self._eval_active_trace_segments[trace_idx]
                if (
                    current_segment is not None
                    and current_segment.get("color_slot", None) is not None
                ):
                    # Only traces that already occupied a color slot get one
                    # terminal open-frame point. This preserves meaningful
                    # trace tails without letting one-frame eval jitter create
                    # a new visible segment.
                    trace_point = world_points[trace_idx, :3].astype(np.float32)
                    current_segment["points"].append(trace_point)
                    current_segment["end_step"] = int(step)
                evictee = (
                    None
                    if not _trace_slot_coexist_enabled() or current_segment is None
                    else current_segment.get("pending_slot_evictee", None)
                )
                if isinstance(evictee, dict):
                    evictee["color_slot"] = None
                    evictee["evicted"] = True
                    current_segment["pending_slot_evictee"] = None
                self._eval_active_trace_segments[trace_idx] = None
                self._eval_prev_gripper_open_per_trace[trace_idx] = True
                continue

            current_segment = self._eval_active_trace_segments[trace_idx]
            if (
                current_segment is None
                or bool(self._eval_prev_gripper_open_per_trace[trace_idx])
            ):
                trace_point = world_points[trace_idx, :3].astype(np.float32)
                current_segment = {
                    "trace_idx": int(trace_idx),
                    "points": [],
                    "end_step": int(step),
                    "color_slot": None,
                    "last_update_step": int(step),
                    "last_update_point": trace_point.copy(),
                    "stationary_complete": False,
                }
                self._eval_independent_trace_segments.append(current_segment)
                self._eval_active_trace_segments[trace_idx] = current_segment
            else:
                trace_point = world_points[trace_idx, :3].astype(np.float32)
                gap_limit = _stale_trace_gap_keyframes()
                last_update_step = int(
                    current_segment.get(
                        "last_update_step",
                        current_segment.get("end_step", step),
                    )
                )
                last_update_point = current_segment.get("last_update_point", None)
                moved = False
                if last_update_point is not None:
                    moved = (
                        float(
                            np.linalg.norm(
                                trace_point
                                - np.asarray(last_update_point, dtype=np.float32)
                            )
                        )
                        > _stale_trace_world_update_eps()
                    )
                stationary_complete = bool(
                    current_segment.get("stationary_complete", False)
                )
                if not moved and _split_trace_on_stationary_enabled():
                    if not stationary_complete:
                        current_segment["points"].append(trace_point)
                        current_segment["end_step"] = int(step)
                        current_segment["stationary_complete"] = True
                        evictee = current_segment.get("pending_slot_evictee", None)
                        if isinstance(evictee, dict):
                            evictee["color_slot"] = None
                            evictee["evicted"] = True
                            current_segment["pending_slot_evictee"] = None
                    self._eval_prev_gripper_open_per_trace[trace_idx] = False
                    continue

                if moved and stationary_complete:
                    current_segment = {
                        "trace_idx": int(trace_idx),
                        "points": [],
                        "end_step": int(step),
                        "color_slot": None,
                        "last_update_step": int(step),
                        "last_update_point": trace_point.copy(),
                        "stationary_complete": False,
                    }
                    self._eval_independent_trace_segments.append(current_segment)
                    self._eval_active_trace_segments[trace_idx] = current_segment
                    stationary_complete = False
                    last_update_step = int(step)
                if moved and gap_limit > 0 and int(step) - last_update_step > gap_limit:
                    current_segment = {
                        "trace_idx": int(trace_idx),
                        "points": [],
                        "end_step": int(step),
                        "color_slot": None,
                        "last_update_step": int(step),
                        "last_update_point": trace_point.copy(),
                        "stationary_complete": False,
                    }
                    self._eval_independent_trace_segments.append(current_segment)
                    self._eval_active_trace_segments[trace_idx] = current_segment

            current_segment["points"].append(trace_point)
            current_segment["end_step"] = int(step)
            last_update_point = current_segment.get("last_update_point", None)
            if last_update_point is None or (
                float(
                    np.linalg.norm(
                        trace_point - np.asarray(last_update_point, dtype=np.float32)
                    )
                )
                > _stale_trace_world_update_eps()
            ):
                current_segment["last_update_step"] = int(step)
                current_segment["last_update_point"] = trace_point.copy()
            self._eval_prev_gripper_open_per_trace[trace_idx] = False

    def _sample_eval_history(self, return_segment_ids=False):
        if self._eval_independent_trace_segments:
            self._eval_last_sample_independent_segments = []
            raw_segments = [
                segment
                for segment in self._eval_independent_trace_segments
                if segment.get("points", None)
                and not segment.get("evicted", False)
            ]
            raw_segments.sort(
                key=lambda segment: (
                    int(segment.get("end_step", 0)),
                    int(segment.get("trace_idx", 0)),
                )
            )
            eligible_segments = []
            for segment in raw_segments:
                points = np.asarray(segment["points"], dtype=np.float32)
                if points.ndim != 2 or points.shape[0] <= 0:
                    continue
                indices = _subsample_history_segment(
                    0,
                    points.shape[0] - 1,
                    self.history_stride,
                    self.window_size,
                    apply_window=False,
                )
                valid_points = points[indices, :3].astype(np.float32)
                valid_points = valid_points[:, None, :]
                valid_points = self._crop_history_by_max_length(valid_points)
                if valid_points.shape[0] < _EVAL_VISIBLE_TRACE_MIN_POINTS:
                    continue
                eligible_segments.append((segment, valid_points))
            if not eligible_segments:
                return (None, None, True) if return_segment_ids else None

            capacity = _shared_trace_color_capacity()
            _sync_eval_trace_slot_queue(
                self._eval_independent_trace_segments,
                self._eval_independent_trace_color_queue,
                capacity,
            )

            visible_count = capacity
            active_segment_ids = {
                id(segment)
                for segment in self._eval_active_trace_segments
                if segment is not None
                and not segment.get("stationary_complete", False)
            }
            if (
                _trace_slot_coexist_enabled()
                and
                len(eligible_segments) > capacity
                and id(eligible_segments[-1][0]) in active_segment_ids
            ):
                visible_count += 1
            retained = eligible_segments[-visible_count:]
            segments = []
            segment_ids = []
            for segment, valid_points in retained:
                segments.append(torch.from_numpy(valid_points))
                color_slot = segment.get("color_slot", None)
                segment_ids.append(-1 if color_slot is None else int(color_slot))
            self._eval_last_sample_independent_segments = [
                segment for segment, _ in retained
            ]
            if not segments:
                return (None, None, True) if return_segment_ids else None
            world_points = segments[0] if len(segments) == 1 else segments
            if return_segment_ids:
                return world_points, tuple(segment_ids), True
            return world_points

        if not self._eval_closed_trace_segments:
            return (None, None, False) if return_segment_ids else None
        retained_segments = list(self._eval_closed_trace_segments)
        retained_segment_ids = list(self._eval_closed_trace_segment_ids)
        visible_count = _retained_closed_trace_segments()
        if (
            _trace_slot_coexist_enabled()
            and len(retained_segments) > visible_count
            and self._eval_history
            and not self._eval_waiting_for_motion
            and retained_segments[-1] is self._eval_history
        ):
            visible_count += 1
        segments = []
        segment_ids = []
        for segment_id, segment in zip(
            retained_segment_ids[-visible_count:],
            retained_segments[-visible_count:],
        ):
            if not segment:
                continue
            points = np.asarray(segment, dtype=np.float32)
            if points.ndim == 3 and points.shape[0] > 0:
                segments.append(torch.from_numpy(points))
                segment_ids.append(int(segment_id))
        if not segments:
            return (None, None, False) if return_segment_ids else None
        world_points = segments[0] if len(segments) == 1 else segments
        if return_segment_ids:
            return world_points, tuple(segment_ids), False
        return world_points

    def _crop_history_by_max_length(self, points):
        if points is None or len(points) == 0:
            return points
        if self.max_length <= 0.0:
            return points
        return _crop_aligned_trace_history_by_max_length(
            points,
            self.max_length,
            ref_trace_idx=-1,
        )

    @staticmethod
    def _attach_trace_color_order(
        trace_points,
        color_order,
        drop_mask=None,
        alpha_values=None,
        debug_metadata=None,
        independent_segments_for_slots=None,
        independent_slot_queue=None,
        independent_slot_segments=None,
    ):
        if trace_points is None:
            return trace_points
        if color_order is not None:
            color_order = tuple(color_order)
            if len(color_order) > 0 and len(trace_points) > len(color_order):
                repeats = int(math.ceil(len(trace_points) / len(color_order)))
                color_order = (color_order * repeats)[: len(trace_points)]
        return {
            "traces": trace_points,
            "color_order": color_order,
            "drop_mask": drop_mask,
            "alpha_values": tuple(alpha_values) if alpha_values is not None else None,
            "debug_metadata": debug_metadata,
            "independent_segments_for_slots": independent_segments_for_slots,
            "independent_slot_queue": independent_slot_queue,
            "independent_slot_segments": independent_slot_segments,
        }

    @staticmethod
    def _apply_aug_transform_to_world_points(world_points, aug_transform, batch_idx):
        if world_points is None or aug_transform is None:
            return world_points
        if isinstance(world_points, (list, tuple)):
            return [
                EETraceGenerator._apply_aug_transform_to_world_points(
                    segment,
                    aug_transform,
                    batch_idx,
                )
                for segment in world_points
            ]

        action_gripper_4x4 = aug_transform.get("action_gripper_4x4", None)
        rot_shift_4x4 = aug_transform.get("rot_shift_4x4", None)
        trans_shift_4x4 = aug_transform.get("trans_shift_4x4", None)
        if (
            action_gripper_4x4 is None
            or rot_shift_4x4 is None
            or trans_shift_4x4 is None
        ):
            return world_points

        device = world_points.device
        dtype = world_points.dtype
        action_origin = action_gripper_4x4[batch_idx, :3, 3].to(
            device=device, dtype=dtype
        )
        rot_shift = rot_shift_4x4[batch_idx, :3, :3].to(device=device, dtype=dtype)
        trans_shift = trans_shift_4x4[batch_idx, :3, 3].to(device=device, dtype=dtype)

        flat_points = world_points.reshape(-1, 3)
        flat_points = torch.matmul(flat_points - action_origin, rot_shift) + (
            action_origin + trans_shift
        )
        return flat_points.reshape_as(world_points)

    @staticmethod
    def _get_eval_world_points_from_observation(observation):
        explicit_points = observation.get("ee_trace_world_points", None)
        if explicit_points is not None:
            if torch.is_tensor(explicit_points):
                explicit_points = explicit_points.detach().cpu().numpy()
            explicit_points = np.asarray(explicit_points, dtype=np.float32)
            if explicit_points.ndim >= 3:
                explicit_points = explicit_points.reshape(-1, explicit_points.shape[-2], explicit_points.shape[-1])[-1]
            if explicit_points.ndim == 2 and explicit_points.shape[-1] >= 3:
                return _filter_trace_points_by_disabled_arms(
                    explicit_points[:, :3].astype(np.float32)
                )

        joint_positions = _flatten_last_vector(observation.get("joint_positions", None))
        gripper_pose = None
        if joint_positions is None:
            low_dim_state = _flatten_last_vector(observation.get("low_dim_state", None))
            if low_dim_state is not None and low_dim_state.shape[0] >= 29:
                joint_positions = low_dim_state[7:14]
                gripper_pose = low_dim_state[22:29]
            else:
                pose_info = observation.get("pose_info", None)
                if pose_info is None:
                    arm_links_info = observation.get("arm_links_info", None)
                    if isinstance(arm_links_info, (list, tuple)) and len(arm_links_info) >= 2:
                        pose_info = arm_links_info[1]
                return _eval_world_trace_points_from_pose_info(pose_info)
        gripper_matrix = observation.get("gripper_matrix", None)
        if gripper_matrix is not None:
            gripper_matrix = _last_matrix4x4(gripper_matrix)
        if gripper_matrix is None:
            gripper_pose = _flatten_last_vector(
                observation.get("gripper_pose", None)
            ) if gripper_pose is None else gripper_pose
            if gripper_pose is None:
                return None
            gripper_matrix = _pose_to_matrix(gripper_pose[:7])
        return _joint_positions_to_world_trace_points(joint_positions, gripper_matrix)

    @staticmethod
    def _localize_world_trace(pc, world_points, place_with_mean, scene_bounds):
        if world_points is None or len(world_points) == 0:
            return None
        world_segments = EETraceGenerator._iter_world_trace_segments(
            world_points,
            device=pc.device,
            dtype=pc.dtype,
        )
        if not world_segments:
            return None
        local_traces = []
        for segment_points in world_segments:
            if segment_points.ndim != 3 or segment_points.shape[0] == 0:
                continue
            num_traces = int(segment_points.shape[1])
            for trace_idx in range(num_traces):
                trace_points = segment_points[:, trace_idx]
                local_points, _ = mvt_utils.place_pc_in_cube(
                    pc,
                    app_pc=trace_points,
                    with_mean_or_bounds=place_with_mean,
                    scene_bounds=None if place_with_mean else scene_bounds,
                )
                local_traces.append(local_points)
        return local_traces

    @staticmethod
    def _iter_world_trace_segments(world_points, device, dtype):
        if world_points is None:
            return []
        if torch.is_tensor(world_points):
            tensor = world_points.to(device=device, dtype=dtype)
            if tensor.ndim == 3:
                return [tensor]
            if tensor.ndim == 4:
                return [tensor[idx] for idx in range(tensor.shape[0])]
            return []
        segments = []
        for item in world_points:
            tensor = torch.as_tensor(item, device=device, dtype=dtype)
            if tensor.ndim == 3:
                segments.append(tensor)
            elif tensor.ndim == 2:
                segments.append(tensor.unsqueeze(1))
        return segments


def overlay_ee_traces(
    img,
    trace_points,
    renderer,
    render_views,
    replace_prob,
    view_replace_prob,
    per_trace_drop_prob,
    sync_views,
    min_motion,
    min_length,
    alpha,
    linewidth,
    arrow_length,
    arrow_angle,
    dyn_cam_info=None,
    return_draw_count=False,
    apply_pixel_jitter=False,
    pixel_jitter_min=0.0,
    pixel_jitter_max=0.0,
    alpha_decay=False,
    draw_pixels=True,
    return_selected_traces=False,
):
    debug = _trace_debug_enabled()
    if trace_points is None:
        if debug:
            print("[EE_TRACE_DEBUG] overlay trace_points None", flush=True)
        if return_draw_count and return_selected_traces:
            return img, 0, []
        if return_draw_count:
            return img, 0
        if return_selected_traces:
            return img, []
        return img

    out = img.clone()
    batch_size, num_img, num_channels, _, image_size = out.shape
    rgb_slice = slice(3, 6) if num_channels >= 6 else slice(0, 3)
    view_indices = resolve_render_view_indices(render_views, num_img)

    if dyn_cam_info is None:
        dyn_cam_info_iter = (None,) * batch_size
    else:
        dyn_cam_info_iter = dyn_cam_info

    draw_count = 0
    selected_traces = [[] for _ in range(batch_size)]
    for batch_idx, (sample_trace, sample_dyn_cam_info) in enumerate(
        zip(trace_points, dyn_cam_info_iter)
    ):
        if sample_trace is None:
            if debug:
                print("[EE_TRACE_DEBUG] sample", batch_idx, "trace None", flush=True)
            continue
        if not _sample_prob(replace_prob, out.device):
            if debug:
                print("[EE_TRACE_DEBUG] sample", batch_idx, "replace skipped", flush=True)
            continue

        color_order = None
        drop_mask = None
        alpha_values = None
        debug_metadata = None
        independent_segments_for_slots = None
        independent_slot_segments = None
        assigned_slot_queue = None
        slot_capacity = None
        if isinstance(sample_trace, dict):
            color_order = sample_trace.get("color_order", None)
            drop_mask = sample_trace.get("drop_mask", None)
            alpha_values = sample_trace.get("alpha_values", None)
            debug_metadata = sample_trace.get("debug_metadata", None)
            independent_segments_for_slots = sample_trace.get(
                "independent_segments_for_slots",
                None,
            )
            assigned_slot_queue = sample_trace.get("independent_slot_queue", None)
            independent_slot_segments = sample_trace.get(
                "independent_slot_segments",
                None,
            )
            sample_trace = sample_trace.get("traces", None)

        if torch.is_tensor(sample_trace):
            if sample_trace.dim() == 2:
                sample_traces = [sample_trace]
            else:
                sample_traces = [trace for trace in sample_trace]
        else:
            sample_traces = list(sample_trace)

        draw_all_selected_views = bool(sync_views) and _sample_prob(
            view_replace_prob, out.device
        )
        if independent_segments_for_slots is not None:
            slot_capacity = _shared_trace_color_capacity()
            if assigned_slot_queue is None:
                assigned_slot_queue = []
            _sync_eval_trace_slot_queue(
                (
                    independent_slot_segments
                    if independent_slot_segments is not None
                    else independent_segments_for_slots
                ),
                assigned_slot_queue,
                slot_capacity,
            )
        for trace_idx, one_trace in enumerate(sample_traces):
            trace_debug_record = None
            if _trace_debug_jsonl_path():
                trace_debug_record = {
                    "event": "overlay_trace",
                    "sample_idx": int(batch_idx),
                    "trace_idx": int(trace_idx),
                    "step": (
                        int(debug_metadata.get("step"))
                        if isinstance(debug_metadata, dict)
                        and debug_metadata.get("step") is not None
                        else None
                    ),
                    "independent_trace_mode": (
                        bool(debug_metadata.get("independent_trace_mode"))
                        if isinstance(debug_metadata, dict)
                        else None
                    ),
                    "segment_ids": (
                        debug_metadata.get("segment_ids")
                        if isinstance(debug_metadata, dict)
                        else None
                    ),
                    "color_order": (
                        debug_metadata.get("color_order")
                        if isinstance(debug_metadata, dict)
                        else None
                    ),
                    "trace_len": None if one_trace is None else int(len(one_trace)),
                    "views": [],
                }
            if one_trace is None or len(one_trace) < 2:
                if debug:
                    print(
                        "[EE_TRACE_DEBUG] trace",
                        trace_idx,
                        "too short",
                        None if one_trace is None else len(one_trace),
                        flush=True,
                    )
                if trace_debug_record is not None:
                    trace_debug_record["status"] = "too_short"
                    _write_trace_debug_jsonl(trace_debug_record)
                continue
            if drop_mask is not None and trace_idx < len(drop_mask):
                drop_trace = bool(drop_mask[trace_idx])
            else:
                drop_trace = _sample_prob(per_trace_drop_prob, out.device)
            if drop_trace:
                if debug:
                    print(
                        "[EE_TRACE_DEBUG] trace",
                        trace_idx,
                        "dropped by per-trace dropout",
                        float(per_trace_drop_prob),
                        flush=True,
                    )
                if trace_debug_record is not None:
                    trace_debug_record["status"] = "dropout"
                    _write_trace_debug_jsonl(trace_debug_record)
                continue
            projected = renderer.get_pt_loc_on_img(
                one_trace.unsqueeze(0),
                fix_cam=True,
                dyn_cam_info=(sample_dyn_cam_info,)
                if sample_dyn_cam_info is not None
                else None,
            )[0]
            world_trace = one_trace.detach().cpu().float().numpy()
            point_distances = _polyline_distances_to_end(world_trace)
            trace_alpha = float(alpha_values[trace_idx]) if (
                alpha_values is not None and trace_idx < len(alpha_values)
            ) else float(alpha)

            prepared_views = []
            trace_visible = False
            for view_idx in view_indices:
                view_debug_record = None
                if trace_debug_record is not None:
                    view_debug_record = {
                        "view_idx": int(view_idx),
                        "drawn": False,
                    }
                if sync_views:
                    if not draw_all_selected_views:
                        if view_debug_record is not None:
                            view_debug_record["skip_reason"] = "sync_view_sample"
                        prepared_views.append(
                            {
                                "view_idx": view_idx,
                                "view_debug_record": view_debug_record,
                                "coords": None,
                                "point_distances_view": None,
                                "draw": False,
                            }
                        )
                        continue
                elif not _sample_prob(view_replace_prob, out.device):
                    if view_debug_record is not None:
                        view_debug_record["skip_reason"] = "view_sample"
                    prepared_views.append(
                        {
                            "view_idx": view_idx,
                            "view_debug_record": view_debug_record,
                            "coords": None,
                            "point_distances_view": None,
                            "draw": False,
                        }
                    )
                    continue

                coords, point_distances_view = _filter_projected_points_with_distance(
                    projected[:, view_idx],
                    point_distances=point_distances,
                    image_size=image_size,
                    min_motion=min_motion,
                )
                if view_debug_record is not None:
                    view_debug_record["coords_len"] = int(len(coords))
                    if coords:
                        xs = [float(pt[0]) for pt in coords]
                        ys = [float(pt[1]) for pt in coords]
                        view_debug_record["xy_min"] = [float(min(xs)), float(min(ys))]
                        view_debug_record["xy_max"] = [float(max(xs)), float(max(ys))]
                        view_debug_record["xy_first"] = [
                            float(coords[0][0]),
                            float(coords[0][1]),
                        ]
                        view_debug_record["xy_last"] = [
                            float(coords[-1][0]),
                            float(coords[-1][1]),
                        ]
                if apply_pixel_jitter:
                    jitter = _sample_trace_pixel_jitter(
                        out.device,
                        pixel_jitter_min,
                        pixel_jitter_max,
                    )
                    if jitter is not None:
                        coords = _offset_polyline(coords, jitter[0], jitter[1])
                polyline_length = _trace_polyline_length(coords)
                if view_debug_record is not None:
                    view_debug_record["polyline_length"] = float(polyline_length)
                if polyline_length < min_length:
                    if debug:
                        print(
                            "[EE_TRACE_DEBUG] trace",
                            trace_idx,
                            "view",
                            view_idx,
                            "length",
                            polyline_length,
                            "<",
                            min_length,
                            flush=True,
                        )
                    if view_debug_record is not None:
                        view_debug_record["skip_reason"] = "length_lt_min"
                    prepared_views.append(
                        {
                            "view_idx": view_idx,
                            "view_debug_record": view_debug_record,
                            "coords": coords,
                            "point_distances_view": point_distances_view,
                            "draw": False,
                        }
                    )
                    continue

                trace_visible = True
                prepared_views.append(
                    {
                        "view_idx": view_idx,
                        "view_debug_record": view_debug_record,
                        "coords": coords,
                        "point_distances_view": point_distances_view,
                        "draw": True,
                    }
                )

            palette = _trace_color_palette()
            color_order_idx = None
            if _use_single_blue_trace():
                color = _TRACE_BLUE_COLOR
            elif (
                independent_segments_for_slots is not None
                and trace_idx < len(independent_segments_for_slots)
            ):
                segment = independent_segments_for_slots[trace_idx]
                existing_slot = (
                    None if segment is None else segment.get("color_slot", None)
                )
                if existing_slot is not None:
                    color_order_idx = int(existing_slot)
                elif trace_visible:
                    color_order_idx = _assign_eval_visible_trace_slot(
                        segment,
                        assigned_slot_queue,
                        0 if slot_capacity is None else int(slot_capacity),
                        (
                            independent_slot_segments
                            if independent_slot_segments is not None
                            else independent_segments_for_slots
                        ),
                    )
                else:
                    color_order_idx = None
                if color_order_idx is None:
                    color = palette[trace_idx % len(palette)]
                else:
                    color = palette[int(color_order_idx) % len(palette)]
            elif color_order is not None and trace_idx < len(color_order):
                candidate_color_idx = int(color_order[trace_idx])
                if candidate_color_idx >= 0:
                    color_order_idx = candidate_color_idx
                    color = palette[color_order_idx % len(palette)]
                else:
                    color = palette[trace_idx % len(palette)]
            else:
                color = palette[trace_idx % len(palette)]

            current_color_order = None
            current_segment_ids = None
            if independent_segments_for_slots is not None:
                current_segment_ids = []
                current_color_order = []
                for segment in independent_segments_for_slots:
                    slot = None if segment is None else segment.get("color_slot", None)
                    current_segment_ids.append(-1 if slot is None else int(slot))
                    current_color_order.append(-1 if slot is None else int(slot))
            elif isinstance(debug_metadata, dict):
                current_segment_ids = debug_metadata.get("segment_ids")
                current_color_order = debug_metadata.get("color_order")

            if trace_debug_record is not None:
                trace_debug_record["status"] = "projected"
                trace_debug_record["color_order_idx"] = color_order_idx
                trace_debug_record["color_rgb"] = [int(v) for v in color]
                trace_debug_record["color_label"] = _trace_color_label(color)
                trace_debug_record["alpha"] = float(trace_alpha)
                trace_debug_record["world_start"] = world_trace[0, :3].tolist()
                trace_debug_record["world_end"] = world_trace[-1, :3].tolist()
                trace_debug_record["segment_ids"] = current_segment_ids
                trace_debug_record["color_order"] = current_color_order
                _write_trace_debug_jsonl(
                    {
                        "event": "overlay_prepare_trace",
                        "sample_idx": int(batch_idx),
                        "trace_idx": int(trace_idx),
                        "step": (
                            int(debug_metadata.get("step"))
                            if isinstance(debug_metadata, dict)
                            and debug_metadata.get("step") is not None
                            else None
                        ),
                        "trace_len": int(len(one_trace)),
                        "segment_ids": current_segment_ids,
                        "color_order": current_color_order,
                        "color_order_idx": color_order_idx,
                        "color_rgb": [int(v) for v in color],
                        "color_label": _trace_color_label(color),
                        "visible_before_color_commit": bool(trace_visible),
                    }
                )

            if trace_visible:
                selected_traces[batch_idx].append(one_trace)

            for prepared_view in prepared_views:
                view_idx = prepared_view["view_idx"]
                view_debug_record = prepared_view["view_debug_record"]
                if not prepared_view["draw"]:
                    if trace_debug_record is not None and view_debug_record is not None:
                        trace_debug_record["views"].append(view_debug_record)
                    continue
                coords = prepared_view["coords"]
                point_distances_view = prepared_view["point_distances_view"]

                if draw_pixels:
                    pil_image = _tensor_rgb_to_pil(
                        out[batch_idx, view_idx, rgb_slice]
                    )
                    pil_image = _draw_arrow_trace(
                        pil_image,
                        coords=coords,
                        alpha=trace_alpha,
                        linewidth=linewidth,
                        arrow_length=arrow_length,
                        arrow_angle=arrow_angle,
                        color=color,
                        point_distances=point_distances_view,
                        alpha_decay=bool(alpha_decay),
                    )
                    out[batch_idx, view_idx, rgb_slice] = _pil_to_tensor_rgb(
                        pil_image,
                        device=out.device,
                        dtype=out.dtype,
                    )
                draw_count += 1
                if view_debug_record is not None:
                    view_debug_record["drawn"] = True
                    trace_debug_record["views"].append(view_debug_record)
            if trace_debug_record is not None:
                trace_debug_record["drawn_views"] = int(
                    sum(1 for view in trace_debug_record["views"] if view.get("drawn"))
                )
                _write_trace_debug_jsonl(trace_debug_record)

    if debug:
        print("[EE_TRACE_DEBUG] overlay draw_count", draw_count, flush=True)
    if return_draw_count and return_selected_traces:
        return out, draw_count, selected_traces
    if return_draw_count:
        return out, draw_count
    if return_selected_traces:
        return out, selected_traces
    return out
