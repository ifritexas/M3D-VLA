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
Adapted from https://github.com/NVlabs/RVT/blob/master/rvt/models/rvt_agent.py
Therefore, the code is also under the NVIDIA Source Code License

Author: Peiyan Li
Email: peiyan.li@cripac.ia.ac.cn
'''

import pprint
import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch.nn.parallel.distributed import DistributedDataParallel
import sys
import os

from bridgevla import inputs as rlbench_utils
from bridgevla import inputs as gembench_utils
import bridgevla.mvt.utils as mvt_utils
import bridgevla.utils.cotracker_trace as cotracker_trace_utils
import bridgevla.utils.rvt_utils as rvt_utils
import bridgevla.utils.ee_trace as ee_trace_utils
from bridgevla.utils.trace_memory import filter_trace_memory_cache
from bridgevla.mvt.mvt_single import (
    TRACEVLA_GROUPED_PROMPT_TEMPLATE,
    TRACEVLA_PROMPT_TEMPLATE,
)
from bridgevla.mvt.augmentation import (
    _build_action_gripper_4x4,
    apply_se3_aug_con,
    apply_se3_aug_con_with_transform,
    aug_utils,
    perturb_se3,
    sample_se3_aug_con_transform,
)
from bridgevla.inputs import ActResult
from PIL import Image, ImageDraw
import torch
import numpy as np
import os

IMAGE_SIZE = int(getattr(gembench_utils, "IMAGE_SIZE", 256))


def _env_flag_enabled(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "")
    if raw == "":
        return bool(default)
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class GroupedCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, T_max, eta_mins, last_epoch=-1):
        self.T_max = max(1, int(T_max))
        if len(eta_mins) != len(optimizer.param_groups):
            raise ValueError(
                "eta_mins length must match optimizer.param_groups: "
                f"{len(eta_mins)} vs {len(optimizer.param_groups)}"
            )
        self.eta_mins = [float(v) for v in eta_mins]
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step_idx = min(max(self.last_epoch, 0), self.T_max)
        cosine = 0.5 * (1.0 + math.cos(math.pi * step_idx / self.T_max))
        lrs = []
        for base_lr, eta_min in zip(self.base_lrs, self.eta_mins):
            if base_lr <= eta_min:
                lrs.append(float(base_lr))
            else:
                lrs.append(float(eta_min + (base_lr - eta_min) * cosine))
        return lrs


def _capture_axis_ranges_from_scene_bounds(scene_bounds):
    if scene_bounds is None or len(scene_bounds) != 6:
        return {
            "x": (-1.0, 1.0),
            "y": (-1.0, 1.0),
            "z": (-1.0, 1.0),
        }

    x_min, y_min, z_min, x_max, y_max, z_max = [float(x) for x in scene_bounds]
    center_x = (x_min + x_max) * 0.5
    center_y = (y_min + y_max) * 0.5
    center_z = (z_min + z_max) * 0.5
    half_extent = 0.5 * max(x_max - x_min, y_max - y_min, z_max - z_min)
    if half_extent <= 0:
        return {
            "x": (-1.0, 1.0),
            "y": (-1.0, 1.0),
            "z": (-1.0, 1.0),
        }
    return {
        "x": (center_x - half_extent, center_x + half_extent),
        "y": (center_y - half_extent, center_y + half_extent),
        "z": (center_z - half_extent, center_z + half_extent),
    }


def _capture_view_axis_specs(num_views):
    if num_views == 1:
        return [
            {
                "name": "front",
                "h_axis": ("y", False),
                "v_axis": ("z", True),
            }
        ]
    if num_views == 2:
        return [
            {
                "name": "top",
                "h_axis": ("x", False),
                "v_axis": ("y", True),
            },
            {
                "name": "front",
                "h_axis": ("y", False),
                "v_axis": ("z", True),
            },
        ]
    if num_views == 3:
        return [
            {
                "name": "top",
                "h_axis": ("x", False),
                "v_axis": ("y", True),
            },
            {
                "name": "front",
                "h_axis": ("y", False),
                "v_axis": ("z", True),
            },
            {
                "name": "right",
                "h_axis": ("x", True),
                "v_axis": ("z", True),
            },
        ]
    if num_views == 6:
        return [
            {
                "name": "top",
                "h_axis": ("x", False),
                "v_axis": ("y", True),
            },
            {
                "name": "front",
                "h_axis": ("y", False),
                "v_axis": ("z", True),
            },
            {
                "name": "down",
                "h_axis": ("x", True),
                "v_axis": ("y", True),
            },
            {
                "name": "back",
                "h_axis": ("y", True),
                "v_axis": ("z", True),
            },
            {
                "name": "left",
                "h_axis": ("x", False),
                "v_axis": ("z", True),
            },
            {
                "name": "right",
                "h_axis": ("x", True),
                "v_axis": ("z", True),
            },
        ]
    return [
        {
            "name": f"view{i}",
            "h_axis": ("x", False),
            "v_axis": ("y", True),
        }
        for i in range(int(num_views))
    ]


def _capture_axis_tick_values(value_range, reverse=False):
    lo, hi = float(value_range[0]), float(value_range[1])
    mid = 0.5 * (lo + hi)
    if reverse:
        return [hi, mid, lo]
    return [lo, mid, hi]


def _capture_axis_tick_labels(value_range, reverse=False):
    return [f"{x:.2f}" for x in _capture_axis_tick_values(value_range, reverse=reverse)]


def save_point_cloud_with_color(filename, points, colors, keypoint=None):
    """
    Save the point cloud and colors to a PLY file, automatically handling the color value range.
    :param filename: Output file name (e.g. 'point_cloud.ply')
    :param points: Point cloud coordinates (N,3) np.array
    :param colors: Color values (N,3) np.array (0-255 or 0-1)
    :param keypoint: Keypoint coordinates (3,) np.array (optional)
    """

    # Ensure data dimensions are correct
    assert points.shape[1] == 3 
    assert colors.shape[1] == 3
    
    # Automatically detect color value range and convert to 0-255
    if colors.max() <= 1.0:  # If color values are between 0-1
        colors = (colors * 255).astype(np.uint8)
    else:  # If color values are between 0-255
        colors = colors.astype(np.uint8)
    
    # Add keypoint (optional)
    if keypoint is not None:
        points = np.vstack([points, keypoint])
        colors = np.vstack([colors, np.array([255, 0, 0])])  # Mark keypoint in red

    # Write to PLY file
    with open(filename, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        
        for pt, clr in zip(points, colors):
            f.write(f"{pt[0]} {pt[1]} {pt[2]} {int(clr[0])} {int(clr[1])} {int(clr[2])}\n")


def visualize_images(
    color_tensor: torch.Tensor,  #  (3, 3, 224, 224) 
    gray_tensor: torch.Tensor,   #  (224, 224, 3) 
    save_dir: str = "/opt/tiger/3D_OpenVLA/3d_policy/RVT/rvt_our/debug"
) -> None:
    """
    1. original_0.png, original_1.png, original_2.png   (original image)
    2. gray_0.png, gray_1.png, gray_2.png              (gray image)
    3. overlay_0.png, overlay_1.png, overlay_2.png     (transparent image + annotation)
    """
    os.makedirs(save_dir, exist_ok=True)
    
    color_imgs = color_tensor.cpu().numpy().transpose(0, 2, 3, 1) 
    gray_imgs = gray_tensor.cpu().numpy().transpose(2, 0, 1)     
    
    for i in range(3):

        original_img = np.clip(color_imgs[i], 0, 1) * 255
        original_img = original_img.astype(np.uint8)
        Image.fromarray(original_img).save(os.path.join(save_dir, f"original_{i}.png"))
        

        gray_img = np.clip(gray_imgs[i], 0, 1) * 255
        gray_img = gray_img.astype(np.uint8)
        Image.fromarray(gray_img, mode="L").save(os.path.join(save_dir, f"gray_{i}.png"))
        

        rgba = np.zeros((*original_img.shape[:2], 4), dtype=np.uint8)
        rgba[..., :3] = original_img  
        rgba[..., 3] = 77            
        
    
        overlay_img = Image.fromarray(rgba, mode="RGBA")
        draw = ImageDraw.Draw(overlay_img)
        
        
        max_pos = np.unravel_index(gray_imgs[i].argmax(), gray_imgs[i].shape)
        x = max_pos[1]  
        y = max_pos[0]  
        
      
        point_radius = 5
        draw.ellipse(
            [x-point_radius, y-point_radius, x+point_radius, y+point_radius],
            fill=(255, 0, 0, 255)  
        )
        
        overlay_img.save(os.path.join(save_dir, f"overlay_{i}.png"))


def apply_channel_wise_softmax(gray_tensor):
    """
    Apply softmax normalization independently to each grayscale channel
    Input shape: (H, W, C) -> Output shape: (H, W, C)
    All elements in each channel are processed by softmax and sum to 1
    """
    # Convert to PyTorch tensor (if not already)
    if not isinstance(gray_tensor, torch.Tensor):
        gray_tensor = torch.tensor(gray_tensor, dtype=torch.float32)
    
    # Separate each channel (C, H, W)
    channels = gray_tensor.permute(2, 0, 1)
    
    # Apply softmax to each channel and flatten
    softmax_channels = []
    for c in range(channels.shape[0]):
        channel = channels[c].flatten()
        softmax_channel = torch.softmax(channel, dim=0)
        softmax_channels.append(softmax_channel.view_as(channels[c]))
    
    # Merge channels and restore original shape (H, W, C)
    return torch.stack(softmax_channels, dim=2)


def _ensure_runtime_pointcloud_float32(pc):
    """Normalize runtime point-cloud dtype for rendering without touching on-disk data."""
    if isinstance(pc, list):
        return [
            x.to(dtype=torch.float32) if isinstance(x, torch.Tensor) and x.dtype != torch.float32 else x
            for x in pc
        ]
    if isinstance(pc, torch.Tensor) and pc.dtype != torch.float32:
        return pc.to(dtype=torch.float32)
    return pc


def eval_con(gt, pred):
    assert gt.shape == pred.shape, print(f"{gt.shape} {pred.shape}")
    assert len(gt.shape) == 2
    dist = torch.linalg.vector_norm(gt - pred, dim=1)
    return {"avg err": dist.mean()}


def eval_con_cls(gt, pred, num_bin=72, res=5, symmetry=1):
    """
    Evaluate continuous classification where floating point values are put into
    discrete bins
    :param gt: (bs,)
    :param pred: (bs,)
    :param num_bin: int for the number of rotation bins
    :param res: float to specify the resolution of each rotation bin
    :param symmetry: degrees of symmetry; 2 is 180 degree symmetry, 4 is 90
        degree symmetry
    """
    assert gt.shape == pred.shape
    assert len(gt.shape) in [0, 1], gt
    assert num_bin % symmetry == 0, (num_bin, symmetry)
    gt = torch.tensor(gt)
    pred = torch.tensor(pred)
    num_bin //= symmetry
    pred %= num_bin
    gt %= num_bin
    dist = torch.abs(pred - gt)
    dist = torch.min(dist, num_bin - dist)
    dist_con = dist.float() * res
    return {"avg err": dist_con.mean()}


def eval_cls(gt, pred):
    """
    Evaluate classification performance
    :param gt_coll: (bs,)
    :param pred: (bs,)
    """
    assert gt.shape == pred.shape
    assert len(gt.shape) == 1
    return {"per err": (gt != pred).float().mean()}


def eval_all(
    wpt,
    pred_wpt,
    action_rot,
    pred_rot_quat,
    action_grip_one_hot,
    grip_q,
    action_collision_one_hot,
    collision_q,
):
    bs = len(wpt)
    assert wpt.shape == (bs, 3), wpt
    assert pred_wpt.shape == (bs, 3), pred_wpt
    assert action_rot.shape == (bs, 4), action_rot
    assert pred_rot_quat.shape == (bs, 4), pred_rot_quat
    assert action_grip_one_hot.shape == (bs, 2), action_grip_one_hot
    assert grip_q.shape == (bs, 2), grip_q
    assert action_collision_one_hot.shape == (bs, 2), action_collision_one_hot
    assert collision_q.shape == (bs, 2), collision_q

    eval_trans = []
    eval_rot_x = []
    eval_rot_y = []
    eval_rot_z = []
    eval_grip = []
    eval_coll = []

    for i in range(bs):
        eval_trans.append(
            eval_con(wpt[i : i + 1], pred_wpt[i : i + 1])["avg err"]
            .cpu()
            .numpy()
            .item()
        )

        euler_gt = Rotation.from_quat(action_rot[i]).as_euler("xyz", degrees=True)
        euler_pred = Rotation.from_quat(pred_rot_quat[i]).as_euler("xyz", degrees=True)

        eval_rot_x.append(
            eval_con_cls(euler_gt[0], euler_pred[0], num_bin=360, res=1)["avg err"]
            .cpu()
            .numpy()
            .item()
        )
        eval_rot_y.append(
            eval_con_cls(euler_gt[1], euler_pred[1], num_bin=360, res=1)["avg err"]
            .cpu()
            .numpy()
            .item()
        )
        eval_rot_z.append(
            eval_con_cls(euler_gt[2], euler_pred[2], num_bin=360, res=1)["avg err"]
            .cpu()
            .numpy()
            .item()
        )

        eval_grip.append(
            eval_cls(
                action_grip_one_hot[i : i + 1].argmax(-1),
                grip_q[i : i + 1].argmax(-1),
            )["per err"]
            .cpu()
            .numpy()
            .item()
        )

        eval_coll.append(
            eval_cls(
                action_collision_one_hot[i : i + 1].argmax(-1),
                collision_q[i : i + 1].argmax(-1),
            )["per err"]
            .cpu()
            .numpy()
        )

    return eval_trans, eval_rot_x, eval_rot_y, eval_rot_z, eval_grip, eval_coll


def manage_eval_log(
    self,
    tasks,
    wpt,
    pred_wpt,
    action_rot,
    pred_rot_quat,
    action_grip_one_hot,
    grip_q,
    action_collision_one_hot,
    collision_q,
    reset_log=False,
):
    bs = len(wpt)
    assert wpt.shape == (bs, 3), wpt
    assert pred_wpt.shape == (bs, 3), pred_wpt
    assert action_rot.shape == (bs, 4), action_rot
    assert pred_rot_quat.shape == (bs, 4), pred_rot_quat
    assert action_grip_one_hot.shape == (bs, 2), action_grip_one_hot
    assert grip_q.shape == (bs, 2), grip_q
    assert action_collision_one_hot.shape == (bs, 2), action_collision_one_hot
    assert collision_q.shape == (bs, 2), collision_q

    if not hasattr(self, "eval_trans") or reset_log:
        self.eval_trans = {}
        self.eval_rot_x = {}
        self.eval_rot_y = {}
        self.eval_rot_z = {}
        self.eval_grip = {}
        self.eval_coll = {}

    (eval_trans, eval_rot_x, eval_rot_y, eval_rot_z, eval_grip, eval_coll,) = eval_all(
        wpt=wpt,
        pred_wpt=pred_wpt,
        action_rot=action_rot,
        pred_rot_quat=pred_rot_quat,
        action_grip_one_hot=action_grip_one_hot,
        grip_q=grip_q,
        action_collision_one_hot=action_collision_one_hot,
        collision_q=collision_q,
    )

    for idx, task in enumerate(tasks):
        if not (task in self.eval_trans):
            self.eval_trans[task] = []
            self.eval_rot_x[task] = []
            self.eval_rot_y[task] = []
            self.eval_rot_z[task] = []
            self.eval_grip[task] = []
            self.eval_coll[task] = []
        self.eval_trans[task].append(eval_trans[idx])
        self.eval_rot_x[task].append(eval_rot_x[idx])
        self.eval_rot_y[task].append(eval_rot_y[idx])
        self.eval_rot_z[task].append(eval_rot_z[idx])
        self.eval_grip[task].append(eval_grip[idx])
        self.eval_coll[task].append(eval_coll[idx])

    return {
        "eval_trans": eval_trans,
        "eval_rot_x": eval_rot_x,
        "eval_rot_y": eval_rot_y,
        "eval_rot_z": eval_rot_z,
    }


def print_eval_log(self):
    logs = {
        "trans": self.eval_trans,
        "rot_x": self.eval_rot_x,
        "rot_y": self.eval_rot_y,
        "rot_z": self.eval_rot_z,
        "grip": self.eval_grip,
        "coll": self.eval_coll,
    }

    out = {}
    for name, log in logs.items():
        for task, task_log in log.items():
            task_log_np = np.array(task_log)
            mean, std, median = (
                np.mean(task_log_np),
                np.std(task_log_np),
                np.median(task_log_np),
            )
            out[f"{task}/{name}_mean"] = mean
            out[f"{task}/{name}_std"] = std
            out[f"{task}/{name}_median"] = median

    pprint.pprint(out)

    return out


def manage_loss_log(
    agent,
    loss_log,
    reset_log,
):
    if not hasattr(agent, "loss_log") or reset_log:
        agent.loss_log = {}

    for key, val in loss_log.items():
        if key in agent.loss_log:
            agent.loss_log[key].append(val)
        else:
            agent.loss_log[key] = [val]


def print_loss_log(agent):
    out = {}
    for key, val in agent.loss_log.items():
        out[key] = np.mean(np.array(val))
    pprint.pprint(out)
    return out


class RVTAgent:
    def __init__(
        self,
        network: nn.Module,
        num_rotation_classes: int,
        stage_two: bool,
        move_pc_in_bound: bool,
        lr: float = 0.0001,
        image_resolution: list = None,
        lambda_weight_l2: float = 0.0,
        transform_augmentation: bool = True,
        transform_augmentation_xyz: list = [0.1, 0.1, 0.1],
        transform_augmentation_rpy: list = [0.0, 0.0, 20.0],
        place_with_mean: bool = True,
        transform_augmentation_rot_resolution: int = 5,
        optimizer_type: str = "lamb",
        gt_hm_sigma: float = 1.5,
        img_aug: bool = False,
        add_rgc_loss: bool = False,
        scene_bounds: list = rlbench_utils.SCENE_BOUNDS,
        cameras: list = rlbench_utils.CAMERAS,
        rot_ver: int = 0,
        rot_x_y_aug: int = 2,
        enable_ee_trace: bool = True,
        ee_trace_render_views: str = "top,front,right",
        ee_trace_replace_prob: float = 1.0,
        ee_trace_view_replace_prob: float = 1.0,
        ee_trace_per_trace_drop_prob: float = 0.0,
        ee_trace_sync_views: bool = False,
        ee_trace_episode_sampling: bool = False,
        ee_trace_resample_each_access: bool = True,
        ee_trace_history_stride: int = 1,
        ee_trace_window_size: int = 40,
        ee_trace_max_length: float = 0.4,
        ee_trace_distance_window: float = 0.75,
        ee_trace_min_motion: float = 1.0,
        ee_trace_min_length: float = 20.0,
        ee_trace_alpha: float = 1.0,
        ee_trace_alpha_decay: bool = False,
        ee_trace_linewidth: int = 4,
        ee_trace_arrow_length: int = 10,
        ee_trace_arrow_angle: float = 35.0,
        ee_trace_train_jitter_min_px: float = 0.0,
        ee_trace_train_jitter_max_px: float = 0.0,
        enable_cotracker_trace: bool = False,
        cotracker_trace_render_views: str = "top,front,right",
        cotracker_trace_alpha: float = 1.0,
        cotracker_trace_begin_track_step: int = 12,
        cotracker_trace_redraw_frequency: int = 25,
        cotracker_trace_num_points: int = 5,
        cotracker_trace_buffer_size: int = 12,
        cotracker_trace_window_size: int = 12,
        cotracker_trace_grid_size: int = 40,
        cotracker_trace_min_motion: float = 1.0,
        cotracker_trace_repo_root: str = "",
        cotracker_trace_checkpoint: str = "",
        ee_trace_prompt_suffix: str = "",
        lora_lr: float = None,
        gemma_lora_lr: float = None,
        vision_lora_lr: float = None,
        paligemma_lr: float = None,
        vision_lr: float = None,
        action_lr: float = None,
        grad_accum_steps: int = 1,
        use_cosine_scheduler: bool = False,
        cosine_scheduler_total_steps: int = 0,
        cosine_scheduler_min_lr: float = 0.0,
        cosine_scheduler_action_min_lr: float = None,
        cosine_scheduler_paligemma_min_lr: float = None,
        cosine_scheduler_vision_min_lr: float = None,
        cosine_scheduler_gemma_lora_min_lr: float = None,
        cosine_scheduler_vision_lora_min_lr: float = None,
        log_dir="",
    ):
        self._network = network
        self._num_rotation_classes = num_rotation_classes
        self._rotation_resolution = 360 / self._num_rotation_classes
        self._lr = lr
        self._image_resolution = image_resolution
        self._lambda_weight_l2 = lambda_weight_l2
        self._transform_augmentation = transform_augmentation
        self._place_with_mean = place_with_mean
        self._transform_augmentation_xyz = torch.from_numpy(
            np.array(transform_augmentation_xyz)
        )
        self._transform_augmentation_rpy = transform_augmentation_rpy
        self._transform_augmentation_rot_resolution = (
            transform_augmentation_rot_resolution
        )
        self._optimizer_type = optimizer_type
        self.gt_hm_sigma = gt_hm_sigma
        self.img_aug = img_aug
        self.add_rgc_loss = add_rgc_loss
        self.stage_two = stage_two
        self.log_dir = log_dir
        self.scene_bounds = scene_bounds
        self.cameras = cameras

        print("Cameras:",self.cameras)
        self.move_pc_in_bound = move_pc_in_bound
        self.rot_ver = rot_ver
        self.rot_x_y_aug = rot_x_y_aug
        force_disable_cotracker = _env_flag_enabled(
            "BRIDGEVLA_DISABLE_COTRACKER_TRACE",
            default=False,
        )
        if force_disable_cotracker and enable_cotracker_trace:
            print(
                "CoTracker trace requested but force-disabled by "
                "BRIDGEVLA_DISABLE_COTRACKER_TRACE=1. Using ee trace only.",
                flush=True,
            )
        if force_disable_cotracker:
            enable_cotracker_trace = False
        self._ee_trace = ee_trace_utils.EETraceGenerator(
            enable=enable_ee_trace,
            render_views=ee_trace_render_views,
            replace_prob=ee_trace_replace_prob,
            view_replace_prob=ee_trace_view_replace_prob,
            per_trace_drop_prob=ee_trace_per_trace_drop_prob,
            sync_views=ee_trace_sync_views,
            episode_sampling=ee_trace_episode_sampling,
            resample_each_access=ee_trace_resample_each_access,
            history_stride=ee_trace_history_stride,
            window_size=ee_trace_window_size,
            max_length=ee_trace_max_length,
            min_motion=ee_trace_min_motion,
            min_length=ee_trace_min_length,
            alpha=ee_trace_alpha,
            alpha_decay=ee_trace_alpha_decay,
            linewidth=ee_trace_linewidth,
            arrow_length=ee_trace_arrow_length,
            arrow_angle=ee_trace_arrow_angle,
        )
        self._cotracker_trace = cotracker_trace_utils.CoTrackerTraceGenerator(
            enable=enable_cotracker_trace,
            render_views=cotracker_trace_render_views,
            alpha=cotracker_trace_alpha,
            begin_track_step=cotracker_trace_begin_track_step,
            redraw_frequency=cotracker_trace_redraw_frequency,
            num_points=cotracker_trace_num_points,
            buffer_size=cotracker_trace_buffer_size,
            window_size=cotracker_trace_window_size,
            grid_size=cotracker_trace_grid_size,
            min_motion=cotracker_trace_min_motion,
            cotracker_root=cotracker_trace_repo_root,
            cotracker_checkpoint=cotracker_trace_checkpoint,
        )
        if os.environ.get("EE_TRACE_DEBUG", "0") == "1":
            print(
                "[EE_TRACE_DEBUG] agent init",
                {
                    "enabled": bool(enable_ee_trace),
                    "replace_prob": float(ee_trace_replace_prob),
                    "per_trace_drop_prob": float(ee_trace_per_trace_drop_prob),
                    "episode_sampling": bool(ee_trace_episode_sampling),
                    "resample_each_access": bool(ee_trace_resample_each_access),
                    "history_stride": int(ee_trace_history_stride),
                    "window_size": int(ee_trace_window_size),
                    "max_length": float(ee_trace_max_length),
                    "min_motion": float(ee_trace_min_motion),
                    "min_length": float(ee_trace_min_length),
                    "alpha_decay": bool(ee_trace_alpha_decay),
                    "train_jitter_min_px": float(ee_trace_train_jitter_min_px),
                    "train_jitter_max_px": float(ee_trace_train_jitter_max_px),
                },
                flush=True,
            )

        self._cross_entropy_loss = nn.CrossEntropyLoss(reduction="none")
        if isinstance(self._network, DistributedDataParallel):
            self._net_mod = self._network.module
        else:
            self._net_mod = self._network
        self._num_action_heads = max(
            1,
            int(getattr(self._net_mod.mvt1, "num_action_heads", 1)),
        )

        self._net_mod.mvt1.enable_ee_trace = bool(enable_ee_trace)
        self._net_mod.mvt1.ee_trace_render_views = ee_trace_render_views
        self._net_mod.mvt1.ee_trace_replace_prob = (
            1.0 if ee_trace_episode_sampling else ee_trace_replace_prob
        )
        self._net_mod.mvt1.ee_trace_view_replace_prob = ee_trace_view_replace_prob
        self._net_mod.mvt1.ee_trace_per_trace_drop_prob = (
            ee_trace_per_trace_drop_prob
        )
        self._net_mod.mvt1.ee_trace_sync_views = ee_trace_sync_views
        self._net_mod.mvt1.ee_trace_episode_sampling = ee_trace_episode_sampling
        self._net_mod.mvt1.ee_trace_resample_each_access = (
            ee_trace_resample_each_access
        )
        self._net_mod.mvt1.ee_trace_min_motion = ee_trace_min_motion
        self._net_mod.mvt1.ee_trace_min_length = ee_trace_min_length
        self._net_mod.mvt1.ee_trace_alpha = ee_trace_alpha
        self._net_mod.mvt1.ee_trace_alpha_decay = ee_trace_alpha_decay
        self._net_mod.mvt1.ee_trace_linewidth = ee_trace_linewidth
        self._net_mod.mvt1.ee_trace_arrow_length = ee_trace_arrow_length
        self._net_mod.mvt1.ee_trace_arrow_angle = ee_trace_arrow_angle
        self._net_mod.mvt1.ee_trace_train_jitter_min_px = (
            ee_trace_train_jitter_min_px
        )
        self._net_mod.mvt1.ee_trace_train_jitter_max_px = (
            ee_trace_train_jitter_max_px
        )
        self._net_mod.mvt1.enable_cotracker_trace = bool(enable_cotracker_trace)
        self._net_mod.mvt1.cotracker_trace_render_views = (
            cotracker_trace_render_views
        )
        self._net_mod.mvt1.cotracker_trace_alpha = cotracker_trace_alpha

        self.num_all_rot = self._num_rotation_classes * 3
        self._capture_mvt_img_dir = ""
        self._capture_mvt_img_every = 1
        self._capture_mvt_img_max = 0
        self._capture_mvt_img_skip = 0
        self._capture_mvt_img_seen = 0
        self._capture_mvt_img_saved = 0
        self._ee_trace_prompt_suffix = (ee_trace_prompt_suffix or "").strip()
        self._lora_lr = None if lora_lr is None else float(lora_lr)
        self._gemma_lora_lr = (
            None if gemma_lora_lr is None else float(gemma_lora_lr)
        )
        self._vision_lora_lr = (
            None if vision_lora_lr is None else float(vision_lora_lr)
        )
        self._paligemma_lr = None if paligemma_lr is None else float(paligemma_lr)
        self._vision_lr = None if vision_lr is None else float(vision_lr)
        self._action_lr = None if action_lr is None else float(action_lr)
        self._grad_accum_steps = max(1, int(grad_accum_steps))
        self._grad_accum_counter = 0
        self._grad_clip_norm = float(
            os.environ.get("BRIDGEVLA_GRAD_CLIP_NORM", "0.0")
        )
        self._optimizer_group_lrs = {}
        self._use_cosine_scheduler = bool(use_cosine_scheduler)
        self._cosine_scheduler_total_steps = max(
            0, int(cosine_scheduler_total_steps)
        )
        self._cosine_scheduler_min_lr = float(cosine_scheduler_min_lr)
        self._cosine_scheduler_action_min_lr = (
            None
            if cosine_scheduler_action_min_lr is None
            else float(cosine_scheduler_action_min_lr)
        )
        self._cosine_scheduler_paligemma_min_lr = (
            None
            if cosine_scheduler_paligemma_min_lr is None
            else float(cosine_scheduler_paligemma_min_lr)
        )
        self._cosine_scheduler_vision_min_lr = (
            None
            if cosine_scheduler_vision_min_lr is None
            else float(cosine_scheduler_vision_min_lr)
        )
        self._cosine_scheduler_gemma_lora_min_lr = (
            None
            if cosine_scheduler_gemma_lora_min_lr is None
            else float(cosine_scheduler_gemma_lora_min_lr)
        )
        self._cosine_scheduler_vision_lora_min_lr = (
            None
            if cosine_scheduler_vision_lora_min_lr is None
            else float(cosine_scheduler_vision_lora_min_lr)
        )
        self._scheduler = None
        self._last_trace_sep_state_out = None
        self._last_trace_sep_anchor_state_out = None
        self._last_trace_sep_initialized_out = None
        self._last_trace_sep_reference_features_out = None
        self._last_trace_anchor_tokens_out = None
        self._last_trace_reference_img_out = None
        self._last_trace_reference_pc_out = None
        self._last_trace_reference_img_feat_out = None
        self._gembench_episode_se3_aug_cache = {}
        self._eval_trace_sep_state_cache = {}
        self._trace_recon_loss_weight = float(
            os.environ.get("BRIDGEVLA_TRACE_MEMORY_RECON_WEIGHT", "1.0")
        )
        self._action_loss_weight = float(
            os.environ.get("BRIDGEVLA_ACTION_LOSS_WEIGHT", "1.0")
        )
        self._trace_recon_target_ratio = float(
            os.environ.get("BRIDGEVLA_TRACE_MEMORY_RECON_TARGET_RATIO", "0.0")
        )
        self._trace_recon_weight_ema = float(
            os.environ.get("BRIDGEVLA_TRACE_MEMORY_RECON_WEIGHT_EMA", "0.8")
        )
        self._trace_recon_min_weight = float(
            os.environ.get("BRIDGEVLA_TRACE_MEMORY_RECON_MIN_WEIGHT", "0.0")
        )
        self._trace_recon_max_weight = float(
            os.environ.get("BRIDGEVLA_TRACE_MEMORY_RECON_MAX_WEIGHT", "10.0")
        )
        self._trace_recon_action_loss_ema = None
        self._trace_recon_aux_loss_ema = None
        self._trace_recon_effective_weight = self._trace_recon_loss_weight
        self._trace_recon_target_cache = {}

    def configure_mvt_img_capture(
        self, output_dir="", every_n=1, max_frames=0, skip_frames=0
    ):
        self._capture_mvt_img_dir = output_dir or ""
        self._capture_mvt_img_every = max(1, int(every_n))
        self._capture_mvt_img_max = max(0, int(max_frames))
        self._capture_mvt_img_skip = max(0, int(skip_frames))
        self._capture_mvt_img_seen = 0
        self._capture_mvt_img_saved = 0
        if self._capture_mvt_img_dir:
            os.makedirs(self._capture_mvt_img_dir, exist_ok=True)

    def consume_trace_sep_state_out(self):
        state = self._last_trace_sep_state_out
        self._last_trace_sep_state_out = None
        return state

    def consume_trace_sep_anchor_state_out(self):
        state = self._last_trace_sep_anchor_state_out
        self._last_trace_sep_anchor_state_out = None
        return state

    def consume_trace_sep_initialized_out(self):
        initialized = self._last_trace_sep_initialized_out
        self._last_trace_sep_initialized_out = None
        return initialized

    def consume_trace_sep_reference_features_out(self):
        features = self._last_trace_sep_reference_features_out
        self._last_trace_sep_reference_features_out = None
        return features

    def consume_trace_anchor_tokens_out(self):
        tokens = self._last_trace_anchor_tokens_out
        self._last_trace_anchor_tokens_out = None
        return tokens

    def consume_trace_reference_img_out(self):
        img = self._last_trace_reference_img_out
        self._last_trace_reference_img_out = None
        return img

    def consume_trace_reference_pc_out(self):
        pc = self._last_trace_reference_pc_out
        self._last_trace_reference_pc_out = None
        return pc

    def consume_trace_reference_img_feat_out(self):
        img_feat = self._last_trace_reference_img_feat_out
        self._last_trace_reference_img_feat_out = None
        return img_feat

    @staticmethod
    def _clone_point_feature_list(point_feature_list, device=None, detach=False):
        if point_feature_list is None:
            return None
        cloned = []
        for item in point_feature_list:
            if item is None:
                cloned.append(None)
                continue
            tensor = item
            if not torch.is_tensor(tensor):
                tensor = torch.as_tensor(tensor)
            if detach:
                tensor = tensor.detach()
            tensor = tensor.clone()
            if device is not None:
                tensor = tensor.to(device)
            cloned.append(tensor)
        return cloned

    def _resolve_trace_reference_point_features(
        self,
        current_pc,
        current_img_feat,
        trace_reference_pc_in=None,
        trace_reference_img_feat_in=None,
    ):
        ref_pc_in = trace_reference_pc_in
        ref_img_feat_in = trace_reference_img_feat_in
        batch_size = len(current_pc)
        if not isinstance(ref_pc_in, (list, tuple)) or len(ref_pc_in) != batch_size:
            ref_pc_in = [None] * batch_size
        if not isinstance(ref_img_feat_in, (list, tuple)) or len(ref_img_feat_in) != batch_size:
            ref_img_feat_in = [None] * batch_size

        resolved_pc = []
        resolved_img_feat = []
        for idx in range(batch_size):
            ref_pc = ref_pc_in[idx]
            ref_img_feat = ref_img_feat_in[idx]
            cur_pc = current_pc[idx]
            cur_img_feat = current_img_feat[idx]
            if ref_pc is None or ref_img_feat is None:
                resolved_pc.append(cur_pc)
                resolved_img_feat.append(cur_img_feat)
                continue
            if not torch.is_tensor(ref_pc):
                ref_pc = torch.as_tensor(ref_pc, dtype=cur_pc.dtype, device=cur_pc.device)
            else:
                ref_pc = ref_pc.to(device=cur_pc.device, dtype=cur_pc.dtype)
            if not torch.is_tensor(ref_img_feat):
                ref_img_feat = torch.as_tensor(
                    ref_img_feat,
                    dtype=cur_img_feat.dtype,
                    device=cur_img_feat.device,
                )
            else:
                ref_img_feat = ref_img_feat.to(
                    device=cur_img_feat.device,
                    dtype=cur_img_feat.dtype,
                )
            if ref_pc.ndim != 2 or ref_pc.shape[-1] != cur_pc.shape[-1]:
                ref_pc = cur_pc
            if (
                ref_img_feat.ndim != 2
                or ref_img_feat.shape[-1] != cur_img_feat.shape[-1]
                or ref_img_feat.shape[0] != ref_pc.shape[0]
            ):
                ref_pc = cur_pc
                ref_img_feat = cur_img_feat
            resolved_pc.append(ref_pc)
            resolved_img_feat.append(ref_img_feat)
        return resolved_pc, resolved_img_feat

    def reset_gembench_episode_se3_aug_cache(self):
        self._gembench_episode_se3_aug_cache = {}
        self._ee_trace.reset_training_episode_cache()

    def reset_trace_recon_target_cache(self):
        self._trace_recon_target_cache = {}

    def _weighted_action_and_trace_recon_loss(self, action_loss, trace_recon_loss):
        weighted_action_loss = self._action_loss_weight * action_loss
        weighted_trace_recon_loss = None
        effective_trace_recon_weight = float(self._trace_recon_loss_weight)

        if trace_recon_loss is not None:
            if (
                self._trace_recon_target_ratio > 0.0
                and self._action_loss_weight > 0.0
            ):
                action_scalar = float(action_loss.detach().item())
                recon_scalar = float(trace_recon_loss.detach().item())
                ema = float(np.clip(self._trace_recon_weight_ema, 0.0, 0.999999))
                if self._trace_recon_action_loss_ema is None:
                    self._trace_recon_action_loss_ema = action_scalar
                else:
                    self._trace_recon_action_loss_ema = (
                        ema * self._trace_recon_action_loss_ema
                        + (1.0 - ema) * action_scalar
                    )
                if self._trace_recon_aux_loss_ema is None:
                    self._trace_recon_aux_loss_ema = recon_scalar
                else:
                    self._trace_recon_aux_loss_ema = (
                        ema * self._trace_recon_aux_loss_ema
                        + (1.0 - ema) * recon_scalar
                    )
                recon_denom = max(float(self._trace_recon_aux_loss_ema), 1e-8)
                effective_trace_recon_weight = (
                    self._trace_recon_target_ratio
                    * self._action_loss_weight
                    * float(self._trace_recon_action_loss_ema)
                    / recon_denom
                )
                effective_trace_recon_weight = float(
                    np.clip(
                        effective_trace_recon_weight,
                        self._trace_recon_min_weight,
                        self._trace_recon_max_weight,
                    )
                )
            self._trace_recon_effective_weight = effective_trace_recon_weight
            weighted_trace_recon_loss = (
                trace_recon_loss
                * trace_recon_loss.new_tensor(effective_trace_recon_weight)
            )
        else:
            self._trace_recon_effective_weight = effective_trace_recon_weight

        total_loss = weighted_action_loss
        if weighted_trace_recon_loss is not None:
            total_loss = total_loss + weighted_trace_recon_loss
        return (
            total_loss,
            weighted_action_loss,
            weighted_trace_recon_loss,
            effective_trace_recon_weight,
        )

    def _trace_memory_recon_enabled(self):
        return bool(
            getattr(self._net_mod.mvt1, "enable_trace_memory_recon", False)
        )

    def _trace_sep_enabled(self):
        return bool(getattr(self._net_mod.mvt1, "_enable_trace_sep_token", False))

    def _trace_sep_num_tokens(self):
        return max(1, int(getattr(self._net_mod.mvt1, "trace_sep_num_tokens", 1)))

    def _trace_sep_write_strides(self):
        values = getattr(self._net_mod.mvt1, "trace_sep_write_strides", None)
        if values is None:
            return (self._trace_sep_write_stride(),)
        values = [max(1, int(v)) for v in values]
        if len(values) < self._trace_sep_num_tokens():
            values.extend([values[-1]] * (self._trace_sep_num_tokens() - len(values)))
        return tuple(values[: self._trace_sep_num_tokens()])

    def _compute_trace_recon_aux_loss(self, replay_sample, out):
        if (
            not self._trace_memory_recon_enabled()
            or self._trace_recon_loss_weight <= 0.0
        ):
            return None
        pred = out.get("trace_recon_pred", None)
        current_target = out.get("trace_recon_target_current", None)
        uids = replay_sample.get("memory_episode_uid", None)
        if uids is None:
            tasks = replay_sample.get("tasks", None)
            episode_indices = self._as_int_list(
                replay_sample.get("episode_idx", None), None
            )
            if tasks is not None and episode_indices is not None:
                uids = [
                    f"{task}:{int(episode_idx)}"
                    for task, episode_idx in zip(list(tasks), episode_indices)
                ]
        if pred is None or current_target is None or uids is None:
            return None

        step_indices = self._as_int_list(
            replay_sample.get("memory_step_idx", None), None
        )
        if step_indices is None:
            step_indices = self._as_int_list(
                replay_sample.get("sample_frame", None), None
            )
        if step_indices is None:
            step_indices = self._as_int_list(
                replay_sample.get("keypoint_idx", None), None
            )
        if step_indices is None:
            return None

        valid_mask = []
        cached_targets = []
        detached_targets = current_target.detach().float().cpu()
        for batch_idx, (uid, step_idx) in enumerate(zip(list(uids), step_indices)):
            cache_key = str(uid)
            if int(step_idx) <= 0 or cache_key not in self._trace_recon_target_cache:
                self._trace_recon_target_cache[cache_key] = detached_targets[
                    batch_idx
                ].clone()
            cached_targets.append(self._trace_recon_target_cache[cache_key])
            valid_mask.append(True)

        if not any(valid_mask):
            return None

        target = torch.stack(cached_targets, dim=0).to(device=pred.device)
        valid_mask = torch.as_tensor(
            valid_mask, device=pred.device, dtype=torch.bool
        )
        pred_valid = pred[valid_mask].float()
        target_valid = target[valid_mask].float()
        token_sq_error = (pred_valid - target_valid).pow(2)
        token_sq_error = token_sq_error.reshape(
            token_sq_error.shape[0],
            token_sq_error.shape[1],
            -1,
        )
        token_sq_error = token_sq_error.mean(dim=-1)
        return token_sq_error.sum(dim=-1).mean()

    @staticmethod
    def _as_int_list(value, default=None):
        if value is None:
            return default
        try:
            return torch.as_tensor(value).view(-1).detach().cpu().tolist()
        except Exception:
            return default

    def _build_eval_trace_sep_state_inputs(self, observation, batch_size):
        if not self._trace_sep_enabled():
            return None, None, None, None, None, None, None, None, None, None, None

        state_dim = int(getattr(self._net_mod.mvt1, "trace_sep_state_dim", 64))
        full_hidden_state = bool(
            getattr(self._net_mod.mvt1, "trace_sep_full_hidden_state", False)
        )
        slot_tokens = int(getattr(self._net_mod.mvt1, "trace_sep_slot_tokens", 1))
        hidden_dim = int(
            getattr(self._net_mod.mvt1, "trace_sep_state_hidden_dim", state_dim)
        )
        num_tokens = self._trace_sep_num_tokens()
        write_strides = self._trace_sep_write_strides()
        tasks = observation.get("tasks", None)
        if isinstance(tasks, str):
            tasks = [tasks] * batch_size
        elif tasks is None:
            tasks = [""] * batch_size
        else:
            tasks = [str(task) for task in list(tasks)]

        episode_indices = self._as_int_list(observation.get("episode_idx"), None)
        if episode_indices is None:
            episode_indices = [0] * batch_size
        sample_frames = self._as_int_list(observation.get("sample_frame"), None)
        if sample_frames is None:
            sample_frames = [0] * batch_size

        state_list = []
        anchor_state_list = []
        initialized_list = []
        reference_features_list = []
        anchor_tokens_list = []
        reference_img_list = []
        reference_pc_list = []
        reference_img_feat_list = []
        reset_mask = []
        write_mask = []
        cache_keys = []
        for batch_idx in range(batch_size):
            cache_key = (str(tasks[batch_idx]), int(episode_indices[batch_idx]))
            sample_frame = int(sample_frames[batch_idx])
            should_reset = (
                sample_frame <= 0
                or cache_key not in self._eval_trace_sep_state_cache
            )
            cached_entry = self._eval_trace_sep_state_cache.get(cache_key, None)
            cached_entry = filter_trace_memory_cache(
                cached_entry, self._net_mod.trace_memory_mode
            )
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
                cached_initialized = torch.ones(num_tokens, dtype=torch.bool)
                if isinstance(cached_entry, dict) or cached_entry is None:
                    cached_initialized = torch.zeros(num_tokens, dtype=torch.bool)
            else:
                cached_initialized = torch.as_tensor(cached_initialized).view(-1).bool()
            if cached_initialized.shape[0] != num_tokens:
                if cached_initialized.shape[0] == 1:
                    cached_initialized = cached_initialized.expand(num_tokens).clone()
                else:
                    cached_initialized = cached_initialized[:num_tokens].clone()
            default_reference_features = torch.zeros(
                (256, int(getattr(self._net_mod.mvt1, "vlm_dim", 2048))),
                dtype=torch.float32,
            )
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
                    int(getattr(self._net_mod.mvt1, "_trace_anchor_flat_token_count")()),
                    int(getattr(self._net_mod.mvt1, "vlm_dim", 2048)),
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
            reference_img_channels = int(getattr(self._net_mod.mvt1, "img_feat_dim", 3))
            if bool(getattr(self._net_mod.mvt1, "add_corr", False)):
                reference_img_channels += 3
            if bool(getattr(self._net_mod.mvt1, "add_depth", False)):
                reference_img_channels += 1
            default_reference_img = torch.zeros(
                (
                    int(getattr(self._net_mod.mvt1, "num_img", len(self.cameras))),
                    reference_img_channels,
                    int(getattr(self._net_mod.mvt1, "img_size", IMAGE_SIZE)),
                    int(getattr(self._net_mod.mvt1, "img_size", IMAGE_SIZE)),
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
            reset_mask.append([bool(should_reset)] * num_tokens)
            token_write_mask = []
            for stride in write_strides:
                stride = int(stride)
                if stride <= 1:
                    token_write_mask.append((sample_frame % stride) == 0)
                else:
                    token_write_mask.append(
                        (sample_frame > 0) and ((sample_frame % stride) == 0)
                    )
            write_mask.append(token_write_mask)
            cache_keys.append(cache_key)
        return (
            torch.stack(state_list, dim=0).to(self._device),
            torch.stack(anchor_state_list, dim=0).to(self._device),
            torch.stack(initialized_list, dim=0).to(self._device),
            torch.stack(reference_features_list, dim=0).to(self._device),
            torch.stack(anchor_tokens_list, dim=0).to(self._device),
            torch.stack(reference_img_list, dim=0).to(self._device),
            self._clone_point_feature_list(reference_pc_list, device=self._device),
            self._clone_point_feature_list(reference_img_feat_list, device=self._device),
            torch.tensor(reset_mask, dtype=torch.bool, device=self._device),
            cache_keys,
            torch.tensor(write_mask, dtype=torch.bool, device=self._device),
        )

    @staticmethod
    def _trace_sep_write_stride():
        raw = os.environ.get("BRIDGEVLA_TRACE_SEP_WRITE_STRIDE", "1")
        try:
            return max(1, int(raw))
        except ValueError:
            return 1

    def _trace_reference_img_enabled(self):
        return bool(getattr(self._net_mod.mvt1, "enable_ee_trace", False))

    def _build_eval_trace_reference_img_inputs(self, observation, batch_size):
        if not self._trace_reference_img_enabled():
            return None

        tasks = observation.get("tasks", None)
        if isinstance(tasks, str):
            tasks = [tasks] * batch_size
        elif tasks is None:
            tasks = [""] * batch_size
        else:
            tasks = [str(task) for task in list(tasks)]

        episode_indices = self._as_int_list(observation.get("episode_idx"), None)
        if episode_indices is None:
            episode_indices = [0] * batch_size
        sample_frames = self._as_int_list(observation.get("sample_frame"), None)
        if sample_frames is None:
            sample_frames = [0] * batch_size

        reference_img_channels = int(getattr(self._net_mod.mvt1, "img_feat_dim", 3))
        if bool(getattr(self._net_mod.mvt1, "add_corr", False)):
            reference_img_channels += 3
        if bool(getattr(self._net_mod.mvt1, "add_depth", False)):
            reference_img_channels += 1
        default_reference_img = torch.zeros(
            (
                int(getattr(self._net_mod.mvt1, "num_img", len(self.cameras))),
                reference_img_channels,
                int(getattr(self._net_mod.mvt1, "img_size", IMAGE_SIZE)),
                int(getattr(self._net_mod.mvt1, "img_size", IMAGE_SIZE)),
            ),
            dtype=torch.float32,
        )
        reference_img_list = []
        for batch_idx in range(batch_size):
            cache_key = (str(tasks[batch_idx]), int(episode_indices[batch_idx]))
            sample_frame = int(sample_frames[batch_idx])
            cached_entry = self._eval_trace_sep_state_cache.get(cache_key, None)
            cached_reference_img = None
            if isinstance(cached_entry, dict):
                cached_reference_img = cached_entry.get("reference_img", None)
            if sample_frame <= 0 or cached_reference_img is None:
                reference_img_list.append(default_reference_img.clone())
                continue
            cached_reference_img = torch.as_tensor(
                cached_reference_img, dtype=torch.float32
            )
            if tuple(cached_reference_img.shape) != tuple(default_reference_img.shape):
                cached_reference_img = default_reference_img.clone()
            reference_img_list.append(cached_reference_img.clone())
        return torch.stack(reference_img_list, dim=0).to(self._device)

    def _update_eval_trace_sep_state_cache(
        self,
        cache_keys,
        trace_sep_state_out,
        trace_sep_anchor_state_out=None,
        trace_sep_initialized_out=None,
        trace_sep_reference_features_out=None,
        trace_anchor_tokens_out=None,
        trace_reference_img_out=None,
        trace_reference_pc_out=None,
        trace_reference_img_feat_out=None,
        write_mask=None,
    ):
        if cache_keys is None or trace_sep_state_out is None:
            return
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
            None
            if trace_reference_img_out is None
            else trace_reference_img_out.detach().cpu()
        )
        detached_reference_pc = self._clone_point_feature_list(
            trace_reference_pc_out,
            detach=True,
        )
        detached_reference_img_feat = self._clone_point_feature_list(
            trace_reference_img_feat_out,
            detach=True,
        )
        if self._net_mod.trace_memory_mode == "stage_only":
            write_mask = None
        if write_mask is not None:
            write_mask = torch.as_tensor(write_mask).detach().cpu().bool()
        for batch_idx, cache_key in enumerate(cache_keys):
            next_state = detached_states[batch_idx].clone()
            next_anchor_state = (
                torch.zeros_like(next_state)
                if detached_anchor_states is None
                else detached_anchor_states[batch_idx].clone()
            )
            next_initialized = (
                torch.ones(next_state.shape[0], dtype=torch.bool)
                if detached_initialized is None
                else detached_initialized[batch_idx].view(-1).clone()
            )
            if write_mask is not None:
                if write_mask.ndim <= 1:
                    if not bool(write_mask.view(-1)[batch_idx]):
                        continue
                else:
                    token_mask = write_mask[batch_idx].view(-1)
                    cached_entry = self._eval_trace_sep_state_cache.get(cache_key, None)
                    if cached_entry is not None:
                        cached_state = (
                            cached_entry.get("state", None)
                            if isinstance(cached_entry, dict)
                            else cached_entry
                        )
                        cached_anchor_state = (
                            cached_entry.get("anchor_state", None)
                            if isinstance(cached_entry, dict)
                            else None
                        )
                        cached_initialized = (
                            cached_entry.get("initialized", None)
                            if isinstance(cached_entry, dict)
                            else None
                        )
                        cached_state = cached_state.clone()
                        if cached_state.ndim == 1:
                            cached_state = cached_state.unsqueeze(0)
                        n = min(cached_state.shape[0], next_state.shape[0], token_mask.shape[0])
                        if n > 0:
                            keep = ~token_mask[:n]
                            next_state[:n][keep] = cached_state[:n][keep]
                        if cached_anchor_state is not None:
                            cached_anchor_state = cached_anchor_state.clone()
                            if cached_anchor_state.ndim == 1:
                                cached_anchor_state = cached_anchor_state.unsqueeze(0)
                            n = min(cached_anchor_state.shape[0], next_anchor_state.shape[0], token_mask.shape[0])
                            if n > 0:
                                keep = ~token_mask[:n]
                                next_anchor_state[:n][keep] = cached_anchor_state[:n][keep]
                        if cached_initialized is not None:
                            cached_initialized = torch.as_tensor(cached_initialized).view(-1).bool()
                            n = min(cached_initialized.shape[0], next_initialized.shape[0], token_mask.shape[0])
                            if n > 0:
                                keep = ~token_mask[:n]
                                next_initialized[:n][keep] = cached_initialized[:n][keep]
                    elif not bool(token_mask.any()):
                        continue
            self._eval_trace_sep_state_cache[cache_key] = {
                "state": next_state,
                "anchor_state": next_anchor_state,
                "initialized": next_initialized,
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
            self._eval_trace_sep_state_cache[cache_key] = filter_trace_memory_cache(
                self._eval_trace_sep_state_cache[cache_key],
                self._net_mod.trace_memory_mode,
            )

    def _update_eval_trace_reference_img_cache(
        self,
        cache_keys,
        trace_reference_img_out,
    ):
        if cache_keys is None or trace_reference_img_out is None:
            return
        detached_reference_img = trace_reference_img_out.detach().cpu()
        for batch_idx, cache_key in enumerate(cache_keys):
            cached_entry = self._eval_trace_sep_state_cache.get(cache_key, None)
            if not isinstance(cached_entry, dict):
                cached_entry = {}
            cached_entry["reference_img"] = detached_reference_img[batch_idx].clone()
            self._eval_trace_sep_state_cache[cache_key] = cached_entry

    def _extract_eval_current_gripper_open_mask(self, observation, batch_size):
        raw_threshold = os.environ.get("BRIDGEVLA_EE_TRACE_FULL_OPEN_THRESHOLD", "")
        try:
            open_threshold = (
                float(raw_threshold)
                if raw_threshold != ""
                else ee_trace_utils._DEFAULT_FULL_OPEN_GRIPPER_THRESHOLD
            )
        except ValueError:
            open_threshold = ee_trace_utils._DEFAULT_FULL_OPEN_GRIPPER_THRESHOLD
        open_threshold = max(0.0, min(1.0, open_threshold))

        def _to_batch_matrix(value):
            if value is None:
                return None
            try:
                tensor = torch.as_tensor(value).detach().cpu().float()
            except Exception:
                return None
            if tensor.numel() == 0:
                return None
            if tensor.ndim == 0:
                tensor = tensor.view(1, 1)
            elif tensor.shape[0] == batch_size:
                tensor = tensor.reshape(batch_size, -1)
            else:
                tensor = tensor.reshape(1, -1).expand(batch_size, -1)
            return tensor

        direct = _to_batch_matrix(observation.get("ee_trace_gripper_open", None))
        if direct is not None and direct.shape[1] >= 1:
            return (direct >= open_threshold).all(dim=1).to(self._device)

        gripper = _to_batch_matrix(observation.get("gripper", None))
        if gripper is not None and gripper.shape[1] >= 8:
            return (gripper[:, 7] >= open_threshold).to(self._device)

        gripper_pose = _to_batch_matrix(observation.get("gripper_pose", None))
        if gripper_pose is not None and gripper_pose.shape[1] >= 8:
            return (gripper_pose[:, 7] >= open_threshold).to(self._device)

        low_dim = _to_batch_matrix(observation.get("low_dim_state", None))
        if low_dim is not None and low_dim.shape[1] >= 1:
            if low_dim.shape[1] >= 29:
                return (low_dim[:, 21] >= open_threshold).to(self._device)
            if low_dim.shape[1] >= 8:
                return (low_dim[:, 7] >= open_threshold).to(self._device)
            return (low_dim[:, 0] >= open_threshold).to(self._device)
        return None

    def _get_gembench_episode_se3_aug_transform(
        self,
        replay_sample,
        action_gripper_pose,
    ):
        tasks = replay_sample.get("tasks", None)
        episode_indices = replay_sample.get("episode_idx", None)
        sample_frames = replay_sample.get("sample_frame", None)
        if tasks is None or episode_indices is None or sample_frames is None:
            return None

        episode_indices = (
            torch.as_tensor(episode_indices).view(-1).detach().cpu().tolist()
        )
        sample_frames = (
            torch.as_tensor(sample_frames).view(-1).detach().cpu().tolist()
        )
        bounds = torch.tensor(
            self.scene_bounds,
            device=action_gripper_pose.device,
            dtype=action_gripper_pose.dtype,
        )
        trans_aug_range = self._transform_augmentation_xyz.clone().detach().to(
            device=action_gripper_pose.device,
            dtype=action_gripper_pose.dtype,
        )
        rot_aug_range = torch.tensor(
            self._transform_augmentation_rpy,
            device=action_gripper_pose.device,
            dtype=action_gripper_pose.dtype,
        )

        batch_entries = []
        for batch_idx, (task, episode_idx, sample_frame) in enumerate(
            zip(tasks, episode_indices, sample_frames)
        ):
            cache_key = (str(task), int(episode_idx))
            should_resample = (
                int(sample_frame) <= 0
                or cache_key not in self._gembench_episode_se3_aug_cache
            )
            if should_resample:
                entry = sample_se3_aug_con_transform(
                    action_gripper_pose=action_gripper_pose[batch_idx : batch_idx + 1],
                    bounds=bounds,
                    trans_aug_range=trans_aug_range,
                    rot_aug_range=rot_aug_range,
                    ver=2,
                )
                self._gembench_episode_se3_aug_cache[cache_key] = {
                    key: value.detach().clone()
                    for key, value in entry.items()
                }
            batch_entries.append(self._gembench_episode_se3_aug_cache[cache_key])

        stacked = {}
        for key in ("trans_shift_4x4", "rot_shift_4x4", "action_gripper_4x4", "bounds"):
            stacked[key] = torch.cat([entry[key] for entry in batch_entries], dim=0)
        return stacked

    @staticmethod
    def _build_bimanual_aug_anchor_pose(left_pose, right_pose):
        anchor_pose = left_pose.clone()
        anchor_pose[:, 0:3] = 0.5 * (left_pose[:, 0:3] + right_pose[:, 0:3])
        if anchor_pose.shape[1] > 7:
            anchor_pose[:, 7] = 0.5 * (left_pose[:, 7] + right_pose[:, 7])
        return anchor_pose

    def _apply_cached_aug_transform_to_pose_batch(
        self,
        action_gripper_pose,
        aug_transform,
    ):
        if aug_transform is None:
            return action_gripper_pose[:, 0:3], action_gripper_pose[:, 3:7]

        device = action_gripper_pose.device
        dtype = action_gripper_pose.dtype
        trans_shift_4x4 = aug_transform["trans_shift_4x4"].to(device=device, dtype=dtype)
        rot_shift_4x4 = aug_transform["rot_shift_4x4"].to(device=device, dtype=dtype)
        anchor_4x4 = aug_transform["action_gripper_4x4"].to(device=device, dtype=dtype)
        _, current_action_gripper_4x4 = _build_action_gripper_4x4(
            action_gripper_pose,
            ver=2,
        )

        current_action_trans = current_action_gripper_4x4[:, 0:3, 3]
        anchor_trans = anchor_4x4[:, 0:3, 3]
        rot_shift_3x3 = rot_shift_4x4[:, :3, :3]
        trans_shift = trans_shift_4x4[:, 0:3, 3]

        perturbed_action_trans = torch.bmm(
            (current_action_trans - anchor_trans).unsqueeze(1),
            rot_shift_3x3,
        ).squeeze(1) + anchor_trans + trans_shift

        perturbed_action_rot = torch.bmm(
            rot_shift_4x4.transpose(1, 2)[:, :3, :3],
            current_action_gripper_4x4[:, :3, :3],
        )
        perturbed_action_quat_xyzw = torch.as_tensor(
            Rotation.from_matrix(
                perturbed_action_rot.detach().cpu().numpy()
            ).as_quat(),
            device=device,
            dtype=dtype,
        )
        return perturbed_action_trans, perturbed_action_quat_xyzw

    @staticmethod
    def _capture_scalar(value):
        if value is None:
            return None
        if torch.is_tensor(value):
            flat = value.detach().view(-1)
            if flat.numel() == 0:
                return None
            return int(flat[0].item())
        if isinstance(value, np.ndarray):
            flat = value.reshape(-1)
            if flat.size == 0:
                return None
            return int(flat[0])
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return None
            return RVTAgent._capture_scalar(value[0])
        try:
            return int(value)
        except Exception:
            return None

    @staticmethod
    def _capture_scalar_at(value, idx):
        if value is None:
            return None
        if torch.is_tensor(value):
            if value.numel() == 0:
                return None
            if value.ndim == 0:
                return int(value.item())
            if idx >= value.shape[0]:
                return None
            return RVTAgent._capture_scalar(value[idx])
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return None
            if value.ndim == 0:
                return int(value.item())
            if idx >= value.shape[0]:
                return None
            return RVTAgent._capture_scalar(value[idx])
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return None
            if idx >= len(value):
                return None
            return RVTAgent._capture_scalar(value[idx])
        if idx == 0:
            return RVTAgent._capture_scalar(value)
        return None

    def _maybe_capture_mvt_img(self, replay_sample, network_out=None):
        if not self._capture_mvt_img_dir or self._capture_mvt_img_max <= 0:
            return

        self._capture_mvt_img_seen += 1
        if self._capture_mvt_img_seen <= self._capture_mvt_img_skip:
            return
        post_skip_seen = self._capture_mvt_img_seen - self._capture_mvt_img_skip
        if (post_skip_seen - 1) % self._capture_mvt_img_every != 0:
            return
        if self._capture_mvt_img_saved >= self._capture_mvt_img_max:
            return

        def _annotate_capture_montage(montage, num_views):
            if montage is None or not _env_flag_enabled(
                "BRIDGEVLA_CAPTURE_MVT_AXIS_DEBUG", default=False
            ):
                return montage
            if num_views <= 0:
                return montage

            arr = np.asarray(montage)
            if arr.ndim != 3 or arr.shape[2] != 3:
                return montage

            axis_ranges = _capture_axis_ranges_from_scene_bounds(self.scene_bounds)
            view_specs = _capture_view_axis_specs(num_views)
            panel_w = arr.shape[1] // num_views
            panel_h = arr.shape[0]
            if panel_w <= 0 or panel_h <= 0:
                return montage

            annotated = Image.fromarray(arr.copy())
            draw = ImageDraw.Draw(annotated)
            margin_left = 30
            margin_bottom = 24
            margin_top = 10
            tick_len = 4
            line_color = (255, 255, 255)
            shadow_color = (0, 0, 0)

            def _shadow_text(xy, text, fill):
                x, y = xy
                for dx, dy in ((1, 1),):
                    draw.text((x + dx, y + dy), text, fill=shadow_color)
                draw.text((x, y), text, fill=fill)

            for view_idx in range(min(num_views, len(view_specs))):
                spec = view_specs[view_idx]
                x0 = view_idx * panel_w
                x1 = x0 + panel_w - 1
                y0 = 0
                y1 = panel_h - 1

                axis_x0 = x0 + margin_left
                axis_x1 = x1 - 8
                axis_y = y1 - margin_bottom
                axis_y0 = y1 - margin_bottom
                axis_y1 = y0 + margin_top

                draw.line((axis_x0, axis_y, axis_x1, axis_y), fill=line_color, width=1)
                draw.line((axis_x0, axis_y0, axis_x0, axis_y1), fill=line_color, width=1)

                h_name, h_reverse = spec["h_axis"]
                v_name, v_reverse = spec["v_axis"]
                h_labels = _capture_axis_tick_labels(axis_ranges[h_name], reverse=h_reverse)
                v_labels = _capture_axis_tick_labels(axis_ranges[v_name], reverse=v_reverse)

                h_tick_xs = [
                    axis_x0,
                    int(round((axis_x0 + axis_x1) * 0.5)),
                    axis_x1,
                ]
                v_tick_ys = [
                    axis_y0,
                    int(round((axis_y0 + axis_y1) * 0.5)),
                    axis_y1,
                ]

                for tick_x, label in zip(h_tick_xs, h_labels):
                    draw.line(
                        (tick_x, axis_y - tick_len, tick_x, axis_y + tick_len),
                        fill=line_color,
                        width=1,
                    )
                    _shadow_text((tick_x - 12, axis_y + 6), label, line_color)
                for tick_y, label in zip(v_tick_ys, v_labels):
                    draw.line(
                        (axis_x0 - tick_len, tick_y, axis_x0 + tick_len, tick_y),
                        fill=line_color,
                        width=1,
                    )
                    _shadow_text((x0 + 2, tick_y - 6), label, line_color)

                _shadow_text((axis_x1 - 18, axis_y + 6), h_name, line_color)
                _shadow_text((axis_x0 + 4, axis_y1 + 2), v_name, line_color)
                _shadow_text((x0 + 6, y0 + 4), spec["name"], line_color)

            return np.array(annotated)

        def _build_montage(img_tensor, batch_idx):
            if img_tensor is None or img_tensor.ndim != 5 or img_tensor.shape[0] == 0:
                return None
            if batch_idx >= img_tensor.shape[0]:
                return None
            rgb = img_tensor[batch_idx, :, :3]
            frames = []
            for view_idx, view in enumerate(rgb):
                arr = view.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
                arr = (arr * 255.0).astype(np.uint8)
                frames.append(arr)
                if rgb.shape[0] == 6 and view_idx == 2:
                    frames.append(np.full((arr.shape[0], 6, 3), 255, dtype=np.uint8))
            montage = np.concatenate(frames, axis=1)
            return _annotate_capture_montage(montage, int(rgb.shape[0]))

        def _capture_rgb_tensor(img_tensor):
            if not torch.is_tensor(img_tensor):
                return None
            if img_tensor.ndim != 5 or img_tensor.shape[2] < 3:
                return None
            return img_tensor[:, :, 3:6] if img_tensor.shape[2] >= 6 else img_tensor

        def _capture_rgb_tensor_list(value):
            if not isinstance(value, (list, tuple)):
                return []
            return [_capture_rgb_tensor(item) for item in value]

        stage1_img = None
        stage2_img = None
        stage2_head_imgs = []
        stage1_trace_only_img = None
        stage2_trace_only_img = None
        stage2_trace_only_head_imgs = []
        cotracker_source_img = getattr(
            self, "_latest_training_cotracker_source_views", None
        )
        if isinstance(network_out, dict):
            stage1_img = network_out.get("mvt1_input_img", None)
            if not torch.is_tensor(stage1_img):
                stage1_img = network_out.get("mvt1_ori_img", None)
            stage1_img = _capture_rgb_tensor(stage1_img)
            stage2_img = network_out.get("mvt2_input_img", None)
            if not torch.is_tensor(stage2_img):
                stage2_img = network_out.get("mvt2_ori_img", None)
            stage2_img = _capture_rgb_tensor(stage2_img)
            stage2_head_imgs = _capture_rgb_tensor_list(
                network_out.get("mvt2_input_img_heads", None)
            )
            if not any(torch.is_tensor(item) for item in stage2_head_imgs):
                stage2_head_imgs = _capture_rgb_tensor_list(
                    network_out.get("mvt2_ori_img_heads", None)
                )

            stage1_trace_only_img = network_out.get("mvt1_trace_img", None)
            stage1_trace_only_img = _capture_rgb_tensor(stage1_trace_only_img)

            stage2_trace_only_img = network_out.get("mvt2_trace_img", None)
            stage2_trace_only_img = _capture_rgb_tensor(stage2_trace_only_img)
            stage2_trace_only_head_imgs = _capture_rgb_tensor_list(
                network_out.get("mvt2_trace_img_heads", None)
            )

        if stage1_img is None:
            mvt_img = getattr(self._net_mod.mvt1, "img", None)
            if torch.is_tensor(mvt_img):
                stage1_img = mvt_img[:, :, :3] if mvt_img.shape[2] >= 3 else mvt_img

        batch_size_candidates = []
        for tensor in (
            stage1_img,
            stage2_img,
            stage1_trace_only_img,
            stage2_trace_only_img,
            cotracker_source_img,
        ):
            if torch.is_tensor(tensor) and tensor.ndim >= 1:
                batch_size_candidates.append(int(tensor.shape[0]))
        for tensor_list in (stage2_head_imgs, stage2_trace_only_head_imgs):
            for tensor in tensor_list:
                if torch.is_tensor(tensor) and tensor.ndim >= 1:
                    batch_size_candidates.append(int(tensor.shape[0]))
        for meta_key in ("episode_idx", "sample_frame"):
            meta_value = replay_sample.get(meta_key) if isinstance(replay_sample, dict) else None
            if torch.is_tensor(meta_value) and meta_value.ndim >= 1:
                batch_size_candidates.append(int(meta_value.shape[0]))
            elif isinstance(meta_value, np.ndarray) and meta_value.ndim >= 1:
                batch_size_candidates.append(int(meta_value.shape[0]))
            elif isinstance(meta_value, (list, tuple)):
                batch_size_candidates.append(len(meta_value))
        batch_size = max(batch_size_candidates) if batch_size_candidates else 0
        if batch_size <= 0:
            return
        for batch_idx in range(batch_size):
            if self._capture_mvt_img_saved >= self._capture_mvt_img_max:
                break

            stage1_montage = _build_montage(stage1_img, batch_idx)
            stage2_montage = _build_montage(stage2_img, batch_idx)
            stage2_head_montages = [
                _build_montage(img_tensor, batch_idx)
                for img_tensor in stage2_head_imgs
            ]
            stage1_trace_only_montage = _build_montage(stage1_trace_only_img, batch_idx)
            stage2_trace_only_montage = _build_montage(stage2_trace_only_img, batch_idx)
            stage2_trace_only_head_montages = [
                _build_montage(img_tensor, batch_idx)
                for img_tensor in stage2_trace_only_head_imgs
            ]
            cotracker_source_montage = _build_montage(cotracker_source_img, batch_idx)
            cotracker_source_diff_montage = None
            if torch.is_tensor(stage1_img) and torch.is_tensor(cotracker_source_img):
                if (
                    batch_idx < stage1_img.shape[0]
                    and batch_idx < cotracker_source_img.shape[0]
                ):
                    stage1_rgb = stage1_img[batch_idx : batch_idx + 1, :, :3]
                    source_rgb = cotracker_source_img[batch_idx : batch_idx + 1, :, :3]
                    if stage1_rgb.shape == source_rgb.shape:
                        diff = (stage1_rgb - source_rgb).abs()
                        max_val = diff.max()
                        if torch.isfinite(max_val) and float(max_val.item()) > 0:
                            diff = diff / max_val
                        cotracker_source_diff_montage = _build_montage(diff, 0)
            if (
                stage1_montage is None
                and stage2_montage is None
                and not any(item is not None for item in stage2_head_montages)
                and stage1_trace_only_montage is None
                and stage2_trace_only_montage is None
                and not any(
                    item is not None for item in stage2_trace_only_head_montages
                )
                and cotracker_source_montage is None
                and cotracker_source_diff_montage is None
            ):
                continue

            episode_idx = self._capture_scalar_at(
                replay_sample.get("episode_idx"), batch_idx
            )
            sample_frame = self._capture_scalar_at(
                replay_sample.get("sample_frame"), batch_idx
            )
            episode_dir = self._capture_mvt_img_dir
            if episode_idx is None:
                misc = replay_sample.get("misc") if isinstance(replay_sample, dict) else None
                if isinstance(misc, dict):
                    episode_idx = self._capture_scalar_at(misc.get("episode_idx"), batch_idx)
                    if sample_frame is None:
                        sample_frame = self._capture_scalar_at(
                            misc.get("sample_frame"), batch_idx
                        )

            if episode_idx is not None:
                episode_dir = os.path.join(
                    self._capture_mvt_img_dir, f"episode_{int(episode_idx):03d}"
                )
                os.makedirs(episode_dir, exist_ok=True)

            filename = (
                f"mvt_img_{self._capture_mvt_img_saved:05d}"
                f"_ep{episode_idx if episode_idx is not None else 'na'}"
                f"_sf{sample_frame if sample_frame is not None else 'na'}.png"
            )
            if stage1_montage is not None:
                Image.fromarray(stage1_montage).save(
                    os.path.join(episode_dir, f"stage1_{filename}")
                )
            if stage2_montage is not None:
                Image.fromarray(stage2_montage).save(
                    os.path.join(episode_dir, f"stage2_{filename}")
                )
            for head_idx, head_montage in enumerate(stage2_head_montages):
                if head_montage is not None:
                    Image.fromarray(head_montage).save(
                        os.path.join(episode_dir, f"stage2_head{head_idx}_{filename}")
                    )
            if stage1_trace_only_montage is not None:
                Image.fromarray(stage1_trace_only_montage).save(
                    os.path.join(episode_dir, f"stage1_trace_{filename}")
                )
            if stage2_trace_only_montage is not None:
                Image.fromarray(stage2_trace_only_montage).save(
                    os.path.join(episode_dir, f"stage2_trace_{filename}")
                )
            for head_idx, head_montage in enumerate(stage2_trace_only_head_montages):
                if head_montage is not None:
                    Image.fromarray(head_montage).save(
                        os.path.join(
                            episode_dir, f"stage2_head{head_idx}_trace_{filename}"
                        )
                    )
            if cotracker_source_montage is not None:
                Image.fromarray(cotracker_source_montage).save(
                    os.path.join(episode_dir, f"cotracker_source_{filename}")
                )
            if cotracker_source_diff_montage is not None:
                Image.fromarray(cotracker_source_diff_montage).save(
                    os.path.join(episode_dir, f"cotracker_source_diff_{filename}")
                )
            self._capture_mvt_img_saved += 1

    def set_ee_trace_train_data_root(self, data_root):
        self._ee_trace.set_training_data_root(data_root)
        self._cotracker_trace.set_training_data_root(data_root)

    def set_cotracker_trace_train_data_root(self, data_root):
        self._cotracker_trace.set_training_data_root(data_root)

    @torch.no_grad()
    def update_eval_cotracker_runtime(self, observation, step):
        if not getattr(self._cotracker_trace, "enabled", False):
            self._latest_eval_cotracker_trace_overlays = None
            return None
        obs, pcd = rlbench_utils._preprocess_inputs(observation, self.cameras)
        pc, img_feat = rvt_utils.get_pc_img_feat(obs, pcd)
        pc = _ensure_runtime_pointcloud_float32(pc)
        pc, img_feat = rvt_utils.move_pc_in_bound(
            pc, img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
        )
        pc = [
            mvt_utils.place_pc_in_cube(
                _pc,
                with_mean_or_bounds=self._place_with_mean,
                scene_bounds=None if self._place_with_mean else self.scene_bounds,
            )[0]
            for _pc in pc
        ]
        rendered_views = self._cotracker_trace.render_projected_views_from_pc_img_feat(
            pc=pc,
            img_feat=img_feat,
            renderer=self._net_mod.renderer,
            image_size=self._net_mod.img_size,
        )
        overlays = self._cotracker_trace.build_eval_overlays(
            observation=observation,
            step=step,
            num_img=self._net_mod.num_img,
            image_size=self._net_mod.img_size,
            device=self._device,
            dtype=torch.float32,
            rendered_views=rendered_views,
        )
        self._latest_eval_cotracker_trace_overlays = overlays
        return overlays

    def _get_training_cotracker_trace_overlays(self, replay_sample, aug_transform=None):
        if not getattr(self._cotracker_trace, "enabled", False):
            self._latest_training_cotracker_source_views = None
            return None
        tasks = replay_sample.get("tasks", None)
        if tasks is None:
            self._latest_training_cotracker_source_views = None
            return None
        overlays = self._cotracker_trace.build_training_overlays(
            tasks=tasks,
            replay_sample=replay_sample,
            num_img=self._net_mod.num_img,
            image_size=self._net_mod.img_size,
            device=self._device,
            dtype=torch.float32,
            renderer=self._net_mod.renderer,
            scene_bounds=self.scene_bounds,
            place_with_mean=self._place_with_mean,
            aug_transform=aug_transform,
        )
        self._latest_training_cotracker_source_views = (
            self._cotracker_trace.get_last_training_source_batch()
        )
        return overlays

    def _get_eval_cotracker_trace_overlays(
        self, observation, step, pc=None, img_feat=None
    ):
        if not getattr(self._cotracker_trace, "enabled", False):
            return None
        cached = getattr(self, "_latest_eval_cotracker_trace_overlays", None)
        if cached is not None:
            return cached
        rendered_views = None
        if pc is not None and img_feat is not None:
            rendered_views = self._cotracker_trace.render_projected_views_from_pc_img_feat(
                pc=pc,
                img_feat=img_feat,
                renderer=self._net_mod.renderer,
                image_size=self._net_mod.img_size,
            )
        return self._cotracker_trace.build_eval_overlays(
            observation=observation,
            step=step,
            num_img=self._net_mod.num_img,
            image_size=self._net_mod.img_size,
            device=self._device,
            dtype=torch.float32,
            rendered_views=rendered_views,
        )

    def _format_language_goal(self, language_goal):
        if (
            os.environ.get("BRIDGEVLA_TRACE_LANGUAGE_PROMPT", "0").strip().lower()
            not in {"1", "true", "yes"}
        ):
            return language_goal

        attention_mode = os.environ.get(
            "BRIDGEVLA_TRACE_ATTENTION_MODE", ""
        ).strip().lower()
        use_grouped_prompt = attention_mode in {
            "pair",
            "paired",
            "paired_trace",
            "orig_trace_pair",
            "groupattention",
            "group_attention",
            "grouped_attention",
        }
        if not use_grouped_prompt:
            use_grouped_prompt = (
                os.environ.get("BRIDGEVLA_ENABLE_TRACE_MEMORY_TOKEN", "0")
                .strip()
                .lower()
                not in {"1", "true", "yes", "on"}
            )

        formatted = []
        for batch_item in language_goal:
            goal_text = None
            if (
                isinstance(batch_item, list)
                and len(batch_item) > 0
                and isinstance(batch_item[0], list)
                and len(batch_item[0]) > 0
                and isinstance(batch_item[0][0], str)
            ):
                goal_text = batch_item[0][0]
            elif isinstance(batch_item, str):
                goal_text = batch_item

            if goal_text is None:
                formatted.append(batch_item)
                continue

            if (
                "separated by a special separator token" in goal_text
                or "two aligned image groups" in goal_text
            ):
                formatted.append([[goal_text]])
                continue

            if use_grouped_prompt:
                goal_text = TRACEVLA_GROUPED_PROMPT_TEMPLATE.format(goal=goal_text)
            else:
                goal_text = TRACEVLA_PROMPT_TEMPLATE.format(goal=goal_text)
            formatted.append([[goal_text]])
        return formatted

        return language_goal

    def _get_training_ee_trace_points(self, replay_sample, pc, aug_transform=None):
        return self._ee_trace.build_training_traces(
            tasks=replay_sample["tasks"],
            replay_sample=replay_sample,
            pcs=pc,
            place_with_mean=self._place_with_mean,
            scene_bounds=self.scene_bounds,
            aug_transform=aug_transform,
        )

    def _get_training_trace_reference_point_features(
        self, replay_sample, cameras, aug_transform=None
    ):
        """Load and preprocess each sample's episode-frame-0 trace reference.

        The trace raster and the trajectory points must share one cube
        transform. The caller therefore receives the frame-0 point cloud in
        post-augmentation, post-bounds coordinates and places it into the
        current forward's cube after the current point cloud is filtered.
        """
        if not _env_flag_enabled("BRIDGEVLA_EE_TRACE_REFERENCE_FRAME0", False):
            return None, None

        reference_sample = {}
        for cam in cameras:
            key = f"trace_reference_{cam}"
            if key not in replay_sample:
                raise RuntimeError(
                    "Frame-0 trace reference is enabled, but the replay sample "
                    f"does not contain {key!r}."
                )
            reference_sample[cam] = replay_sample[key]

        ref_obs, ref_pcd = gembench_utils._preprocess_inputs_gembench(
            reference_sample, cameras
        )
        ref_pc, ref_img_feat = rvt_utils.get_pc_img_feat(ref_obs, ref_pcd)
        ref_pc = _ensure_runtime_pointcloud_float32(ref_pc)

        if aug_transform is not None:
            ref_pc = perturb_se3(
                ref_pc,
                aug_transform["trans_shift_4x4"].to(
                    device=ref_pc.device, dtype=ref_pc.dtype
                ),
                aug_transform["rot_shift_4x4"].to(
                    device=ref_pc.device, dtype=ref_pc.dtype
                ),
                aug_transform["action_gripper_4x4"].to(
                    device=ref_pc.device, dtype=ref_pc.dtype
                ),
                aug_transform["bounds"].to(
                    device=ref_pc.device, dtype=ref_pc.dtype
                ),
            )

        ref_pc, ref_img_feat = rvt_utils.move_pc_in_bound(
            ref_pc,
            ref_img_feat,
            self.scene_bounds,
            no_op=not self.move_pc_in_bound,
        )
        if torch.is_tensor(ref_pc):
            ref_pc = [ref_pc[idx] for idx in range(ref_pc.shape[0])]
            ref_img_feat = [
                ref_img_feat[idx] for idx in range(ref_img_feat.shape[0])
            ]
        return ref_pc, ref_img_feat

    def _place_trace_reference_in_current_cube(
        self, current_pc, reference_pc
    ):
        if reference_pc is None:
            return None
        placed = []
        for current, reference in zip(current_pc, reference_pc):
            if reference is None or reference.numel() == 0:
                placed.append(None)
                continue
            reference_cube, _ = mvt_utils.place_pc_in_cube(
                current,
                app_pc=reference,
                with_mean_or_bounds=self._place_with_mean,
                scene_bounds=None
                if self._place_with_mean
                else self.scene_bounds,
            )
            placed.append(reference_cube)
        return placed

    def _get_eval_ee_trace_points(self, observation, pc, step):
        return self._ee_trace.build_eval_traces(
            observation=observation,
            pcs=pc,
            place_with_mean=self._place_with_mean,
            scene_bounds=self.scene_bounds,
            step=step,
        )

    def _refresh_optimizer_group_lrs(self):
        if not hasattr(self, "_optimizer") or self._optimizer is None:
            return
        refreshed = {}
        for group in self._optimizer.param_groups:
            group_name = group.get("group_name", None)
            if group_name == "action":
                refreshed["action_lr"] = float(group["lr"])
            elif group_name == "paligemma":
                refreshed["paligemma_lr"] = float(group["lr"])
            elif group_name == "vision":
                refreshed["vision_lr"] = float(group["lr"])
            elif group_name == "gemma_lora":
                refreshed["gemma_lora_lr"] = float(group["lr"])
            elif group_name == "vision_lora":
                refreshed["vision_lora_lr"] = float(group["lr"])
        self._optimizer_group_lrs.update(refreshed)

    def _optimizer_step(self):
        if getattr(self, "_disable_param_update", False):
            self._refresh_optimizer_group_lrs()
            self._optimizer_stepped = True
            return
        if self._grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                self._network.parameters(), self._grad_clip_norm
            )
        self._optimizer.step()
        if self._scheduler is not None:
            self._scheduler.step()
        self._refresh_optimizer_group_lrs()

        self._optimizer_stepped = True

    def consume_optimizer_step_flag(self):
        stepped = bool(getattr(self, "_optimizer_stepped", False))
        self._optimizer_stepped = False
        return stepped

    def build(
        self,
        training: bool,
        device: torch.device = None,
        use_cosine_scheduler: bool = None,
        cosine_scheduler_total_steps: int = None,
        cosine_scheduler_min_lr: float = None,
        cosine_scheduler_action_min_lr: float = None,
        cosine_scheduler_paligemma_min_lr: float = None,
        cosine_scheduler_vision_min_lr: float = None,
        cosine_scheduler_gemma_lora_min_lr: float = None,
        cosine_scheduler_vision_lora_min_lr: float = None,
    ):
        self._training = training
        self._device = device
        if use_cosine_scheduler is not None:
            self._use_cosine_scheduler = bool(use_cosine_scheduler)
        if cosine_scheduler_total_steps is not None:
            self._cosine_scheduler_total_steps = max(
                0, int(cosine_scheduler_total_steps)
            )
        if cosine_scheduler_min_lr is not None:
            self._cosine_scheduler_min_lr = float(cosine_scheduler_min_lr)
        if cosine_scheduler_action_min_lr is not None:
            self._cosine_scheduler_action_min_lr = float(
                cosine_scheduler_action_min_lr
            )
        if cosine_scheduler_paligemma_min_lr is not None:
            self._cosine_scheduler_paligemma_min_lr = float(
                cosine_scheduler_paligemma_min_lr
            )
        if cosine_scheduler_vision_min_lr is not None:
            self._cosine_scheduler_vision_min_lr = float(
                cosine_scheduler_vision_min_lr
            )
        if cosine_scheduler_gemma_lora_min_lr is not None:
            self._cosine_scheduler_gemma_lora_min_lr = float(
                cosine_scheduler_gemma_lora_min_lr
            )
        if cosine_scheduler_vision_lora_min_lr is not None:
            self._cosine_scheduler_vision_lora_min_lr = float(
                cosine_scheduler_vision_lora_min_lr
            )
        # Keep the historical optimizer grouping stable across phase switches.
        # The hidden-state action path never uses ``lm_head``; it is the one
        # permanently frozen parameter set that must stay out of the optimizer
        # so old real-robot checkpoints can restore their AdamW groups.  Other
        # frozen parameters remain in their historical groups and carry no
        # gradient, preserving checkpoint compatibility.
        heatmap_probe = getattr(self._net_mod.mvt1, "memory_heatmap_probe", None)
        position_probe = getattr(self._net_mod.mvt1, "memory_position_probe", None)
        if heatmap_probe is not None or position_probe is not None:
            # Probe runs are diagnostic heads. Keep the BridgeVLA/VLM trunk
            # frozen so the result measures decodability, not fine-tuning.
            for param in self._network.parameters():
                param.requires_grad_(False)
            for probe in (heatmap_probe, position_probe):
                if probe is not None:
                    probe.requires_grad_(True)
        named_params = list(self._network.named_parameters())
        gemma_lora_params = []
        gemma_lora_param_names = []
        vision_lora_params = []
        vision_lora_param_names = []
        paligemma_params = []
        paligemma_param_names = []
        vision_params = []
        vision_param_names = []
        action_params = []
        action_param_names = []
        for name, param in named_params:
            if (
                (
                    getattr(self._net_mod.mvt1, "memory_position_probe", None) is not None
                    or getattr(self._net_mod.mvt1, "memory_heatmap_probe", None) is not None
                )
                and not param.requires_grad
            ):
                continue
            if "lm_head" in name:
                continue
            if "lora_" in name and (
                ("vision_tower" in name) or ("multi_modal_projector" in name)
            ):
                vision_lora_params.append(param)
                vision_lora_param_names.append(name)
            elif "lora_" in name:
                gemma_lora_params.append(param)
                gemma_lora_param_names.append(name)
            elif "vision_tower" in name or "multi_modal_projector" in name:
                vision_params.append(param)
                vision_param_names.append(name)
            elif any(
                token in name
                for token in (
                    "language_model",
                    "lm_head",
                    "embed_tokens",
                )
            ):
                paligemma_params.append(param)
                paligemma_param_names.append(name)
            else:
                action_params.append(param)
                action_param_names.append(name)

        param_groups = []
        self._optimizer_group_lrs = {}

        action_lr = self._action_lr if self._action_lr is not None else self._lr
        paligemma_lr = (
            self._paligemma_lr if self._paligemma_lr is not None else action_lr
        )
        vision_lr = self._vision_lr if self._vision_lr is not None else paligemma_lr
        default_lora_lr = self._lora_lr if self._lora_lr is not None else self._lr
        gemma_lora_lr = (
            self._gemma_lora_lr if self._gemma_lora_lr is not None else default_lora_lr
        )
        vision_lora_lr = (
            self._vision_lora_lr
            if self._vision_lora_lr is not None
            else gemma_lora_lr
        )

        if len(action_params) > 0:
            param_groups.append(
                {
                    "params": action_params,
                    "lr": action_lr,
                    "group_name": "action",
                    "param_names": action_param_names,
                }
            )
            self._optimizer_group_lrs["action_lr"] = float(action_lr)

        if len(paligemma_params) > 0:
            param_groups.append(
                {
                    "params": paligemma_params,
                    "lr": paligemma_lr,
                    "group_name": "paligemma",
                    "param_names": paligemma_param_names,
                }
            )
            self._optimizer_group_lrs["paligemma_lr"] = float(paligemma_lr)

        if len(vision_params) > 0:
            param_groups.append(
                {
                    "params": vision_params,
                    "lr": vision_lr,
                    "group_name": "vision",
                    "param_names": vision_param_names,
                }
            )
            self._optimizer_group_lrs["vision_lr"] = float(vision_lr)

        if len(gemma_lora_params) > 0:
            param_groups.append(
                {
                    "params": gemma_lora_params,
                    "lr": gemma_lora_lr,
                    "group_name": "gemma_lora",
                    "param_names": gemma_lora_param_names,
                }
            )
            self._optimizer_group_lrs["gemma_lora_lr"] = float(gemma_lora_lr)

        if len(vision_lora_params) > 0:
            param_groups.append(
                {
                    "params": vision_lora_params,
                    "lr": vision_lora_lr,
                    "group_name": "vision_lora",
                    "param_names": vision_lora_param_names,
                }
            )
            self._optimizer_group_lrs["vision_lora_lr"] = float(vision_lora_lr)

        optimizer_type = str(self._optimizer_type).strip().lower()
        if optimizer_type == "adam":
            optimizer_cls = torch.optim.Adam
        elif optimizer_type == "adamw":
            optimizer_cls = torch.optim.AdamW
        else:
            raise ValueError(
                f"Unknown optimizer type {self._optimizer_type!r}; "
                "expected 'adam' or 'adamw'."
            )

        self._optimizer = optimizer_cls(
            param_groups,
            weight_decay=self._lambda_weight_l2,
            foreach=False,
        )
        self._optimizer.zero_grad(set_to_none=True)
        self._grad_accum_counter = 0
        self._optimizer_stepped = False
        self._scheduler = None
        if (
            self._training
            and self._use_cosine_scheduler
            and self._cosine_scheduler_total_steps > 0
        ):
            group_specific_min_lr = {
                "action": self._cosine_scheduler_action_min_lr,
                "paligemma": self._cosine_scheduler_paligemma_min_lr,
                "vision": self._cosine_scheduler_vision_min_lr,
                "gemma_lora": self._cosine_scheduler_gemma_lora_min_lr,
                "vision_lora": self._cosine_scheduler_vision_lora_min_lr,
            }
            scheduler_eta_mins = []
            for group in param_groups:
                group_lr = float(group["lr"])
                requested_min = group_specific_min_lr.get(
                    group.get("group_name", ""),
                    None,
                )
                if requested_min is None:
                    requested_min = self._cosine_scheduler_min_lr
                scheduler_eta_mins.append(min(group_lr, float(requested_min)))
            self._scheduler = GroupedCosineAnnealingLR(
                self._optimizer,
                T_max=self._cosine_scheduler_total_steps,
                eta_mins=scheduler_eta_mins,
            )
        self._refresh_optimizer_group_lrs()
        print(
            "Optimizer groups:",
            {
                "optimizer": type(self._optimizer).__name__,
                "action_params": sum(p.numel() for p in action_params),
                "paligemma_params": sum(p.numel() for p in paligemma_params),
                "vision_params": sum(p.numel() for p in vision_params),
                "gemma_lora_params": sum(p.numel() for p in gemma_lora_params),
                "vision_lora_params": sum(p.numel() for p in vision_lora_params),
                "action_lr": self._optimizer_group_lrs.get("action_lr", None),
                "paligemma_lr": self._optimizer_group_lrs.get(
                    "paligemma_lr", None
                ),
                "vision_lr": self._optimizer_group_lrs.get("vision_lr", None),
                "gemma_lora_lr": self._optimizer_group_lrs.get(
                    "gemma_lora_lr", None
                ),
                "vision_lora_lr": self._optimizer_group_lrs.get(
                    "vision_lora_lr", None
                ),
            },
        )
        if self._scheduler is not None:
            print(
                "Enabled cosine scheduler:",
                {
                    "total_steps": self._cosine_scheduler_total_steps,
                    "global_min_lr": self._cosine_scheduler_min_lr,
                    "action_min_lr": self._cosine_scheduler_action_min_lr,
                    "paligemma_min_lr": self._cosine_scheduler_paligemma_min_lr,
                    "vision_min_lr": self._cosine_scheduler_vision_min_lr,
                    "gemma_lora_min_lr": self._cosine_scheduler_gemma_lora_min_lr,
                    "vision_lora_min_lr": self._cosine_scheduler_vision_lora_min_lr,
                },
            )

    def finalize_gradient_accumulation(self):
        if self._grad_accum_steps <= 1:
            return
        if self._grad_accum_counter % self._grad_accum_steps == 0:
            return
        self._optimizer_step()
        self._optimizer.zero_grad(set_to_none=True)
        self._grad_accum_counter = 0

    def _optimizer_group_signature(self):
        optimizer = getattr(self, "_optimizer", None)
        if optimizer is None:
            return []
        signature = []
        for group in optimizer.param_groups:
            signature.append(
                {
                    "group_name": str(group.get("group_name", "")),
                    "num_params": int(len(group.get("params", []))),
                    "param_names": list(group.get("param_names", [])),
                }
            )
        return signature

    @staticmethod
    def _move_optimizer_state_to_device(optimizer, device):
        if optimizer is None or device is None:
            return
        for state in optimizer.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device=device)

    def get_training_state(self):
        optimizer = getattr(self, "_optimizer", None)
        scheduler = getattr(self, "_scheduler", None)
        training_state = {
            "version": 1,
            "grad_accum_counter": int(getattr(self, "_grad_accum_counter", 0)),
            "grad_accum_steps": int(getattr(self, "_grad_accum_steps", 1)),
            "trace_recon_action_loss_ema": self._trace_recon_action_loss_ema,
            "trace_recon_aux_loss_ema": self._trace_recon_aux_loss_ema,
            "trace_recon_effective_weight": self._trace_recon_effective_weight,
        }
        if optimizer is not None:
            training_state["optimizer_state"] = optimizer.state_dict()
            training_state["optimizer_group_signature"] = (
                self._optimizer_group_signature()
            )
        if scheduler is not None:
            training_state["scheduler_state"] = scheduler.state_dict()
        return training_state

    def load_training_state(self, training_state):
        summary = {
            "optimizer_restored": False,
            "scheduler_restored": False,
            "grad_accum_restored": False,
            "trace_recon_ema_restored": False,
            "optimizer_skip_reason": "",
            "scheduler_skip_reason": "",
        }
        if not training_state:
            summary["optimizer_skip_reason"] = "missing_training_state"
            summary["scheduler_skip_reason"] = "missing_training_state"
            return summary

        optimizer = getattr(self, "_optimizer", None)
        saved_optimizer_state = training_state.get("optimizer_state", None)
        saved_group_signature = training_state.get("optimizer_group_signature", None)
        current_group_signature = self._optimizer_group_signature()
        optimizer_compatible = True
        if (
            saved_optimizer_state is not None
            and saved_group_signature is not None
            and current_group_signature != saved_group_signature
        ):
            optimizer_compatible = False
            summary["optimizer_skip_reason"] = (
                "optimizer_group_signature_mismatch"
            )

        if optimizer is not None and saved_optimizer_state is not None and optimizer_compatible:
            try:
                optimizer.load_state_dict(saved_optimizer_state)
                self._move_optimizer_state_to_device(optimizer, self._device)
                summary["optimizer_restored"] = True
            except Exception as exc:
                summary["optimizer_skip_reason"] = f"optimizer_load_failed: {exc}"
        elif optimizer is None:
            summary["optimizer_skip_reason"] = "optimizer_not_built"
        elif saved_optimizer_state is None and summary["optimizer_skip_reason"] == "":
            summary["optimizer_skip_reason"] = "optimizer_state_missing"

        scheduler = getattr(self, "_scheduler", None)
        saved_scheduler_state = training_state.get("scheduler_state", None)
        if scheduler is not None and saved_scheduler_state is not None:
            if summary["optimizer_restored"] or saved_optimizer_state is None:
                try:
                    scheduler.load_state_dict(saved_scheduler_state)
                    summary["scheduler_restored"] = True
                except Exception as exc:
                    summary["scheduler_skip_reason"] = (
                        f"scheduler_load_failed: {exc}"
                    )
            else:
                summary["scheduler_skip_reason"] = "optimizer_not_restored"
        elif scheduler is None:
            summary["scheduler_skip_reason"] = "scheduler_not_built"
        else:
            summary["scheduler_skip_reason"] = "scheduler_state_missing"

        saved_grad_accum_steps = training_state.get("grad_accum_steps", None)
        if (
            saved_grad_accum_steps is None
            or int(saved_grad_accum_steps) == int(self._grad_accum_steps)
        ):
            self._grad_accum_counter = int(
                training_state.get("grad_accum_counter", 0)
            )
            summary["grad_accum_restored"] = True

        self._trace_recon_action_loss_ema = training_state.get(
            "trace_recon_action_loss_ema",
            self._trace_recon_action_loss_ema,
        )
        self._trace_recon_aux_loss_ema = training_state.get(
            "trace_recon_aux_loss_ema",
            self._trace_recon_aux_loss_ema,
        )
        self._trace_recon_effective_weight = training_state.get(
            "trace_recon_effective_weight",
            self._trace_recon_effective_weight,
        )
        summary["trace_recon_ema_restored"] = True

        self._optimizer_stepped = False
        self._refresh_optimizer_group_lrs()
        return summary


    def _get_one_hot_expert_actions(
        self,
        batch_size,
        action_rot,
        action_grip,
        action_ignore_collisions,
        device,
    ):
        """_get_one_hot_expert_actions.

        :param batch_size: int
        :param action_rot: np.array of shape (bs, 4), quternion xyzw format
        :param action_grip: torch.tensor of shape (bs)
        :param action_ignore_collisions: torch.tensor of shape (bs)
        :param device:
        """
        bs = batch_size
        assert action_rot.shape == (bs, 4)
        assert action_grip.shape == (bs,), (action_grip, bs)

        action_rot_x_one_hot = torch.zeros(
            (bs, self._num_rotation_classes), dtype=int, device=device
        )
        action_rot_y_one_hot = torch.zeros(
            (bs, self._num_rotation_classes), dtype=int, device=device
        )
        action_rot_z_one_hot = torch.zeros(
            (bs, self._num_rotation_classes), dtype=int, device=device
        )
        action_grip_one_hot = torch.zeros((bs, 2), dtype=int, device=device)
        action_collision_one_hot = torch.zeros((bs, 2), dtype=int, device=device)

        # fill one-hots
        for b in range(bs):
            gt_rot = action_rot[b]
            gt_rot = aug_utils.quaternion_to_discrete_euler(
                gt_rot, self._rotation_resolution
            )
            action_rot_x_one_hot[b, gt_rot[0]] = 1
            action_rot_y_one_hot[b, gt_rot[1]] = 1
            action_rot_z_one_hot[b, gt_rot[2]] = 1

            # grip
            gt_grip = action_grip[b]
            action_grip_one_hot[b, gt_grip] = 1

            # ignore collision
            gt_ignore_collisions = action_ignore_collisions[b, :]
            action_collision_one_hot[b, gt_ignore_collisions[0]] = 1

        return (
            action_rot_x_one_hot,
            action_rot_y_one_hot,
            action_rot_z_one_hot,
            action_grip_one_hot,
            action_collision_one_hot,
        )

    @staticmethod
    def _select_action_head_output(out, head_idx=0):
        head_outputs = out.get("head_outputs", None)
        if head_outputs is None:
            return out
        return head_outputs[head_idx]


    def get_q(self, out, dims, only_pred=False, get_q_trans=True, head_idx=0):
        """
        :param out: output of mvt
        :param dims: tensor dimensions (bs, nc, h, w)
        :param only_pred: some speedupds if the q values are meant only for
            prediction
        :return: tuple of trans_q, rot_q, grip_q and coll_q that is used for
            training and preduction
        """
        bs, nc, h, w = dims
        assert isinstance(only_pred, bool)
        head_out = self._select_action_head_output(out, head_idx=head_idx)

        if get_q_trans:
            pts = None
            # (bs, h*w, nc)
            q_trans = head_out["trans"].view(bs, nc, h * w).transpose(1, 2)
            if not only_pred:
                q_trans = q_trans.clone()

            # if two stages, we concatenate the q_trans, and replace all other
            if self.stage_two:
                head_out_stage_two = self._select_action_head_output(
                    out["mvt2"],
                    head_idx=head_idx,
                )
                q_trans2 = head_out_stage_two["trans"].view(bs, nc, h * w).transpose(1, 2)
                if not only_pred:
                    q_trans2 = q_trans2.clone()
                q_trans = torch.cat((q_trans, q_trans2), dim=2)
                head_out = head_out_stage_two
        else:
            pts = None
            q_trans = None
            if self.stage_two:
                head_out = self._select_action_head_output(
                    out["mvt2"],
                    head_idx=head_idx,
                )

        if self.rot_ver == 0:
            # (bs, 218)
            rot_q = head_out["feat"].view(bs, -1)[:, 0 : self.num_all_rot]
            grip_q = head_out["feat"].view(bs, -1)[
                :,
                self.num_all_rot : self.num_all_rot + 2,
            ]
            # (bs, 2)
            collision_q = head_out["feat"].view(bs, -1)[
                :, self.num_all_rot + 2 : self.num_all_rot + 4
            ]
        elif self.rot_ver == 1:
            rot_q = torch.cat(
                (head_out["feat_x"], head_out["feat_y"], head_out["feat_z"]),
                dim=-1,
            ).view(bs, -1)
            grip_q = head_out["feat_ex_rot"].view(bs, -1)[:, :2]
            collision_q = head_out["feat_ex_rot"].view(bs, -1)[:, 2:]
        else:
            raise AssertionError("Unsupported rotation version.")

        y_q = None

        return q_trans, rot_q, grip_q, collision_q, y_q, pts

    @staticmethod
    def _normalize_quaternion_batch(action_rot):
        if torch.is_tensor(action_rot):
            action_rot_np = action_rot.detach().cpu().numpy()
            device = action_rot.device
            dtype = action_rot.dtype
        else:
            action_rot_np = np.asarray(action_rot, dtype=np.float32)
            device = None
            dtype = None
        for idx, quat in enumerate(action_rot_np):
            quat = aug_utils.normalize_quaternion(quat)
            if quat[-1] < 0:
                quat = -quat
            action_rot_np[idx] = quat
        if device is None:
            return action_rot_np
        return torch.as_tensor(action_rot_np, device=device, dtype=dtype)



    def update(
        self,
        replay_sample: dict,
        backprop: bool = True,
        reset_log: bool = False,
        trace_sep_state_in=None,
        trace_sep_anchor_state_in=None,
        trace_sep_initialized_in=None,
        trace_sep_reset_mask=None,
        trace_sep_write_mask=None,
        return_debug: bool = False,
    ) -> dict:
        self._optimizer_stepped = False
        self._last_trace_sep_state_out = None
        self._last_trace_sep_anchor_state_out = None
        self._last_trace_sep_initialized_out = None
        assert replay_sample["rot_grip_action_indicies"].shape[1:] == (1, 4)
        assert replay_sample["ignore_collisions"].shape[1:] == (1, 1)
        assert replay_sample["gripper_pose"].shape[1:] == (1, 7)

        # sample
        action_rot_grip = replay_sample["rot_grip_action_indicies"][
            :, -1
        ].int()  # (b, 4) of int
        action_ignore_collisions = replay_sample["ignore_collisions"][
            :, -1
        ].int()  # (b, 1) of int
        action_gripper_pose = replay_sample["gripper_pose"][:, -1]  # (b, 7)
        action_trans_con = action_gripper_pose[:, 0:3]  # (b, 3)
        # rotation in quaternion xyzw
        action_rot = action_gripper_pose[:, 3:7]  # (b, 4)
        action_grip = action_rot_grip[:, -1]  # (b,)
        tasks = replay_sample["tasks"]
        return_out = {}

        obs, pcd = rlbench_utils._preprocess_inputs(replay_sample, self.cameras)
        
        with torch.no_grad():
            pc, img_feat = rvt_utils.get_pc_img_feat(
                obs,
                pcd,
            )
            pc = _ensure_runtime_pointcloud_float32(pc)

            ee_trace_aug_transform = None
            if self._transform_augmentation and backprop:
                ee_trace_aug_transform = self._get_gembench_episode_se3_aug_transform(
                    replay_sample=replay_sample,
                    action_gripper_pose=action_gripper_pose,
                )
                if ee_trace_aug_transform is None:
                    action_trans_con, action_rot, pc, ee_trace_aug_transform = apply_se3_aug_con(
                        pcd=pc,
                        action_gripper_pose=action_gripper_pose,
                        bounds=torch.tensor(self.scene_bounds),
                        trans_aug_range=self._transform_augmentation_xyz.clone().detach(),
                        rot_aug_range=torch.tensor(self._transform_augmentation_rpy),
                        return_aug_transform=True,
                    )
                else:
                    action_trans_con, action_rot, pc = apply_se3_aug_con_with_transform(
                        pcd=pc,
                        action_gripper_pose=action_gripper_pose,
                        aug_transform=ee_trace_aug_transform,
                        ver=2,
                    )
                action_trans_con = torch.tensor(action_trans_con).to(pc.device)
                action_rot = torch.tensor(action_rot).to(pc.device)

            # TODO: vectorize
            action_rot = action_rot.cpu().numpy()
            for i, _action_rot in enumerate(action_rot):
                _action_rot = aug_utils.normalize_quaternion(_action_rot)  
                if _action_rot[-1] < 0:
                    _action_rot = -_action_rot
                action_rot[i] = _action_rot

            pc, img_feat = rvt_utils.move_pc_in_bound(
                pc, img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
            )
            pc_for_ee_trace = pc
            wpt = [x[:3] for x in action_trans_con]

            wpt_local = []
            rev_trans = []
            for _pc, _wpt in zip(pc, wpt):
                a, b = mvt_utils.place_pc_in_cube(
                    _pc,
                    _wpt,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                wpt_local.append(a.unsqueeze(0))
                rev_trans.append(b)

            wpt_local = torch.cat(wpt_local, axis=0)

            # TODO: Vectorize
            pc = [
                mvt_utils.place_pc_in_cube(
                    _pc,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )[0]
                for _pc in pc
            ]

            ee_trace_points = self._get_training_ee_trace_points(
                replay_sample=replay_sample,
                pc=pc_for_ee_trace,
                aug_transform=ee_trace_aug_transform,
            )
            cotracker_trace_overlays = self._get_training_cotracker_trace_overlays(
                replay_sample=replay_sample,
                aug_transform=ee_trace_aug_transform,
            )
            bs = len(pc)

            nc = self._net_mod.num_img
            h = w = self._net_mod.img_size

            if backprop and (self.img_aug != 0):
                img_aug = self.img_aug
            else:
                img_aug = 0

            dyn_cam_info = None

        (
            action_rot_x_one_hot,
            action_rot_y_one_hot,
            action_rot_z_one_hot,
            action_grip_one_hot,  # (bs, 2)
            action_collision_one_hot,  # (bs, 2)
        ) = self._get_one_hot_expert_actions(
            bs, action_rot, action_grip, action_ignore_collisions, device=self._device
        )

        if self.rot_ver == 1:
            rot_x_y = torch.cat(
                [
                    action_rot_x_one_hot.argmax(dim=-1, keepdim=True),
                    action_rot_y_one_hot.argmax(dim=-1, keepdim=True),
                ],
                dim=-1,
            )
            if self.rot_x_y_aug != 0:
                # add random interger between -rot_x_y_aug and rot_x_y_aug to rot_x_y
                rot_x_y += torch.randint(
                    -self.rot_x_y_aug, self.rot_x_y_aug, size=rot_x_y.shape
                ).to(rot_x_y.device)
                rot_x_y %= self._num_rotation_classes
        
        language_goal = self._format_language_goal(replay_sample["lang_goal"])

        out = self._network(
            pc=pc,
            img_feat=img_feat,
            lang_emb=None,
            img_aug=img_aug,
            wpt_local=wpt_local if self._network.training else None,
            rot_x_y=rot_x_y if self.rot_ver == 1 else None,
            language_goal=language_goal,
            ee_trace_points=ee_trace_points,
            cotracker_trace_overlays=cotracker_trace_overlays,
            trace_sep_state_in=trace_sep_state_in,
            trace_sep_anchor_state_in=trace_sep_anchor_state_in,
            trace_sep_initialized_in=trace_sep_initialized_in,
            trace_sep_reset_mask=trace_sep_reset_mask,
            trace_sep_write_mask=trace_sep_write_mask,
        )
        self._last_trace_sep_state_out = out.get("trace_sep_state_out", None)
        self._last_trace_sep_anchor_state_out = out.get("trace_sep_anchor_state_out", None)
        self._last_trace_sep_initialized_out = out.get("trace_sep_initialized_out", None)
        self._maybe_capture_mvt_img(replay_sample, out)

        
        q_trans, rot_q, grip_q, collision_q, y_q, pts = self.get_q(
            out, dims=(bs, nc, h, w)
        )

        action_trans = self.get_action_trans(
            wpt_local, pts, out, dyn_cam_info, dims=(bs, nc, h, w)
        )

        if return_debug:
            pred_wpt, pred_rot_quat, pred_grip, pred_coll = self.get_pred(
                out, rot_q, grip_q, collision_q, y_q, rev_trans, dyn_cam_info
            )
            pred_wpt_local_dbg = self._net_mod.get_wpt(
                out,
                False if self.stage_two else True,
                dyn_cam_info,
                y_q,
            )
            gt_wpt_img_stage1 = self._net_mod.get_pt_loc_on_img(
                wpt_local.unsqueeze(1),
                True,
                dyn_cam_info,
            ).squeeze(1)
            pred_wpt_img_stage1 = self._net_mod.get_pt_loc_on_img(
                pred_wpt_local_dbg.unsqueeze(1),
                True,
                dyn_cam_info,
            ).squeeze(1)
            pred_rot = torch.cat(
                (
                    rot_q[
                        :,
                        0 * self._num_rotation_classes : 1 * self._num_rotation_classes,
                    ].argmax(1, keepdim=True),
                    rot_q[
                        :,
                        1 * self._num_rotation_classes : 2 * self._num_rotation_classes,
                    ].argmax(1, keepdim=True),
                    rot_q[
                        :,
                        2 * self._num_rotation_classes : 3 * self._num_rotation_classes,
                    ].argmax(1, keepdim=True),
                ),
                dim=-1,
            )
            (
                eval_trans,
                eval_rot_x,
                eval_rot_y,
                eval_rot_z,
                eval_grip,
                eval_coll,
            ) = eval_all(
                wpt=action_trans_con,
                pred_wpt=pred_wpt,
                action_rot=action_rot,
                pred_rot_quat=pred_rot_quat,
                action_grip_one_hot=action_grip_one_hot,
                grip_q=grip_q,
                action_collision_one_hot=action_collision_one_hot,
                collision_q=collision_q,
            )

            raw_gripper_pose = replay_sample["gripper_pose"][:, -1].detach().cpu().numpy()
            raw_rot_grip = (
                replay_sample["rot_grip_action_indicies"][:, -1].detach().cpu().numpy()
            )
            raw_ignore_collisions = (
                replay_sample["ignore_collisions"][:, -1].detach().cpu().numpy()
            )
            raw_trans_indices = replay_sample.get("trans_action_indicies", None)
            if raw_trans_indices is not None:
                raw_trans_indices = raw_trans_indices[:, -1].detach().cpu().numpy()

            pred_wpt_np = pred_wpt.detach().cpu().numpy()
            pred_rot_np = pred_rot.detach().cpu().numpy()
            pred_grip_np = pred_grip.detach().cpu().numpy().reshape(bs, -1)
            pred_coll_np = pred_coll.detach().cpu().numpy().reshape(bs, -1)
            gt_wpt_aug_np = action_trans_con.detach().cpu().numpy()
            gt_rot_aug_np = np.asarray(action_rot)
            gt_grip_np = action_grip.detach().cpu().numpy().reshape(bs)
            gt_coll_np = action_ignore_collisions.detach().cpu().numpy().reshape(bs, -1)
            wpt_local_np = wpt_local.detach().cpu().numpy()
            pred_wpt_local_np = pred_wpt_local_dbg.detach().cpu().numpy()
            gt_wpt_img_stage1_np = gt_wpt_img_stage1.detach().cpu().numpy()
            pred_wpt_img_stage1_np = pred_wpt_img_stage1.detach().cpu().numpy()

            debug_batch = []
            for idx in range(bs):
                item = {
                    "pred_wpt": pred_wpt_np[idx].tolist(),
                    "pred_wpt_local": pred_wpt_local_np[idx].tolist(),
                    "pred_rot_quat": np.asarray(pred_rot_quat[idx]).tolist(),
                    "pred_rot_indices": pred_rot_np[idx].tolist(),
                    "pred_grip": int(pred_grip_np[idx][0]),
                    "pred_collision": int(pred_coll_np[idx][0]),
                    "gt_wpt_aug": gt_wpt_aug_np[idx].tolist(),
                    "gt_rot_quat_aug": gt_rot_aug_np[idx].tolist(),
                    "gt_grip": int(gt_grip_np[idx]),
                    "gt_collision": int(gt_coll_np[idx][0]),
                    "gt_rot_grip_indices": raw_rot_grip[idx].tolist(),
                    "raw_gripper_pose": raw_gripper_pose[idx].tolist(),
                    "raw_ignore_collisions": raw_ignore_collisions[idx].reshape(-1).tolist(),
                    "wpt_local": wpt_local_np[idx].tolist(),
                    "gt_wpt_img_stage1": gt_wpt_img_stage1_np[idx].tolist(),
                    "pred_wpt_img_stage1": pred_wpt_img_stage1_np[idx].tolist(),
                    "eval_trans": float(eval_trans[idx]),
                    "eval_rot_x_deg": float(eval_rot_x[idx]),
                    "eval_rot_y_deg": float(eval_rot_y[idx]),
                    "eval_rot_z_deg": float(eval_rot_z[idx]),
                    "eval_grip_err": float(eval_grip[idx]),
                    "eval_collision_err": float(np.asarray(eval_coll[idx]).reshape(-1)[0]),
                }
                if raw_trans_indices is not None:
                    item["gt_trans_action_indices"] = raw_trans_indices[idx].tolist()
                debug_batch.append(item)
            return_out["debug_batch"] = debug_batch
            if torch.is_tensor(out.get("mvt1_ori_img", None)):
                return_out["debug_stage1_mvt_img"] = out["mvt1_ori_img"].detach()

        loss_log = {}
        if backprop:
            # cross-entropy loss
            trans_loss_raw = self._cross_entropy_loss(q_trans, action_trans)
            trans_loss = trans_loss_raw.mean()    # Soft-label cross-entropy loss. The target has the same shape as the input and is no longer one-hot encoded, but represented by class probabilities.
            rot_loss_x = rot_loss_y = rot_loss_z = 0.0
            grip_loss = 0.0
            collision_loss = 0.0
            rot_loss_x_raw = rot_loss_y_raw = rot_loss_z_raw = None
            grip_loss_raw = collision_loss_raw = None
            if self.add_rgc_loss:
                
                rot_loss_x_raw = self._cross_entropy_loss(
                    rot_q[
                        :,
                        0 * self._num_rotation_classes : 1 * self._num_rotation_classes,
                    ],
                    action_rot_x_one_hot.argmax(-1),
                )
                rot_loss_x = rot_loss_x_raw.mean()

                rot_loss_y_raw = self._cross_entropy_loss(
                    rot_q[
                        :,
                        1 * self._num_rotation_classes : 2 * self._num_rotation_classes,
                    ],
                    action_rot_y_one_hot.argmax(-1),
                )
                rot_loss_y = rot_loss_y_raw.mean()

                rot_loss_z_raw = self._cross_entropy_loss(
                    rot_q[
                        :,
                        2 * self._num_rotation_classes : 3 * self._num_rotation_classes,
                    ],
                    action_rot_z_one_hot.argmax(-1),
                )
                rot_loss_z = rot_loss_z_raw.mean()
                
                grip_loss_raw = self._cross_entropy_loss(
                    grip_q,
                    action_grip_one_hot.argmax(-1),
                )
                grip_loss = grip_loss_raw.mean()
                
                collision_loss_raw = self._cross_entropy_loss(
                    collision_q, action_collision_one_hot.argmax(-1)
                )
                collision_loss = collision_loss_raw.mean()

            action_loss = (
                trans_loss
                + rot_loss_x
                + rot_loss_y
                + rot_loss_z
                + grip_loss
                + collision_loss
            )
            trace_recon_loss = self._compute_trace_recon_aux_loss(
                replay_sample=replay_sample,
                out=out,
            )
            (
                total_loss,
                weighted_action_loss,
                weighted_trace_recon_loss,
                effective_trace_recon_weight,
            ) = self._weighted_action_and_trace_recon_loss(
                action_loss=action_loss,
                trace_recon_loss=trace_recon_loss,
            )

            if return_debug and "debug_batch" in return_out:
                def _per_sample(loss_value):
                    if loss_value is None:
                        return torch.zeros(bs, device=q_trans.device, dtype=q_trans.dtype)
                    if torch.is_tensor(loss_value):
                        if loss_value.ndim == 0:
                            return loss_value.detach().reshape(1).repeat(bs)
                        return loss_value.detach().reshape(bs, -1).mean(dim=1)
                    return torch.full(
                        (bs,),
                        float(loss_value),
                        device=q_trans.device,
                        dtype=q_trans.dtype,
                    )

                trans_loss_vec = _per_sample(trans_loss_raw)
                rot_loss_x_vec = _per_sample(rot_loss_x_raw)
                rot_loss_y_vec = _per_sample(rot_loss_y_raw)
                rot_loss_z_vec = _per_sample(rot_loss_z_raw)
                grip_loss_vec = _per_sample(grip_loss_raw)
                collision_loss_vec = _per_sample(collision_loss_raw)
                trace_recon_loss_vec = _per_sample(trace_recon_loss)
                total_loss_vec = (
                    trans_loss_vec
                    + rot_loss_x_vec
                    + rot_loss_y_vec
                    + rot_loss_z_vec
                    + grip_loss_vec
                    + collision_loss_vec
                )
                action_loss_vec = total_loss_vec
                if trace_recon_loss is not None:
                    total_loss_vec = (
                        self._action_loss_weight * total_loss_vec
                        + effective_trace_recon_weight * trace_recon_loss_vec
                    )
                else:
                    total_loss_vec = self._action_loss_weight * total_loss_vec
                per_sample_loss = {
                    "total_loss": total_loss_vec.detach().cpu().tolist(),
                    "action_loss": action_loss_vec.detach().cpu().tolist(),
                    "trans_loss": trans_loss_vec.detach().cpu().tolist(),
                    "rot_loss_x": rot_loss_x_vec.detach().cpu().tolist(),
                    "rot_loss_y": rot_loss_y_vec.detach().cpu().tolist(),
                    "rot_loss_z": rot_loss_z_vec.detach().cpu().tolist(),
                    "grip_loss": grip_loss_vec.detach().cpu().tolist(),
                    "collision_loss": collision_loss_vec.detach().cpu().tolist(),
                    "trace_recon_loss": trace_recon_loss_vec.detach().cpu().tolist(),
                }
                for idx, item in enumerate(return_out["debug_batch"]):
                    item["losses_per_sample"] = {
                        name: float(values[idx])
                        for name, values in per_sample_loss.items()
                    }


            if self._grad_accum_counter % self._grad_accum_steps == 0:
                self._optimizer.zero_grad(set_to_none=True)

            (total_loss / self._grad_accum_steps).backward()
            self._grad_accum_counter += 1
            if self._grad_accum_counter % self._grad_accum_steps == 0:
                self._optimizer_step()


            loss_log = {
                "total_loss": total_loss.item(),
                "action_loss": action_loss.item(),
                "trans_loss": trans_loss.item(),
                "rot_loss_x": rot_loss_x.item(),
                "rot_loss_y": rot_loss_y.item(),
                "rot_loss_z": rot_loss_z.item(),
                "grip_loss": grip_loss.item(),
                "collision_loss": collision_loss.item(),
                "trace_recon_loss": (
                    trace_recon_loss.item()
                    if trace_recon_loss is not None
                    else 0.0
                ),
                "weighted_action_loss": weighted_action_loss.item(),
                "weighted_trace_recon_loss": (
                    weighted_trace_recon_loss.item()
                    if weighted_trace_recon_loss is not None
                    else 0.0
                ),
                "action_loss_weight": self._action_loss_weight,
                "trace_recon_weight": self._trace_recon_loss_weight,
                "effective_trace_recon_weight": effective_trace_recon_weight,
                "trace_recon_target_ratio": self._trace_recon_target_ratio,
                "trace_recon_balance_ratio": (
                    (
                        weighted_trace_recon_loss.item()
                        / max(weighted_action_loss.item(), 1e-8)
                    )
                    if weighted_trace_recon_loss is not None
                    and weighted_action_loss.item() > 0.0
                    else 0.0
                ),
                "lr": self._optimizer.param_groups[0]["lr"],
                "action_lr": self._optimizer_group_lrs.get("action_lr", None),
                "paligemma_lr": self._optimizer_group_lrs.get(
                    "paligemma_lr", None
                ),
                "vision_lr": self._optimizer_group_lrs.get("vision_lr", None),
                "gemma_lora_lr": self._optimizer_group_lrs.get(
                    "gemma_lora_lr", None
                ),
                "vision_lora_lr": self._optimizer_group_lrs.get(
                    "vision_lora_lr", None
                ),
            }
            manage_loss_log(self, loss_log, reset_log=reset_log)
            return_out.update(loss_log)


        return return_out



    def _update_memory_heatmap_probe(
        self, replay_sample, out, current_pc, aug_transform, backprop, reset_log
    ):
        from bridgevla.utils.memory_heatmap_probe import heatmap_loss_and_coords

        logits = out["memory_heatmap_predictions"]
        batch_size, num_arms, num_views, height, width = logits.shape
        target_frame = os.environ.get(
            "BRIDGEVLA_MEMORY_HEATMAP_PROBE_TARGET_FRAME", "stage1"
        ).strip().lower()
        lag = int(os.environ.get("BRIDGEVLA_MEMORY_HEATMAP_PROBE_LAG", "2"))
        with torch.no_grad():
            history = replay_sample["memory_position_history"].to(
                device=logits.device, dtype=torch.float32
            )
            points = history[:, lag - 1].reshape(batch_size, num_arms, 3)
            if aug_transform is not None:
                anchor = aug_transform["action_gripper_4x4"].to(points)[:, :3, 3]
                rotation = aug_transform["rot_shift_4x4"].to(points)[:, :3, :3]
                shift = aug_transform["trans_shift_4x4"].to(points)[:, :3, 3]
                points = torch.bmm(points - anchor[:, None], rotation)
                points = points + anchor[:, None] + shift[:, None]
            local_points = torch.stack([
                mvt_utils.place_pc_in_cube(
                    pc, sample_points,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )[0]
                for pc, sample_points in zip(current_pc, points)
            ])
            coords = []
            for arm_idx in range(num_arms):
                arm_points = local_points[:, arm_idx : arm_idx + 1]
                if target_frame == "stage2":
                    coords.append(self._net_mod.get_pt_loc_on_img(
                        arm_points, False, None, out=out, head_idx=arm_idx
                    ).squeeze(1))
                else:
                    coords.append(self._net_mod.get_pt_loc_on_img(
                        arm_points, True, None
                    ).squeeze(1))
            target_px = torch.stack(coords, dim=1)
            target_px = target_px[..., :2]
            target_grid = target_px / max(self._net_mod.img_size - 1, 1)
            target_grid = target_grid * torch.tensor(
                [width - 1, height - 1], device=logits.device, dtype=logits.dtype
            )
            valid = replay_sample["memory_position_history_valid"][:, lag - 1].to(
                device=logits.device, dtype=torch.bool
            )
            valid = valid[:, None, None].expand(batch_size, num_arms, num_views)
            supervise_frame = os.environ.get(
                "BRIDGEVLA_MEMORY_HEATMAP_PROBE_SUPERVISE_FRAME", ""
            ).strip()
            if supervise_frame:
                frame_mask = replay_sample["sample_frame"].to(logits.device) == int(supervise_frame)
                valid = valid & frame_mask.reshape(batch_size, 1, 1)
            valid = valid & torch.isfinite(target_grid).all(-1)
            valid = valid & (target_grid >= 0).all(-1)
            valid = valid & (target_grid[..., 0] <= width - 1)
            valid = valid & (target_grid[..., 1] <= height - 1)

        loss, pred_grid = heatmap_loss_and_coords(logits, target_grid, valid)
        valid_f = valid.to(loss.dtype).unsqueeze(-1)
        pixel_error = (pred_grid - target_grid).abs() * valid_f
        mean_pixel_error = pixel_error.sum() / valid_f.sum().clamp_min(1.0)
        # Prefix forwards keep training augmentation but never update the probe.
        supervise_batch = not supervise_frame or bool(frame_mask.any())
        if backprop and supervise_batch:
            if self._grad_accum_counter % self._grad_accum_steps == 0:
                self._optimizer.zero_grad(set_to_none=True)
            (loss / self._grad_accum_steps).backward()
            self._grad_accum_counter += 1
            if self._grad_accum_counter % self._grad_accum_steps == 0:
                self._optimizer_step()
        log = {
            "total_loss": loss.item(),
            "action_loss": 0.0,
            "memory_heatmap_loss": loss.item(),
            "memory_heatmap_mean_grid_error": mean_pixel_error.item(),
            "memory_heatmap_valid": valid.sum().item(),
            "lr": self._optimizer.param_groups[0]["lr"],
        }
        manage_loss_log(self, log, reset_log=reset_log)
        return log

    def _update_memory_position_probe(
        self, replay_sample, out, current_pc, aug_transform, backprop, reset_log
    ):
        from bridgevla.utils.memory_position_probe import (
            masked_position_loss,
            position_probe_metrics,
        )

        prediction = out["memory_position_predictions"]
        batch_size, history_steps, num_arms, num_views, _ = prediction.shape
        with torch.no_grad():
            history = replay_sample["memory_position_history"].to(
                device=prediction.device, dtype=torch.float32
            )
            points = history.flatten(1, 2)
            if aug_transform is not None:
                anchor = aug_transform["action_gripper_4x4"].to(points)[:, :3, 3]
                rotation = aug_transform["rot_shift_4x4"].to(points)[:, :3, :3]
                shift = aug_transform["trans_shift_4x4"].to(points)[:, :3, 3]
                points = torch.bmm(points - anchor[:, None], rotation)
                points = points + anchor[:, None] + shift[:, None]
            local_points = torch.stack([
                mvt_utils.place_pc_in_cube(
                    pc, positions,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )[0]
                for pc, positions in zip(current_pc, points)
            ])
            target_frame = os.environ.get(
                "BRIDGEVLA_MEMORY_POSITION_PROBE_TARGET_FRAME", "stage1"
            ).strip().lower()
            if target_frame == "stage1":
                target_px = self._net_mod.get_pt_loc_on_img(
                    local_points, True, None
                )
            elif target_frame == "stage2":
                target_px_by_arm = []
                num_heads = len(out.get("wpt_local1_heads", []))
                for arm_idx in range(num_arms):
                    arm_points = local_points[:, arm_idx::num_arms]
                    head_idx = arm_idx if num_heads else 0
                    if num_heads and head_idx >= num_heads:
                        raise ValueError(
                            "Stage-2 probe needs one crop head per arm; got "
                            f"{num_heads} heads for {num_arms} arms"
                        )
                    arm_target_px = self._net_mod.get_pt_loc_on_img(
                        arm_points,
                        False,
                        None,
                        out=out,
                        head_idx=head_idx,
                    )
                    target_px_by_arm.append(arm_target_px)
                target_px = torch.stack(target_px_by_arm, dim=2)
            else:
                raise ValueError(
                    "BRIDGEVLA_MEMORY_POSITION_PROBE_TARGET_FRAME must be "
                    "'stage1' or 'stage2', got "
                    f"{target_frame!r}"
                )
            target_px = target_px.reshape(
                batch_size, history_steps, num_arms, num_views, 2
            ).contiguous()
            valid = replay_sample["memory_position_history_valid"].to(
                device=prediction.device, dtype=torch.bool
            )[:, :, None, None].expand(
                batch_size, history_steps, num_arms, num_views
            )
            valid = valid & torch.isfinite(target_px).all(-1)
            valid = valid & (target_px >= 0).all(-1)
            valid = valid & (target_px <= self._net_mod.img_size - 1).all(-1)
            target = target_px / max(self._net_mod.img_size - 1, 1)

        loss = masked_position_loss(prediction, target, valid)
        metrics = position_probe_metrics(
            prediction,
            target,
            valid,
            scale=max(self._net_mod.img_size - 1, 1),
        )
        if backprop:
            if self._grad_accum_counter % self._grad_accum_steps == 0:
                self._optimizer.zero_grad(set_to_none=True)
            (loss / self._grad_accum_steps).backward()
            self._grad_accum_counter += 1
            if self._grad_accum_counter % self._grad_accum_steps == 0:
                self._optimizer_step()
        log = {
            "total_loss": loss.item(),
            "action_loss": 0.0,
            "lr": self._optimizer.param_groups[0]["lr"],
            "action_lr": self._optimizer_group_lrs.get("action_lr"),
        }
        log.update(metrics)
        manage_loss_log(self, log, reset_log=reset_log)
        return log

    def _update_bimanual_gembench(
        self,
        replay_sample: dict,
        backprop: bool = True,
        reset_log: bool = False,
        cameras=["front", "left_shoulder", "right_shoulder", "wrist"],
        trace_sep_state_in=None,
        trace_sep_anchor_state_in=None,
        trace_sep_initialized_in=None,
        trace_sep_reference_features_in=None,
        trace_anchor_tokens_in=None,
        trace_reference_img_in=None,
        trace_reference_pc_in=None,
        trace_reference_img_feat_in=None,
        trace_sep_reset_mask=None,
        trace_sep_write_mask=None,
    ) -> dict:
        if self._num_action_heads < 2:
            raise RuntimeError(
                "Bimanual RMBench training requires num_action_heads >= 2."
            )

        self._optimizer_stepped = False
        self._last_trace_sep_state_out = None
        self._last_trace_sep_anchor_state_out = None
        self._last_trace_sep_initialized_out = None
        self._last_trace_sep_reference_features_out = None
        self._last_trace_anchor_tokens_out = None
        self._last_trace_reference_img_out = None
        self._last_trace_reference_pc_out = None
        self._last_trace_reference_img_feat_out = None

        action_ignore_collisions = replay_sample["ignore_collisions"].unsqueeze(1).int()
        left_action_gripper_pose = replay_sample["left_gripper_pose"]
        right_action_gripper_pose = replay_sample["right_gripper_pose"]
        left_current_gripper_pose = replay_sample.get(
            "left_current_gripper_pose",
            left_action_gripper_pose,
        )
        right_current_gripper_pose = replay_sample.get(
            "right_current_gripper_pose",
            right_action_gripper_pose,
        )
        left_action_grip = left_action_gripper_pose[:, -1].int()
        right_action_grip = right_action_gripper_pose[:, -1].int()
        return_out = {}

        obs, pcd = gembench_utils._preprocess_inputs_gembench(replay_sample, cameras)

        with torch.no_grad():
            pc, img_feat = rvt_utils.get_pc_img_feat(obs, pcd)
            pc = _ensure_runtime_pointcloud_float32(pc)
            ee_trace_aug_transform = None

            left_action_trans_con = left_action_gripper_pose[:, 0:3]
            right_action_trans_con = right_action_gripper_pose[:, 0:3]
            left_action_rot = left_action_gripper_pose[:, 3:7]
            right_action_rot = right_action_gripper_pose[:, 3:7]

            if self._transform_augmentation and backprop:
                aug_anchor_pose = self._build_bimanual_aug_anchor_pose(
                    left_current_gripper_pose,
                    right_current_gripper_pose,
                )
                ee_trace_aug_transform = self._get_gembench_episode_se3_aug_transform(
                    replay_sample=replay_sample,
                    action_gripper_pose=aug_anchor_pose,
                )
                if ee_trace_aug_transform is None:
                    _, _, pc, ee_trace_aug_transform = apply_se3_aug_con(
                        pcd=pc,
                        action_gripper_pose=aug_anchor_pose,
                        bounds=torch.tensor(self.scene_bounds),
                        trans_aug_range=self._transform_augmentation_xyz.clone().detach(),
                        rot_aug_range=torch.tensor(self._transform_augmentation_rpy),
                        return_aug_transform=True,
                    )
                else:
                    _, _, pc = apply_se3_aug_con_with_transform(
                        pcd=pc,
                        action_gripper_pose=aug_anchor_pose,
                        aug_transform=ee_trace_aug_transform,
                        ver=2,
                    )

                left_action_trans_con, left_action_rot = self._apply_cached_aug_transform_to_pose_batch(
                    left_action_gripper_pose,
                    ee_trace_aug_transform,
                )
                right_action_trans_con, right_action_rot = self._apply_cached_aug_transform_to_pose_batch(
                    right_action_gripper_pose,
                    ee_trace_aug_transform,
                )

            left_action_rot = self._normalize_quaternion_batch(
                torch.as_tensor(left_action_rot, device=pc.device, dtype=pc.dtype)
            )
            right_action_rot = self._normalize_quaternion_batch(
                torch.as_tensor(right_action_rot, device=pc.device, dtype=pc.dtype)
            )
            left_action_rot_np = left_action_rot.detach().cpu().numpy()
            right_action_rot_np = right_action_rot.detach().cpu().numpy()
            left_action_trans_con = torch.as_tensor(
                left_action_trans_con,
                device=pc.device,
                dtype=pc.dtype,
            )
            right_action_trans_con = torch.as_tensor(
                right_action_trans_con,
                device=pc.device,
                dtype=pc.dtype,
            )

            pc, img_feat = rvt_utils.move_pc_in_bound(
                pc,
                img_feat,
                self.scene_bounds,
                no_op=not self.move_pc_in_bound,
            )
            pc_post_bound = pc
            trace_reference_pc_world, trace_reference_img_feat_world = (
                self._get_training_trace_reference_point_features(
                    replay_sample=replay_sample,
                    cameras=cameras,
                    aug_transform=ee_trace_aug_transform,
                )
            )
            if trace_reference_pc_world is None:
                pc_for_ee_trace = pc_post_bound
            else:
                pc_for_ee_trace = [
                    ref_pc
                    if ref_pc is not None and ref_pc.numel() > 0
                    else current_pc
                    for current_pc, ref_pc in zip(
                        pc_post_bound, trace_reference_pc_world
                    )
                ]

            left_wpt_local = []
            right_wpt_local = []
            pc_local = []
            rev_trans = []
            for _pc, _left_wpt, _right_wpt in zip(
                pc_post_bound,
                left_action_trans_con,
                right_action_trans_con,
            ):
                _pc_local, _rev_trans = mvt_utils.place_pc_in_cube(
                    _pc,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                pc_local.append(_pc_local)
                rev_trans.append(_rev_trans)
                left_local, _ = mvt_utils.place_pc_in_cube(
                    _pc,
                    _left_wpt[:3],
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                right_local, _ = mvt_utils.place_pc_in_cube(
                    _pc,
                    _right_wpt[:3],
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                left_wpt_local.append(left_local.unsqueeze(0))
                right_wpt_local.append(right_local.unsqueeze(0))

            pc = pc_local
            left_wpt_local = torch.cat(left_wpt_local, axis=0)
            right_wpt_local = torch.cat(right_wpt_local, axis=0)

            ee_trace_points = self._get_training_ee_trace_points(
                replay_sample=replay_sample,
                pc=pc_for_ee_trace,
                aug_transform=ee_trace_aug_transform,
            )
            cotracker_trace_overlays = self._get_training_cotracker_trace_overlays(
                replay_sample=replay_sample,
                aug_transform=ee_trace_aug_transform,
            )

            bs = len(pc)
            nc = self._net_mod.num_img
            h = w = self._net_mod.img_size
            img_aug = self.img_aug if (backprop and self.img_aug != 0) else 0
            dyn_cam_info = None
            dataset_trace_reference_pc = self._place_trace_reference_in_current_cube(
                current_pc=pc_post_bound,
                reference_pc=trace_reference_pc_world,
            )
            trace_reference_pc_eff, trace_reference_img_feat_eff = (
                self._resolve_trace_reference_point_features(
                    current_pc=pc,
                    current_img_feat=img_feat,
                    trace_reference_pc_in=(
                        trace_reference_pc_in
                        if trace_reference_pc_in is not None
                        else dataset_trace_reference_pc
                    ),
                    trace_reference_img_feat_in=(
                        trace_reference_img_feat_in
                        if trace_reference_img_feat_in is not None
                        else trace_reference_img_feat_world
                    ),
                )
            )
            self._last_trace_reference_pc_out = self._clone_point_feature_list(
                trace_reference_pc_eff,
                detach=True,
            )
            self._last_trace_reference_img_feat_out = self._clone_point_feature_list(
                trace_reference_img_feat_eff,
                detach=True,
            )

        (
            left_rot_x_one_hot,
            left_rot_y_one_hot,
            left_rot_z_one_hot,
            left_grip_one_hot,
            left_collision_one_hot,
        ) = self._get_one_hot_expert_actions(
            bs,
            left_action_rot_np,
            left_action_grip,
            action_ignore_collisions,
            device=self._device,
        )
        (
            right_rot_x_one_hot,
            right_rot_y_one_hot,
            right_rot_z_one_hot,
            right_grip_one_hot,
            right_collision_one_hot,
        ) = self._get_one_hot_expert_actions(
            bs,
            right_action_rot_np,
            right_action_grip,
            action_ignore_collisions,
            device=self._device,
        )

        rot_x_y = None
        if self.rot_ver == 1:
            left_rot_x_y = torch.cat(
                [
                    left_rot_x_one_hot.argmax(dim=-1, keepdim=True),
                    left_rot_y_one_hot.argmax(dim=-1, keepdim=True),
                ],
                dim=-1,
            )
            right_rot_x_y = torch.cat(
                [
                    right_rot_x_one_hot.argmax(dim=-1, keepdim=True),
                    right_rot_y_one_hot.argmax(dim=-1, keepdim=True),
                ],
                dim=-1,
            )
            rot_x_y = torch.stack((left_rot_x_y, right_rot_x_y), dim=1)
            if self.rot_x_y_aug != 0:
                rot_x_y += torch.randint(
                    -self.rot_x_y_aug,
                    self.rot_x_y_aug,
                    size=rot_x_y.shape,
                    device=rot_x_y.device,
                )
                rot_x_y %= self._num_rotation_classes

        language_goal = self._format_language_goal(replay_sample["lang_goal"])
        out = self._network(
            pc=pc,
            img_feat=img_feat,
            lang_emb=None,
            img_aug=img_aug,
            wpt_local=torch.stack((left_wpt_local, right_wpt_local), dim=1)
            if self._network.training
            else None,
            rot_x_y=rot_x_y,
            language_goal=language_goal,
            ee_trace_points=ee_trace_points,
            cotracker_trace_overlays=cotracker_trace_overlays,
            trace_sep_state_in=trace_sep_state_in,
            trace_sep_anchor_state_in=trace_sep_anchor_state_in,
            trace_sep_initialized_in=trace_sep_initialized_in,
            trace_sep_reference_features_in=trace_sep_reference_features_in,
            trace_anchor_tokens_in=trace_anchor_tokens_in,
            trace_reference_img_in=trace_reference_img_in,
            trace_reference_pc_in=trace_reference_pc_eff,
            trace_reference_img_feat_in=trace_reference_img_feat_eff,
            trace_sep_reset_mask=trace_sep_reset_mask,
            trace_sep_write_mask=trace_sep_write_mask,
        )
        self._last_trace_sep_state_out = out.get("trace_sep_state_out", None)
        self._last_trace_sep_anchor_state_out = out.get("trace_sep_anchor_state_out", None)
        self._last_trace_sep_initialized_out = out.get("trace_sep_initialized_out", None)
        self._last_trace_sep_reference_features_out = out.get(
            "trace_sep_reference_features_out", None
        )
        self._last_trace_anchor_tokens_out = out.get("trace_anchor_tokens_out", None)
        self._last_trace_reference_img_out = out.get("trace_reference_img_out", None)
        self._maybe_capture_mvt_img(replay_sample, out)

        if self._net_mod.mvt1.memory_heatmap_probe is not None:
            return self._update_memory_heatmap_probe(
                replay_sample, out, pc_post_bound, ee_trace_aug_transform,
                backprop, reset_log,
            )

        if self._net_mod.mvt1.memory_position_probe is not None:
            return self._update_memory_position_probe(
                replay_sample, out, pc_post_bound, ee_trace_aug_transform,
                backprop, reset_log,
            )

        q_trans_left, rot_q_left, grip_q_left, collision_q_left, _, pts_left = self.get_q(
            out,
            dims=(bs, nc, h, w),
            head_idx=0,
        )
        q_trans_right, rot_q_right, grip_q_right, collision_q_right, _, pts_right = self.get_q(
            out,
            dims=(bs, nc, h, w),
            head_idx=1,
        )
        action_trans_left = self.get_action_trans(
            left_wpt_local,
            pts_left,
            out,
            dyn_cam_info,
            dims=(bs, nc, h, w),
            head_idx=0,
        )
        action_trans_right = self.get_action_trans(
            right_wpt_local,
            pts_right,
            out,
            dyn_cam_info,
            dims=(bs, nc, h, w),
            head_idx=1,
        )

        loss_log = {}
        if backprop:
            trans_loss = self._cross_entropy_loss(
                q_trans_left,
                action_trans_left,
            ).mean() + self._cross_entropy_loss(
                q_trans_right,
                action_trans_right,
            ).mean()

            rot_loss_x = rot_loss_y = rot_loss_z = 0.0
            grip_loss = 0.0
            collision_loss = 0.0
            if self.add_rgc_loss:
                rot_loss_x = self._cross_entropy_loss(
                    rot_q_left[
                        :,
                        0 * self._num_rotation_classes : 1 * self._num_rotation_classes,
                    ],
                    left_rot_x_one_hot.argmax(-1),
                ).mean() + self._cross_entropy_loss(
                    rot_q_right[
                        :,
                        0 * self._num_rotation_classes : 1 * self._num_rotation_classes,
                    ],
                    right_rot_x_one_hot.argmax(-1),
                ).mean()
                rot_loss_y = self._cross_entropy_loss(
                    rot_q_left[
                        :,
                        1 * self._num_rotation_classes : 2 * self._num_rotation_classes,
                    ],
                    left_rot_y_one_hot.argmax(-1),
                ).mean() + self._cross_entropy_loss(
                    rot_q_right[
                        :,
                        1 * self._num_rotation_classes : 2 * self._num_rotation_classes,
                    ],
                    right_rot_y_one_hot.argmax(-1),
                ).mean()
                rot_loss_z = self._cross_entropy_loss(
                    rot_q_left[
                        :,
                        2 * self._num_rotation_classes : 3 * self._num_rotation_classes,
                    ],
                    left_rot_z_one_hot.argmax(-1),
                ).mean() + self._cross_entropy_loss(
                    rot_q_right[
                        :,
                        2 * self._num_rotation_classes : 3 * self._num_rotation_classes,
                    ],
                    right_rot_z_one_hot.argmax(-1),
                ).mean()
                grip_loss = self._cross_entropy_loss(
                    grip_q_left,
                    left_grip_one_hot.argmax(-1),
                ).mean() + self._cross_entropy_loss(
                    grip_q_right,
                    right_grip_one_hot.argmax(-1),
                ).mean()
                collision_loss = self._cross_entropy_loss(
                    collision_q_left,
                    left_collision_one_hot.argmax(-1),
                ).mean() + self._cross_entropy_loss(
                    collision_q_right,
                    right_collision_one_hot.argmax(-1),
                ).mean()

            action_loss = (
                trans_loss
                + rot_loss_x
                + rot_loss_y
                + rot_loss_z
                + grip_loss
                + collision_loss
            )
            trace_recon_loss = self._compute_trace_recon_aux_loss(
                replay_sample=replay_sample,
                out=out,
            )
            (
                total_loss,
                weighted_action_loss,
                weighted_trace_recon_loss,
                effective_trace_recon_weight,
            ) = self._weighted_action_and_trace_recon_loss(
                action_loss=action_loss,
                trace_recon_loss=trace_recon_loss,
            )

            if self._grad_accum_counter % self._grad_accum_steps == 0:
                self._optimizer.zero_grad(set_to_none=True)

            (total_loss / self._grad_accum_steps).backward()
            self._grad_accum_counter += 1
            if self._grad_accum_counter % self._grad_accum_steps == 0:
                self._optimizer_step()

            loss_log = {
                "total_loss": total_loss.item(),
                "action_loss": action_loss.item(),
                "trans_loss": trans_loss.item(),
                "rot_loss_x": rot_loss_x.item(),
                "rot_loss_y": rot_loss_y.item(),
                "rot_loss_z": rot_loss_z.item(),
                "grip_loss": grip_loss.item(),
                "collision_loss": collision_loss.item(),
                "trace_recon_loss": (
                    trace_recon_loss.item()
                    if trace_recon_loss is not None
                    else 0.0
                ),
                "weighted_action_loss": weighted_action_loss.item(),
                "weighted_trace_recon_loss": (
                    weighted_trace_recon_loss.item()
                    if weighted_trace_recon_loss is not None
                    else 0.0
                ),
                "action_loss_weight": self._action_loss_weight,
                "trace_recon_weight": self._trace_recon_loss_weight,
                "effective_trace_recon_weight": effective_trace_recon_weight,
                "trace_recon_target_ratio": self._trace_recon_target_ratio,
                "trace_recon_balance_ratio": (
                    (
                        weighted_trace_recon_loss.item()
                        / max(weighted_action_loss.item(), 1e-8)
                    )
                    if weighted_trace_recon_loss is not None
                    and weighted_action_loss.item() > 0.0
                    else 0.0
                ),
                "lr": self._optimizer.param_groups[0]["lr"],
                "action_lr": self._optimizer_group_lrs.get("action_lr", None),
                "paligemma_lr": self._optimizer_group_lrs.get("paligemma_lr", None),
                "vision_lr": self._optimizer_group_lrs.get("vision_lr", None),
                "gemma_lora_lr": self._optimizer_group_lrs.get("gemma_lora_lr", None),
                "vision_lora_lr": self._optimizer_group_lrs.get(
                    "vision_lora_lr",
                    None,
                ),
            }
            manage_loss_log(self, loss_log, reset_log=reset_log)
            return_out.update(loss_log)

        return return_out


    def update_gembench(
        self,
        replay_sample: dict,
        backprop: bool = True,
        reset_log: bool = False,
        cameras=["front", "left_shoulder", "right_shoulder", "wrist"],
        trace_sep_state_in=None,
        trace_sep_anchor_state_in=None,
        trace_sep_initialized_in=None,
        trace_sep_reference_features_in=None,
        trace_anchor_tokens_in=None,
        trace_reference_img_in=None,
        trace_reference_pc_in=None,
        trace_reference_img_feat_in=None,
        trace_sep_reset_mask=None,
        trace_sep_write_mask=None,
    ) -> dict:
        if (
            "left_gripper_pose" in replay_sample
            and "right_gripper_pose" in replay_sample
        ):
            return self._update_bimanual_gembench(
                replay_sample=replay_sample,
                backprop=backprop,
                reset_log=reset_log,
                cameras=cameras,
                trace_sep_state_in=trace_sep_state_in,
                trace_sep_anchor_state_in=trace_sep_anchor_state_in,
                trace_sep_initialized_in=trace_sep_initialized_in,
                trace_sep_reference_features_in=trace_sep_reference_features_in,
                trace_anchor_tokens_in=trace_anchor_tokens_in,
                trace_reference_img_in=trace_reference_img_in,
                trace_reference_pc_in=trace_reference_pc_in,
                trace_reference_img_feat_in=trace_reference_img_feat_in,
                trace_sep_reset_mask=trace_sep_reset_mask,
                trace_sep_write_mask=trace_sep_write_mask,
            )

        self._optimizer_stepped = False
        self._last_trace_sep_state_out = None
        self._last_trace_sep_anchor_state_out = None
        self._last_trace_sep_initialized_out = None
        self._last_trace_sep_reference_features_out = None
        self._last_trace_anchor_tokens_out = None
        self._last_trace_reference_img_out = None
        self._last_trace_reference_pc_out = None
        self._last_trace_reference_img_feat_out = None
        action_ignore_collisions = replay_sample["ignore_collisions"].unsqueeze(1).int()  # (b, 1) of int
        action_gripper_pose = replay_sample["gripper_pose"]  # (b, 8)  
        action_trans_con = action_gripper_pose[:, 0:3]  # (b, 3) 
        # rotation in quaternion xyzw
        action_rot = action_gripper_pose[:, 3:7]  # (b, 4) 

        action_grip = action_gripper_pose[:, -1].int()   # (b,)
        return_out = {}

        obs, pcd = gembench_utils._preprocess_inputs_gembench(replay_sample, cameras)
        
        with torch.no_grad():
            pc, img_feat = rvt_utils.get_pc_img_feat(
                obs,
                pcd,
            )
            pc = _ensure_runtime_pointcloud_float32(pc)
            ee_trace_aug_transform = None
            if self._transform_augmentation and backprop:
                ee_trace_aug_transform = self._get_gembench_episode_se3_aug_transform(
                    replay_sample=replay_sample,
                    action_gripper_pose=action_gripper_pose,
                )
                if ee_trace_aug_transform is None:
                    action_trans_con, action_rot, pc, ee_trace_aug_transform = apply_se3_aug_con(
                        pcd=pc,
                        action_gripper_pose=action_gripper_pose,
                        bounds=torch.tensor(self.scene_bounds),
                        trans_aug_range=self._transform_augmentation_xyz.clone().detach(),
                        rot_aug_range=torch.tensor(self._transform_augmentation_rpy),
                        return_aug_transform=True,
                    )
                else:
                    action_trans_con, action_rot, pc = apply_se3_aug_con_with_transform(
                        pcd=pc,
                        action_gripper_pose=action_gripper_pose,
                        aug_transform=ee_trace_aug_transform,
                        ver=2,
                    )
                action_trans_con = torch.tensor(action_trans_con).to(pc.device)
                action_rot = torch.tensor(action_rot).to(pc.device)
            
            # TODO: vectorize
            action_rot = action_rot.cpu().numpy()
            for i, _action_rot in enumerate(action_rot):
                _action_rot = aug_utils.normalize_quaternion(_action_rot)
                if _action_rot[-1] < 0:
                    _action_rot = -_action_rot
                action_rot[i] = _action_rot

            pc, img_feat = rvt_utils.move_pc_in_bound(
                pc, img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
            )
            pc_post_bound = pc
            trace_reference_pc_world, trace_reference_img_feat_world = (
                self._get_training_trace_reference_point_features(
                    replay_sample=replay_sample,
                    cameras=cameras,
                    aug_transform=ee_trace_aug_transform,
                )
            )
            if trace_reference_pc_world is None:
                pc_for_ee_trace = pc_post_bound
            else:
                pc_for_ee_trace = [
                    ref_pc
                    if ref_pc is not None and ref_pc.numel() > 0
                    else current_pc
                    for current_pc, ref_pc in zip(
                        pc_post_bound, trace_reference_pc_world
                    )
                ]
            wpt = [x[:3] for x in action_trans_con]

            wpt_local = []
            rev_trans = []
            for _pc, _wpt in zip(pc, wpt):
                a, b = mvt_utils.place_pc_in_cube(
                    _pc,
                    _wpt,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                wpt_local.append(a.unsqueeze(0))
                rev_trans.append(b)

            wpt_local = torch.cat(wpt_local, axis=0)

            # TODO: Vectorize
            pc = [
                mvt_utils.place_pc_in_cube(
                    _pc,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )[0]
                for _pc in pc_post_bound
            ]

            ee_trace_points = self._get_training_ee_trace_points(
                replay_sample=replay_sample,
                pc=pc_for_ee_trace,
                aug_transform=ee_trace_aug_transform,
            )
            cotracker_trace_overlays = self._get_training_cotracker_trace_overlays(
                replay_sample=replay_sample,
                aug_transform=ee_trace_aug_transform,
            )

            bs = len(pc)
            nc = self._net_mod.num_img
            h = w = self._net_mod.img_size

            if backprop and (self.img_aug != 0):
                img_aug = self.img_aug
            else:
                img_aug = 0

            dyn_cam_info = None
            dataset_trace_reference_pc = self._place_trace_reference_in_current_cube(
                current_pc=pc_post_bound,
                reference_pc=trace_reference_pc_world,
            )
            trace_reference_pc_eff, trace_reference_img_feat_eff = (
                self._resolve_trace_reference_point_features(
                    current_pc=pc,
                    current_img_feat=img_feat,
                    trace_reference_pc_in=(
                        trace_reference_pc_in
                        if trace_reference_pc_in is not None
                        else dataset_trace_reference_pc
                    ),
                    trace_reference_img_feat_in=(
                        trace_reference_img_feat_in
                        if trace_reference_img_feat_in is not None
                        else trace_reference_img_feat_world
                    ),
                )
            )
            self._last_trace_reference_pc_out = self._clone_point_feature_list(
                trace_reference_pc_eff,
                detach=True,
            )
            self._last_trace_reference_img_feat_out = self._clone_point_feature_list(
                trace_reference_img_feat_eff,
                detach=True,
            )

        (
            action_rot_x_one_hot,
            action_rot_y_one_hot,
            action_rot_z_one_hot,
            action_grip_one_hot,  # (bs, 2)
            action_collision_one_hot,  # (bs, 2)
        ) = self._get_one_hot_expert_actions(
            bs, action_rot, action_grip, action_ignore_collisions, device=self._device
        )

        if self.rot_ver == 1:
            rot_x_y = torch.cat(
                [
                    action_rot_x_one_hot.argmax(dim=-1, keepdim=True),
                    action_rot_y_one_hot.argmax(dim=-1, keepdim=True),
                ],
                dim=-1,
            )
            if self.rot_x_y_aug != 0:
                # add random interger between -rot_x_y_aug and rot_x_y_aug to rot_x_y
                rot_x_y += torch.randint(
                    -self.rot_x_y_aug, self.rot_x_y_aug, size=rot_x_y.shape
                ).to(rot_x_y.device)
                rot_x_y %= self._num_rotation_classes

        language_goal = self._format_language_goal(replay_sample["lang_goal"])
        out = self._network(
            pc=pc,
            img_feat=img_feat,
            lang_emb=None,
            img_aug=img_aug,
            wpt_local=wpt_local if self._network.training else None,
            rot_x_y=rot_x_y if self.rot_ver == 1 else None,
            language_goal=language_goal,
            ee_trace_points=ee_trace_points,
            cotracker_trace_overlays=cotracker_trace_overlays,
            trace_sep_state_in=trace_sep_state_in,
            trace_sep_anchor_state_in=trace_sep_anchor_state_in,
            trace_sep_initialized_in=trace_sep_initialized_in,
            trace_sep_reference_features_in=trace_sep_reference_features_in,
            trace_anchor_tokens_in=trace_anchor_tokens_in,
            trace_reference_img_in=trace_reference_img_in,
            trace_reference_pc_in=trace_reference_pc_eff,
            trace_reference_img_feat_in=trace_reference_img_feat_eff,
            trace_sep_reset_mask=trace_sep_reset_mask,
            trace_sep_write_mask=trace_sep_write_mask,
        )
        self._last_trace_sep_state_out = out.get("trace_sep_state_out", None)
        self._last_trace_sep_anchor_state_out = out.get("trace_sep_anchor_state_out", None)
        self._last_trace_sep_initialized_out = out.get("trace_sep_initialized_out", None)
        self._last_trace_sep_reference_features_out = out.get(
            "trace_sep_reference_features_out", None
        )
        self._last_trace_anchor_tokens_out = out.get("trace_anchor_tokens_out", None)
        self._last_trace_reference_img_out = out.get("trace_reference_img_out", None)
        self._maybe_capture_mvt_img(replay_sample, out)
        
        q_trans, rot_q, grip_q, collision_q, y_q, pts = self.get_q(
            out, dims=(bs, nc, h, w)
        )

        action_trans = self.get_action_trans(
            wpt_local, pts, out, dyn_cam_info, dims=(bs, nc, h, w)
        )

        loss_log = {}
        if backprop:
            trans_loss = self._cross_entropy_loss(q_trans, action_trans).mean()  
            rot_loss_x = rot_loss_y = rot_loss_z = 0.0
            grip_loss = 0.0
            collision_loss = 0.0
            if self.add_rgc_loss:
                
                rot_loss_x = self._cross_entropy_loss(
                    rot_q[
                        :,
                        0 * self._num_rotation_classes : 1 * self._num_rotation_classes,
                    ],
                    action_rot_x_one_hot.argmax(-1),
                ).mean()

                rot_loss_y = self._cross_entropy_loss(
                    rot_q[
                        :,
                        1 * self._num_rotation_classes : 2 * self._num_rotation_classes,
                    ],
                    action_rot_y_one_hot.argmax(-1),
                ).mean()

                rot_loss_z = self._cross_entropy_loss(
                    rot_q[
                        :,
                        2 * self._num_rotation_classes : 3 * self._num_rotation_classes,
                    ],
                    action_rot_z_one_hot.argmax(-1),
                ).mean()
                
                grip_loss = self._cross_entropy_loss(
                    grip_q,
                    action_grip_one_hot.argmax(-1),
                ).mean()
                
                collision_loss = self._cross_entropy_loss(
                    collision_q, action_collision_one_hot.argmax(-1)
                ).mean()

            action_loss = (
                trans_loss
                + rot_loss_x
                + rot_loss_y
                + rot_loss_z
                + grip_loss
                + collision_loss
            )
            trace_recon_loss = self._compute_trace_recon_aux_loss(
                replay_sample=replay_sample,
                out=out,
            )
            (
                total_loss,
                weighted_action_loss,
                weighted_trace_recon_loss,
                effective_trace_recon_weight,
            ) = self._weighted_action_and_trace_recon_loss(
                action_loss=action_loss,
                trace_recon_loss=trace_recon_loss,
            )
            if self._grad_accum_counter % self._grad_accum_steps == 0:
                self._optimizer.zero_grad(set_to_none=True)

            (total_loss / self._grad_accum_steps).backward()
            self._grad_accum_counter += 1
            if self._grad_accum_counter % self._grad_accum_steps == 0:
                self._optimizer_step()

            loss_log = {
                "total_loss": total_loss.item(),
                "action_loss": action_loss.item(),
                "trans_loss": trans_loss.item(),
                "rot_loss_x": rot_loss_x.item(),
                "rot_loss_y": rot_loss_y.item(),
                "rot_loss_z": rot_loss_z.item(),
                "grip_loss": grip_loss.item(),
                "collision_loss": collision_loss.item(),
                "trace_recon_loss": (
                    trace_recon_loss.item()
                    if trace_recon_loss is not None
                    else 0.0
                ),
                "weighted_action_loss": weighted_action_loss.item(),
                "weighted_trace_recon_loss": (
                    weighted_trace_recon_loss.item()
                    if weighted_trace_recon_loss is not None
                    else 0.0
                ),
                "action_loss_weight": self._action_loss_weight,
                "trace_recon_weight": self._trace_recon_loss_weight,
                "effective_trace_recon_weight": effective_trace_recon_weight,
                "trace_recon_target_ratio": self._trace_recon_target_ratio,
                "trace_recon_balance_ratio": (
                    (
                        weighted_trace_recon_loss.item()
                        / max(weighted_action_loss.item(), 1e-8)
                    )
                    if weighted_trace_recon_loss is not None
                    and weighted_action_loss.item() > 0.0
                    else 0.0
                ),
                "lr": self._optimizer.param_groups[0]["lr"],
                "action_lr": self._optimizer_group_lrs.get("action_lr", None),
                "paligemma_lr": self._optimizer_group_lrs.get(
                    "paligemma_lr", None
                ),
                "vision_lr": self._optimizer_group_lrs.get("vision_lr", None),
                "gemma_lora_lr": self._optimizer_group_lrs.get(
                    "gemma_lora_lr", None
                ),
                "vision_lora_lr": self._optimizer_group_lrs.get(
                    "vision_lora_lr", None
                ),
            }
            manage_loss_log(self, loss_log, reset_log=reset_log)
            return_out.update(loss_log)

        return return_out


    @torch.no_grad()
    def act(
        self, step: int, observation: dict,visualize=False,visualize_save_dir="", return_gembench_action=False,
    ) -> ActResult:
        language_goal = self._format_language_goal(observation["language_goal"])
        obs, pcd = rlbench_utils._preprocess_inputs(observation, self.cameras)
        pc, img_feat = rvt_utils.get_pc_img_feat(
            obs,
            pcd,
        )
        pc = _ensure_runtime_pointcloud_float32(pc)
        pc, img_feat = rvt_utils.move_pc_in_bound(
            pc, img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
        )
        pc_for_ee_trace = pc
        pc_ori = pc[0].clone()
        img_feat_ori=img_feat[0].clone()
        # TODO: Vectorize
        pc_new = []
        rev_trans = []
        for _pc in pc:
            a, b = mvt_utils.place_pc_in_cube(
                _pc,
                with_mean_or_bounds=self._place_with_mean,
                scene_bounds=None if self._place_with_mean else self.scene_bounds,
            )
            pc_new.append(a)
            rev_trans.append(b)
        pc = pc_new
        ee_trace_points = self._get_eval_ee_trace_points(
            observation=observation,
            pc=pc_for_ee_trace,
            step=step,
        )
        cotracker_trace_overlays = self._get_eval_cotracker_trace_overlays(
            observation=observation,
            step=step,
            pc=pc,
            img_feat=img_feat,
        )
        if os.environ.get("EE_TRACE_DEBUG", "0") == "1":
            print(
                "[EE_TRACE_DEBUG] act",
                step,
                "enabled",
                getattr(self._ee_trace, "enabled", None),
                "trace_points",
                None if ee_trace_points is None else [
                    None if x is None else len(x) for x in ee_trace_points
                ],
                flush=True,
            )

        bs = len(pc)
        nc = self._net_mod.num_img
        h = w = self._net_mod.img_size
        dyn_cam_info = None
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
            trace_sep_cache_keys,
            trace_sep_write_mask,
        ) = self._build_eval_trace_sep_state_inputs(observation, bs)
        if trace_reference_img_in is None and self._trace_reference_img_enabled():
            trace_reference_img_in = self._build_eval_trace_reference_img_inputs(
                observation,
                bs,
            )
            if trace_sep_cache_keys is None:
                tasks = observation.get("tasks", None)
                if isinstance(tasks, str):
                    tasks = [tasks] * bs
                elif tasks is None:
                    tasks = [""] * bs
                else:
                    tasks = [str(task) for task in list(tasks)]
                episode_indices = self._as_int_list(observation.get("episode_idx"), None)
                if episode_indices is None:
                    episode_indices = [0] * bs
                trace_sep_cache_keys = [
                    (str(tasks[idx]), int(episode_indices[idx])) for idx in range(bs)
                ]
        trace_reference_pc_eff, trace_reference_img_feat_eff = (
            self._resolve_trace_reference_point_features(
                current_pc=pc,
                current_img_feat=img_feat,
                trace_reference_pc_in=trace_reference_pc_in,
                trace_reference_img_feat_in=trace_reference_img_feat_in,
            )
        )
        self._last_trace_reference_pc_out = self._clone_point_feature_list(
            trace_reference_pc_eff,
            detach=True,
        )
        self._last_trace_reference_img_feat_out = self._clone_point_feature_list(
            trace_reference_img_feat_eff,
            detach=True,
        )
        out = self._network(
            pc=pc,
            img_feat=img_feat,
            img_aug=0,  # no img augmentation while acting
            language_goal=language_goal,
            ee_trace_points=ee_trace_points,
            cotracker_trace_overlays=cotracker_trace_overlays,
            trace_sep_state_in=trace_sep_state_in,
            trace_sep_anchor_state_in=trace_sep_anchor_state_in,
            trace_sep_initialized_in=trace_sep_initialized_in,
            trace_sep_reference_features_in=trace_sep_reference_features_in,
            trace_anchor_tokens_in=trace_anchor_tokens_in,
            trace_reference_img_in=trace_reference_img_in,
            trace_reference_pc_in=trace_reference_pc_eff,
            trace_reference_img_feat_in=trace_reference_img_feat_eff,
            trace_sep_reset_mask=trace_sep_reset_mask,
            trace_sep_write_mask=trace_sep_write_mask,
        )
        self._maybe_capture_mvt_img(observation, out)

        head_predictions = []
        num_pred_heads = max(1, int(self._num_action_heads))
        for head_idx in range(num_pred_heads):
            q_trans_head = None
            if visualize:
                (
                    q_trans_head,
                    rot_q_head,
                    grip_q_head,
                    collision_q_head,
                    y_q_head,
                    _,
                ) = self.get_q(
                    out,
                    dims=(bs, nc, h, w),
                    only_pred=True,
                    get_q_trans=True,
                    head_idx=head_idx,
                )
            else:
                (
                    _,
                    rot_q_head,
                    grip_q_head,
                    collision_q_head,
                    y_q_head,
                    _,
                ) = self.get_q(
                    out,
                    dims=(bs, nc, h, w),
                    only_pred=True,
                    get_q_trans=False,
                    head_idx=head_idx,
                )
            pred_wpt_head, pred_rot_quat_head, pred_grip_head, pred_coll_head = (
                self.get_pred(
                    out,
                    rot_q_head,
                    grip_q_head,
                    collision_q_head,
                    y_q_head,
                    rev_trans,
                    dyn_cam_info,
                    head_idx=head_idx,
                )
            )
            head_predictions.append(
                {
                    "q_trans": q_trans_head,
                    "pred_wpt": pred_wpt_head,
                    "pred_rot_quat": pred_rot_quat_head,
                    "pred_grip": pred_grip_head,
                    "pred_coll": pred_coll_head,
                }
            )

        self._update_eval_trace_sep_state_cache(
            trace_sep_cache_keys,
            out.get("trace_sep_state_out", None),
            out.get("trace_sep_anchor_state_out", None),
            out.get("trace_sep_initialized_out", None),
            out.get("trace_sep_reference_features_out", None),
            out.get("trace_anchor_tokens_out", None),
            out.get("trace_reference_img_out", None),
            self._last_trace_reference_pc_out,
            self._last_trace_reference_img_feat_out,
            trace_sep_write_mask,
        )
        if out.get("trace_sep_state_out", None) is None:
            self._update_eval_trace_reference_img_cache(
                trace_sep_cache_keys,
                out.get("trace_reference_img_out", None),
            )
        primary_head_prediction = head_predictions[0]
        pred_wpt = primary_head_prediction["pred_wpt"]
        if visualize:
            print("Visualizing")
            save_dir=visualize_save_dir
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            save_dir=os.path.join(save_dir,f"step{str(step)}")
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)

            mvt1_img=out["mvt1_ori_img"][0,:,3:6]
            mvt2_img=out["mvt2_ori_img"][0,:,3:6]
            q_trans = primary_head_prediction["q_trans"]
            q_trans_1=q_trans[0,:,:3].clone().view(224,224,3)
            q_trans_2=q_trans[0,:,3:6].clone().view(224,224,3)
            q_trans_1=apply_channel_wise_softmax(q_trans_1)*100
            q_trans_2=apply_channel_wise_softmax(q_trans_2)*100
            visualize_images(mvt1_img,q_trans_1,save_dir=os.path.join(save_dir,"mvt1"))
            visualize_images(mvt2_img,q_trans_2,save_dir=os.path.join(save_dir,"mvt2"))
            save_point_cloud_with_color(os.path.join(save_dir,"point_cloud.ply"), pc_ori.cpu().numpy(), img_feat_ori.cpu().numpy(), pred_wpt[0].cpu().numpy())
        continuous_action = np.concatenate(
            [
                np.concatenate(
                    (
                        head_prediction["pred_wpt"][0].cpu().numpy(),
                        head_prediction["pred_rot_quat"][0],
                        head_prediction["pred_grip"][0].cpu().numpy(),
                        head_prediction["pred_coll"][0].cpu().numpy(),
                    )
                )
                for head_prediction in head_predictions
            ],
            axis=-1,
        )
        self._ee_trace.record_eval_prediction(pred_wpt[0])

        if return_gembench_action:
            continuous_action = np.concatenate(
                [
                    np.concatenate(
                        (
                            head_prediction["pred_wpt"][0].cpu().numpy(),
                            head_prediction["pred_rot_quat"][0],
                            head_prediction["pred_grip"][0].cpu().numpy(),
                        )
                    )
                    for head_prediction in head_predictions
                ],
                axis=-1,
            )
            return continuous_action
        else:
            return ActResult(continuous_action)



    def get_pred(
        self,
        out,
        rot_q,
        grip_q,
        collision_q,
        y_q,
        rev_trans,
        dyn_cam_info,
        head_idx=0,
    ):
        if self.stage_two:
            assert y_q is None
            mvt1_or_mvt2 = False
        else:
            mvt1_or_mvt2 = True

        pred_wpt_local = self._net_mod.get_wpt(
            out, mvt1_or_mvt2, dyn_cam_info, y_q, head_idx=head_idx
        )

        pred_wpt = []
        for _pred_wpt_local, _rev_trans in zip(pred_wpt_local, rev_trans):
            pred_wpt.append(_rev_trans(_pred_wpt_local))
        pred_wpt = torch.cat([x.unsqueeze(0) for x in pred_wpt])

        pred_rot = torch.cat(
            (
                rot_q[
                    :,
                    0 * self._num_rotation_classes : 1 * self._num_rotation_classes,
                ].argmax(1, keepdim=True),
                rot_q[
                    :,
                    1 * self._num_rotation_classes : 2 * self._num_rotation_classes,
                ].argmax(1, keepdim=True),
                rot_q[
                    :,
                    2 * self._num_rotation_classes : 3 * self._num_rotation_classes,
                ].argmax(1, keepdim=True),
            ),
            dim=-1,
        )
        pred_rot_quat = aug_utils.discrete_euler_to_quaternion(
            pred_rot.cpu(), self._rotation_resolution
        )
        pred_grip = grip_q.argmax(1, keepdim=True)
        pred_coll = collision_q.argmax(1, keepdim=True)

        return pred_wpt, pred_rot_quat, pred_grip, pred_coll


    @torch.no_grad()
    def get_action_trans(
        self,
        wpt_local,
        pts,
        out,
        dyn_cam_info,
        dims,
        head_idx=0,
    ):
        bs, nc, h, w = dims
        wpt_img = self._net_mod.get_pt_loc_on_img(
            wpt_local.unsqueeze(1),
            mvt1_or_mvt2=True,
            dyn_cam_info=dyn_cam_info,
            out=None,
            head_idx=head_idx,
        )
        assert wpt_img.shape[1] == 1
        if self.stage_two:
            wpt_img2 = self._net_mod.get_pt_loc_on_img(
                wpt_local.unsqueeze(1),
                mvt1_or_mvt2=False,
                dyn_cam_info=dyn_cam_info,
                out=out,
                head_idx=head_idx,
            )
            assert wpt_img2.shape[1] == 1

            # (bs, 1, 2 * num_img, 2)
            wpt_img = torch.cat((wpt_img, wpt_img2), dim=-2)
            nc = nc * 2

        # (bs, num_img, 2)
        wpt_img = wpt_img.squeeze(1)

        action_trans = mvt_utils.generate_hm_from_pt(
            wpt_img.reshape(-1, 2),
            (h, w),
            sigma=self.gt_hm_sigma,
            thres_sigma_times=3,
        )
        action_trans = action_trans.view(bs, nc, h * w).transpose(1, 2).clone()

        return action_trans



    def reset(self):
        self._ee_trace.reset_eval_history()
        self._cotracker_trace.reset_eval_history()
        self._eval_trace_sep_state_cache = {}
        self._latest_eval_cotracker_trace_overlays = None
        self._last_trace_reference_img_out = None

    def eval(self):
        self._network.eval()

    def train(self):
        self._network.train()
        if getattr(self._net_mod.mvt1, "memory_position_probe", None) is not None:
            # Freeze running statistics and stochastic layers as well as weights.
            self._net_mod.mvt1.model.eval()
            for module in self._network.modules():
                if isinstance(module, (torch.nn.modules.batchnorm._BatchNorm,
                                       torch.nn.modules.dropout._DropoutNd)):
                    module.eval()
