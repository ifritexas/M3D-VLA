# Adapted from https://github.com/NVlabs/RVT/blob/master/rvt/config.py
import os

from yacs.config import CfgNode as CN

_C = CN()

_C.agent = "our"
_C.tasks = ""
_C.exp_id = "def"
# bs per device, effective bs is scaled by num device
_C.bs = 4
_C.epochs = 100
# number of dataloader workers, >= 0
_C.num_workers = 0
# 'transition_uniform' or 'task_uniform'
_C.sample_distribution_mode = 'transition_uniform'
# Optional custom task sampling weights/probabilities for multi-task training.
# Supported formats:
# 1) "0.42,0.07,0.51" (same order as tasks)
# 2) "task_a:0.42,task_b:0.07,task_c:0.51"
_C.task_sampling_probs = ""
_C.train_iter = 16 * 10000
_C.use_scheduler = False
# arguments present in both peract and rvt
# some of them donot support every possible combination in peract
_C.peract = CN()
_C.peract.lambda_weight_l2 = 0.0
# lr should be thought on per sample basis
# effective lr is multiplied by bs * num_devices
_C.peract.lr = 2.5e-5
_C.peract.optimizer_type =  "adam" # "lamb"
_C.peract.add_rgc_loss = True
_C.peract.num_rotation_classes = 72
_C.peract.transform_augmentation = True
_C.peract.transform_augmentation_xyz = [0.125, 0.125, 0.125]
_C.peract.transform_augmentation_rpy = [0.0, 0.0, 0.0]

# arguments present in only rvt and not peract
_C.rvt = CN()
_C.rvt.gt_hm_sigma = 1.5
_C.rvt.img_aug = 0.1
_C.rvt.place_with_mean = True
_C.rvt.move_pc_in_bound = True
_C.rvt.enable_ee_trace = False
_C.rvt.ee_trace_render_views = "top,front,right"
_C.rvt.ee_trace_replace_prob = 1.0
_C.rvt.ee_trace_view_replace_prob = 1.0
_C.rvt.ee_trace_per_trace_drop_prob = 0.0
_C.rvt.ee_trace_sync_views = False
_C.rvt.ee_trace_episode_sampling = True
_C.rvt.ee_trace_resample_each_access = False
_C.rvt.ee_trace_history_stride = 1
_C.rvt.ee_trace_window_size = 40
_C.rvt.ee_trace_max_length = 0.0
_C.rvt.ee_trace_distance_window = 0.75
_C.rvt.ee_trace_min_motion = 1.0
_C.rvt.ee_trace_min_length = 20.0
_C.rvt.ee_trace_alpha = 1.0
_C.rvt.ee_trace_alpha_decay = False
_C.rvt.ee_trace_linewidth = 4
_C.rvt.ee_trace_arrow_length = 10
_C.rvt.ee_trace_arrow_angle = 35.0
_C.rvt.ee_trace_train_jitter_min_px = 0.0
_C.rvt.ee_trace_train_jitter_max_px = 0.0
_C.rvt.enable_cotracker_trace = False
_C.rvt.cotracker_trace_render_views = "top,front,right"
_C.rvt.cotracker_trace_alpha = 1.0
_C.rvt.cotracker_trace_begin_track_step = 12
_C.rvt.cotracker_trace_redraw_frequency = 25
_C.rvt.cotracker_trace_num_points = 5
_C.rvt.cotracker_trace_buffer_size = 12
_C.rvt.cotracker_trace_window_size = 12
_C.rvt.cotracker_trace_grid_size = 40
_C.rvt.cotracker_trace_min_motion = 1.0
_C.rvt.cotracker_trace_repo_root = os.environ.get(
    "BRIDGEVLA_COTRACKER_ROOT", "",

)
_C.rvt.cotracker_trace_checkpoint = os.environ.get(
    "BRIDGEVLA_COTRACKER_CHECKPOINT", "",

)

# arguments present in peract official
_C.peract_official = CN()
_C.peract_official.cfg_path = "configs/peract_official_config.yaml"


def get_cfg_defaults():
    """Get a yacs CfgNode object with default values for my_project."""
    return _C.clone()
