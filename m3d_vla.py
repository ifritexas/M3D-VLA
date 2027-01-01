"""Benchmark-neutral entry points for M3D-VLA."""
import os
from pathlib import Path
import torch
from bridgevla.inputs import Benchmark, SCENE_BOUNDS
from bridgevla.training import train_epoch


def configure():
    for key, value in {
        "ENABLE_TRACE_MEMORY_TOKEN": "1", "TRACE_MEMORY_MODE": "recurrent",
        "TRACE_ANCHOR_NUM_TOKENS": "0", "TRACE_ANCHOR_MODE": "",
        "TRACE_SEP_NUM_TOKENS": "4", "TRACE_SEP_STATE_DIM": "256",
        "TRACE_SEP_WRITE_STRIDES": "1,1,1,1", "TRACE_SEP_SLOT_TOKENS": "1,1,1,1",
        "TRACE_SEP_EMA": "0.5", "TRACE_BLOCK_MEMORY_TRACE_ATTENTION": "1",
        "INCLUDE_STAGE2_TRACE_GROUP_INPUT": "1", "ENABLE_STAGE2_TRACE": "0",
        "DISABLE_TRACE_GROUP_INPUT": "0", "EE_TRACE_DISABLED_ARM": "",
    }.items():
        os.environ.setdefault("BRIDGEVLA_" + key, value)


def build_agent(arms, cameras, pretrain, device="cuda:0", training=True,
                bounds=SCENE_BOUNDS, checkpoint=None, min_length=20.0):
    if arms not in (1, 2) or not cameras:
        raise ValueError("Specify one or two arms and at least one camera")
    configure()
    from bridgevla import config
    from bridgevla.mvt import config as model_config
    from bridgevla.mvt.mvt import MVT
    from bridgevla.models.bridgevla_agent import RVTAgent
    from bridgevla.utils.rvt_utils import get_num_feat, load_agent
    exp = config.get_cfg_defaults()
    exp.rvt.enable_ee_trace = True
    exp.rvt.ee_trace_min_length = float(min_length)
    exp.rvt.place_with_mean = False
    exp.rvt.img_aug = 0.
    exp.peract.transform_augmentation_rpy = [0., 0., 45.]
    cfg = model_config.get_cfg_defaults()
    cfg.merge_from_file(str(Path(__file__).parent / "bridgevla/mvt/configs/rvt2.yaml"))
    cfg.feat_dim = get_num_feat(exp.peract)
    device = torch.device(device)
    net = MVT(renderer_device=device, load_pretrain=True, pretrain_path=str(pretrain),
              train_paligemma_base=True, num_action_heads=arms, **cfg).to(device)
    agent = RVTAgent(network=net, image_resolution=[256, 256], stage_two=cfg.stage_two,
                     rot_ver=cfg.rot_ver, cameras=list(cameras), scene_bounds=list(bounds),
                     **exp.peract, **exp.rvt)
    agent.build(training=training, device=device)
    if checkpoint:
        load_agent(str(checkpoint), agent)
    return agent


@torch.no_grad()
def rollout(agent, benchmark: Benchmark, limit):
    agent.eval()
    agent.reset()
    observation = benchmark.reset()
    for step in range(limit):
        action = agent.act(step, observation).action
        observation, done, success = benchmark.step(action)
        if done:
            return success
    return False
