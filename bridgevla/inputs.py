from dataclasses import dataclass
from typing import Protocol, Iterable
import numpy as np

IMAGE_SIZE = 256
SCENE_BOUNDS = [-.6, -.35, .6, .6, .35, 1.35]
CAMERAS = ()


@dataclass
class ActResult:
    action: np.ndarray


class Benchmark(Protocol):
    def batches(self) -> Iterable[dict]: ...
    def reset(self) -> dict: ...
    def step(self, action: np.ndarray) -> tuple: ...


def _preprocess_inputs(sample, cameras):
    obs, points = [], []
    for camera in cameras:
        if camera in sample:
            rgb, xyz = sample[camera]["rgb"], sample[camera]["pcd"]
        else:
            rgb, xyz = sample[camera + "_rgb"], sample[camera + "_point_cloud"]
        if rgb.ndim == 5:
            rgb, xyz = rgb.flatten(1, 2), xyz.flatten(1, 2)
        obs.append([(rgb.float() / 255.) * 2. - 1., xyz])
        points.append(xyz)
    return obs, points


_preprocess_inputs_gembench = _preprocess_inputs
