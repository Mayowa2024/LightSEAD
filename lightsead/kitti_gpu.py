"""Streaming CUDA KLT and relative pose for KITTI grayscale frames."""

import poselib
import torch

from .gpu_klt import Tracker
from .tracking import detect_points, fit_pose, pinhole_camera, prepare_frame


class GpuFrontend:
    def __init__(self, model, mode, intrinsics, height, width):
        self.model = model
        self.mode = mode
        self.tracker = Tracker("cuda")
        self.camera = pinhole_camera(
            (intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]), height, width,
        )
        self.cache = None

    @torch.inference_mode()
    def track(self, index, source, target):
        if self.cache is not None and self.cache[0] == index:
            _, raw, pyramid = self.cache
        else:
            raw, pyramid = prepare_frame(source, "cuda", self.tracker)
        xy = detect_points(self.model, raw, self.mode, 500)
        raw_next, next_pyramid = prepare_frame(target, "cuda", self.tracker)
        packed = self.tracker.track(pyramid, next_pyramid, xy).cpu().numpy()
        self.cache = index + 1, raw_next, next_pyramid
        valid = packed[:, 4] > 0
        return len(xy), packed[valid, :2], packed[valid, 2:4]

    def pose(self, source, target):
        return fit_pose(poselib.estimate_relative_pose, self.camera, source, target)
