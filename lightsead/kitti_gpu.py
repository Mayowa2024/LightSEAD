"""Streaming CUDA KLT and relative pose for KITTI grayscale frames."""

import numpy as np
import poselib
import torch

from .detector import resize
from .gpu_klt import Tracker


class GpuFrontend:
    def __init__(self, model, mode, intrinsics, height, width):
        self.model = model
        self.mode = mode
        self.tracker = Tracker("cuda")
        self.camera = dict(model="PINHOLE", width=width, height=height,
                           params=[intrinsics[0, 0], intrinsics[1, 1],
                                   intrinsics[0, 2], intrinsics[1, 2]])
        self.cache = None

    def prepare(self, image):
        raw = torch.from_numpy(image)[None, None].pin_memory().to("cuda", non_blocking=True)
        return raw, self.tracker.prepare(raw)

    @torch.inference_mode()
    def track(self, index, source, target):
        if self.cache is not None and self.cache[0] == index:
            _, raw, pyramid = self.cache
        else:
            raw, pyramid = self.prepare(source)
        height, width = source.shape
        scale = min(1.0, 960 / max(height, width))
        h, w = max(1, round(height * scale)), max(1, round(width * scale))
        image = resize(raw.float().div_(255), (h, w))
        if self.mode == "coarse":
            image = resize(image, ((h + 1) // 2, (w + 1) // 2))
        xy, _ = self.model.detect(image.expand(-1, 3, -1, -1).contiguous(),
                                  image_shape=(height, width), spatial_balanced=True,
                                  max_points=500, return_tensors=True)
        raw_next, next_pyramid = self.prepare(target)
        packed = self.tracker.track(pyramid, next_pyramid, xy).cpu().numpy()
        self.cache = index + 1, raw_next, next_pyramid
        valid = packed[:, 4] > 0
        return len(xy), packed[valid, :2], packed[valid, 2:4]

    def pose(self, source, target):
        if len(source) < 5:
            return None
        try:
            pose, info = poselib.estimate_relative_pose(
                source, target, self.camera, self.camera,
                dict(max_epipolar_error=1.0, success_prob=0.999,
                     min_iterations=20, max_iterations=1000, seed=42),
            )
        except (RuntimeError, ValueError):
            return None
        count = int(np.count_nonzero(info["inliers"]))
        if count < 5 or not np.isfinite(pose.R).all() or not np.isfinite(pose.t).all():
            return None
        return count, pose.R, np.asarray(pose.t).ravel()
