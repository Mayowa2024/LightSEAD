"""Image-only streaming keypoint tracking with optional relative pose."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch

from .detector import LightSEAD, resize


@dataclass(frozen=True)
class TrackingResult:
    ids: np.ndarray
    points: np.ndarray
    is_new: np.ndarray
    previous_points: np.ndarray
    pose: tuple[int, np.ndarray, np.ndarray] | None


def prepare_frame(image, device, tracker):
    pixels = np.require(image, requirements=("C", "W"))
    raw = torch.from_numpy(pixels)[None, None].pin_memory().to(device, non_blocking=True)
    return raw, tracker.prepare(raw)


def detect_points(model, raw, mode, budget):
    height, width = raw.shape[-2:]
    scale = min(1.0, 960 / max(height, width))
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    image = resize(raw.float().div_(255), (h, w))
    if mode == "coarse":
        image = resize(image, ((h + 1) // 2, (w + 1) // 2))
    points, _ = model.detect(image.expand(-1, 3, -1, -1).contiguous(),
                             image_shape=(height, width), spatial_balanced=True,
                             max_points=budget, return_tensors=True)
    return points


def fit_pose(estimator, camera, source, target):
    if len(source) < 5:
        return None
    try:
        pose, info = estimator(
            source, target, camera, camera,
            dict(max_epipolar_error=1.0, success_prob=0.999,
                 min_iterations=20, max_iterations=1000, seed=42),
        )
    except (RuntimeError, ValueError):
        return None
    count = int(np.count_nonzero(info["inliers"]))
    if count < 5 or not np.isfinite(pose.R).all() or not np.isfinite(pose.t).all():
        return None
    return count, pose.R, np.asarray(pose.t).ravel()


def pinhole_camera(intrinsics, height, width):
    fx, fy, cx, cy = intrinsics
    return dict(model="PINHOLE", width=width, height=height, params=[fx, fy, cx, cy])


def select_births(candidates, tracked, limit, radius):
    if limit == 0:
        return candidates[:0]
    cells = {}
    selected = []

    def cell(point):
        return int(point[0] // radius), int(point[1] // radius)

    for point in tracked:
        cells.setdefault(cell(point), []).append(point.tolist())
    for point in candidates:
        px, py = point.tolist()
        x, y = cell(point)
        if any((px - qx)**2 + (py - qy)**2 <= radius**2
               for i in range(x-1, x+2) for j in range(y-1, y+2)
               for qx, qy in cells.get((i, j), ())):
            continue
        selected.append(point)
        cells.setdefault((x, y), []).append((px, py))
        if len(selected) == limit:
            break
    return np.asarray(selected, dtype=np.float32).reshape(-1, 2)


def select_gpu_births(candidates, tracked, limit, radius):
    from .gpu_replenish import select_births_gpu

    active = torch.from_numpy(tracked).to(candidates.device)
    mask = select_births_gpu(candidates, active, limit, radius)
    packed = torch.cat((candidates, mask[:, None]), dim=1).cpu().numpy()
    return packed[packed[:, 2] != 0, :2]


def count_occupied_cells(points, image_shape):
    """Count occupied cells in the detector's 16 by 8 pixel-space grid."""
    height, width = image_shape
    cols = np.clip((points[:, 0] * (16 / width)).astype(np.intp), 0, 15)
    rows = np.clip((points[:, 1] * (8 / height)).astype(np.intp), 0, 7)
    return np.count_nonzero(np.bincount(rows * 16 + cols, minlength=128))


class LightSEADTracker:
    """Track across one stream of same-sized grayscale frames on a CUDA GPU.

    Supply (fx, fy, cx, cy) for optional relative pose on rectified images.
    An optional TensorRT engine must support the detector input shape for the
    chosen mode. Call reset() before starting a different stream.
    """

    def __init__(self, *, mode="coarse", max_points=500, replenish_radius=5.0,
                 device="cuda", weights=None, engine=None, intrinsics=None, gpu_replenishment=True,
                 replenish_below=300, replenish_below_cells=None, pose_max_tracks=None):
        if engine is not None and weights is not None:
            raise ValueError("pass either weights or engine")
        if mode not in ("full", "coarse"):
            raise ValueError("mode must be full or coarse")
        if type(max_points) is not int or max_points < 1:
            raise ValueError("max_points must be a positive integer")
        if not np.isfinite(replenish_radius) or replenish_radius <= 0:
            raise ValueError("replenish_radius must be finite and positive")
        if replenish_below is not None and (type(replenish_below) is not int
                                            or replenish_below < 1):
            raise ValueError("replenish_below must be a positive integer")
        if replenish_below_cells is not None and (type(replenish_below_cells) is not int
                                                  or not 1 <= replenish_below_cells <= 128):
            raise ValueError("replenish_below_cells must be between 1 and 128")
        if pose_max_tracks is not None and (type(pose_max_tracks) is not int or pose_max_tracks < 5):
            raise ValueError("pose_max_tracks must be at least 5")
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("LightSEADTracker requires CUDA")
        if intrinsics is not None:
            intrinsics = np.asarray(intrinsics, dtype=float)
            if (intrinsics.shape != (4,) or not np.isfinite(intrinsics).all()
                    or (intrinsics[:2] <= 0).any()):
                raise ValueError("intrinsics must be (fx, fy, cx, cy) with positive focal lengths")
            from poselib import estimate_relative_pose
            self._estimator = estimate_relative_pose
        self._intrinsics = intrinsics
        from .gpu_klt import Tracker
        self._tracker = Tracker(self.device)
        self._model = (
            LightSEAD.from_pretrained(device=self.device, mode=mode, weights=weights)
            if engine is None else LightSEAD.from_engine(engine, device=self.device, mode=mode)
        )
        self._mode = mode
        self._budget = max_points
        self._radius = replenish_radius
        self._gpu_replenishment = gpu_replenishment
        self._replenish_below = max_points if replenish_below is None else min(replenish_below, max_points)
        self._replenish_below_cells = replenish_below_cells
        self._pose_max_tracks = pose_max_tracks
        self.reset()

    def reset(self):
        """Discard the previous frame and restart the ID counter."""
        self._pyramid = None
        self._shape = None
        self._ids = np.empty(0, dtype=np.int64)
        self._points = torch.empty((0, 2), dtype=torch.float32, device=self.device)
        self._next_id = 0

    @torch.inference_mode()
    def update(self, frame):
        """Accept a uint8 grayscale or RGB NumPy image, or a PIL image.

        previous_points aligns with points[~is_new], both in original image pixels.
        pose, when available, is (inlier_count, rotation, translation_direction).
        """
        image = np.array(frame.convert("L")) if isinstance(frame, Image.Image) else np.asarray(frame)
        if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3:
            image = np.array(Image.fromarray(image).convert("L"))
        if image.ndim != 2 or image.dtype != np.uint8 or min(image.shape) < 17:
            raise ValueError("expected a grayscale or RGB uint8 image at least 17 pixels on each side")
        if self._shape is not None and image.shape != self._shape:
            raise ValueError("frame dimensions changed; call reset() before starting a new stream")
        with torch.cuda.device(self.device):
            return self._update(image)

    def _update(self, image):
        raw, pyramid = prepare_frame(image, self.device, self._tracker)
        previous = tracked = np.empty((0, 2), dtype=np.float32)
        ids = self._ids
        if self._pyramid is not None:
            packed = self._tracker.track(self._pyramid, pyramid, self._points).cpu().numpy()
            valid = packed[:, 4] > 0
            previous, tracked = packed[valid, :2], packed[valid, 2:4]
            ids = ids[valid]
        pose = None
        if self._intrinsics is not None:
            camera = pinhole_camera(self._intrinsics, *image.shape)
            # IDs increase at birth, so surviving rows are already oldest first.
            pose = fit_pose(self._estimator, camera, previous[:self._pose_max_tracks],
                            tracked[:self._pose_max_tracks])
        remaining = self._budget - len(ids)
        births = tracked[:0]
        needs_points = len(ids) < self._replenish_below
        if remaining and not needs_points and self._replenish_below_cells is not None:
            needs_points = count_occupied_cells(tracked, image.shape) < self._replenish_below_cells
        if needs_points:
            candidates = detect_points(self._model, raw, self._mode, self._budget).float()
            if self._gpu_replenishment:
                births = select_gpu_births(candidates, tracked, remaining, self._radius)
            else:
                births = select_births(candidates.cpu().numpy(), tracked, remaining, self._radius)
        points = np.concatenate((tracked, births))
        is_new = np.arange(len(points)) >= len(ids)
        next_id = self._next_id + len(births)
        ids = np.concatenate((ids, np.arange(self._next_id, next_id, dtype=np.int64)))
        self._points = torch.from_numpy(points).to(self.device)
        self._ids = ids.copy()
        self._shape, self._pyramid, self._next_id = image.shape, pyramid, next_id
        return TrackingResult(ids, points, is_new, previous, pose)
