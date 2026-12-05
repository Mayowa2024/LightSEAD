"""Evaluate LightSEAD + forward-backward KLT on KITTI odometry sequence 06."""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image
import torch

from lightsead import LightSEAD


def track(source, target, points):
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 30, 0.01),
                   minEigThreshold=0.0001)
    original = points
    points = np.asarray(points, np.float32)
    if not len(points):
        return points, points
    projected, status, _ = cv.calcOpticalFlowPyrLK(source, target, points, None, **options)
    good = status.ravel().astype(bool) & np.isfinite(projected).all(1)
    good &= (projected >= 0).all(1) & (projected < target.shape[::-1]).all(1)
    valid_indices = np.flatnonzero(good)
    source_points, target_points = points[good], projected[good]
    if not len(source_points):
        return source_points, target_points
    returned, status, _ = cv.calcOpticalFlowPyrLK(target, source, target_points, None, **options)
    good = status.ravel().astype(bool) & np.isfinite(returned).all(1)
    good &= (returned >= 0).all(1) & (returned < source.shape[::-1]).all(1)
    good &= np.linalg.norm(returned - source_points, axis=1) <= 1.0
    return original[valid_indices[good]], target_points[good]


def estimate_pose(source, target, intrinsics):
    if len(source) < 5:
        return None
    cv.setRNGSeed(42)
    try:
        essential, mask = cv.findEssentialMat(
            source, target, intrinsics, method=cv.RANSAC, prob=0.99999,
            threshold=2.5, maxIters=1000,
        )
        if essential is None or mask is None:
            return None
        best = None
        for block in essential.reshape(-1, 3, 3):
            count, rotation, translation, *_ = cv.recoverPose(
                block, source, target, intrinsics, distanceThresh=1e9, mask=mask.copy(),
            )
            if count >= 5 and (best is None or count > best[0]):
                best = count, rotation, translation.ravel()
        return best
    except cv.error:
        return None


def angle(cosine):
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def pose_errors(estimate, reference):
    if estimate is None:
        return np.inf, np.inf
    _, rotation, translation = estimate
    true_rotation, true_translation = reference[:3, :3], reference[:3, 3]
    rotation_error = angle((np.trace(rotation.T @ true_rotation) - 1) / 2)
    baseline = np.linalg.norm(true_translation)
    if baseline < 1e-6:
        return rotation_error, np.inf
    direction_error = angle((translation @ true_translation) / (np.linalg.norm(translation) * baseline))
    return rotation_error, min(direction_error, 180 - direction_error)


def auc(errors, threshold):
    errors = np.r_[0, np.sort(errors)]
    recall = np.linspace(0, 1, len(errors))
    stop = np.searchsorted(errors, threshold)
    x = np.r_[errors[:stop], threshold]
    y = np.r_[recall[:stop], recall[stop - 1]]
    return 100 * np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2) / threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="KITTI odometry root with sequences/ and poses/")
    parser.add_argument("--mode", choices=("full", "coarse"), default="coarse")
    parser.add_argument("--frontend", choices=("gpu", "legacy"), default="gpu",
                        help="gpu: fused CUDA KLT and PoseLib; legacy: CPU KLT and OpenCV pose")
    parser.add_argument("--output", type=Path, default=Path("kitti06_pairs.csv"))
    args = parser.parse_args()
    sequence = args.dataset / "sequences" / "06"
    paths = sorted((sequence / "image_0").glob("*.png"))
    if [p.stem for p in paths] != [f"{i:06d}" for i in range(1101)]:
        parser.error("expected all 1,101 image_0 frames for sequence 06")
    projection = next(line for line in (sequence / "calib.txt").read_text().splitlines()
                      if line.startswith("P0:"))
    projection = np.fromstring(projection.partition(":")[2], sep=" ").reshape(3, 4)
    if not np.allclose(projection[:, 3], 0):
        parser.error("expected KITTI left-camera P0 with zero translation")
    intrinsics = projection[:, :3]
    poses = np.repeat(np.eye(4)[None], len(paths), axis=0)
    poses[:, :3] = np.loadtxt(args.dataset / "poses" / "06.txt").reshape(-1, 3, 4)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    legacy = args.frontend == "legacy"
    torch.use_deterministic_algorithms(legacy)
    torch.backends.cuda.matmul.allow_tf32 = False
    cv.setNumThreads(8)
    cv.ocl.setUseOpenCL(False)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = legacy
    model = LightSEAD.from_pretrained(device="cuda", mode=args.mode)
    gpu = None
    if not legacy:
        sample = cv.imread(str(paths[0]), cv.IMREAD_GRAYSCALE)
        if sample is None:
            parser.error(f"cannot decode {paths[0]}")
        try:
            from lightsead.kitti_gpu import GpuFrontend

            gpu = GpuFrontend(model, args.mode, intrinsics, *sample.shape)
        except ImportError as exc:
            parser.error(f"GPU frontend requires the pose extra: {exc}")
    rows = []
    for i in [*range(8), *range(1100)]:
        source = cv.imread(str(paths[i]), cv.IMREAD_GRAYSCALE)
        target = cv.imread(str(paths[i + 1]), cv.IMREAD_GRAYSCALE)
        if source is None or target is None or source.shape != target.shape:
            parser.error(f"cannot decode equal-sized frames for pair {i}")
        start = perf_counter()
        if gpu is None:
            xy, _ = model.detect(Image.fromarray(source), spatial_balanced=True, max_points=500)
            count = len(xy)
            p, q = track(source, target, xy)
            estimate = estimate_pose(p, q, intrinsics)
        else:
            count, p, q = gpu.track(i, source, target)
            estimate = gpu.pose(p, q)
        elapsed_ms = (perf_counter() - start) * 1000
        rotation, translation = pose_errors(estimate, np.linalg.solve(poses[i + 1], poses[i]))
        rows.append(dict(pair=i, points=count, tracks=len(p), inliers=estimate[0] if estimate else 0,
                         pose_ok=int(estimate is not None), rotation_deg=rotation,
                         translation_deg=translation, frontend_ms=elapsed_ms))
    rows = rows[8:]
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    errors = [max(row["rotation_deg"], row["translation_deg"]) for row in rows]
    median, p95 = np.percentile([row["frontend_ms"] for row in rows], [50, 95])
    print(f"Frontend ({args.mode}, {args.frontend}) median / p95: {median:.2f} / {p95:.2f} ms")
    print("Pose AUC @5 / @10 / @20 degrees (%)", *(f"{auc(errors, t):.2f}" for t in (5, 10, 20)))


if __name__ == "__main__":
    main()
