"""Evaluate the online LightSEAD tracker and PoseLib on KITTI 06."""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch

from lightsead import LightSEADTracker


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
    parser.add_argument("--engine", type=Path, help="TensorRT engine for the selected mode")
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
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    cv.setNumThreads(8)
    cv.ocl.setUseOpenCL(False)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = False
    try:
        tracker = LightSEADTracker(
            mode=args.mode, engine=args.engine,
            intrinsics=(intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]),
        )
    except ImportError as exc:
        parser.error(f"pose evaluation requires the pose extra and TensorRT when using --engine: {exc}")
    frames = [cv.imread(str(path), cv.IMREAD_GRAYSCALE) for path in paths]
    if any(frame is None or frame.shape != (370, 1226) for frame in frames):
        parser.error("expected rectified 370×1226 grayscale frames")
    for frame in frames[:33]:
        tracker.update(frame)
    tracker.reset()
    tracker.update(frames[0])

    references = np.linalg.solve(poses[1:], poses[:-1])
    rows = []
    for i, (frame, reference) in enumerate(zip(frames[1:], references)):
        torch.cuda.synchronize()
        start = perf_counter()
        result = tracker.update(frame)
        torch.cuda.synchronize()
        elapsed_ms = (perf_counter() - start) * 1000
        rotation, translation = pose_errors(result.pose, reference)
        rows.append(dict(pair=i, points=len(result.ids), tracks=int((~result.is_new).sum()),
                         births=int(result.is_new.sum()), inliers=result.pose[0] if result.pose else 0,
                         pose_ok=int(result.pose is not None), rotation_deg=rotation,
                         translation_deg=translation, frontend_ms=elapsed_ms))
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    errors = [max(row["rotation_deg"], row["translation_deg"]) for row in rows]
    median, p95 = np.percentile([row["frontend_ms"] for row in rows], [50, 95])
    backend = "TensorRT" if args.engine else "PyTorch CUDA"
    print(f"{args.mode.title()} ({backend}) | {torch.cuda.get_device_name()} | {len(rows)} pairs")
    print(f"Frontend median / p95: {median:.2f} / {p95:.2f} ms")
    print(f"Pose failures: {sum(not row['pose_ok'] for row in rows)}")
    print("Pose AUC @5 / @10 / @20 degrees (%)", *(f"{auc(errors, t):.2f}" for t in (5, 10, 20)))


if __name__ == "__main__":
    main()
