"""Frozen before-tuning classical detector benchmark for the real_20 probes."""

import csv
from pathlib import Path

import cv2
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROBE_DIRECTORY = REPOSITORY_ROOT / "data/k_probe/real_20"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "outputs/k_probe/baseline"


def _keypoint_coordinates(keypoints):
    """Convert OpenCV keypoints to rounded int32 [x, y] coordinates."""
    if not keypoints:
        return np.empty((0, 2), dtype=np.int32)
    return np.rint([point.pt for point in keypoints]).astype(np.int32)


def detect_shi_tomasi(image, parameters=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    settings = dict(maxCorners=1000, qualityLevel=0.01, minDistance=4,
                    blockSize=3, useHarrisDetector=False)
    settings.update(parameters or {})
    corners = cv2.goodFeaturesToTrack(gray, **settings)
    if corners is None:
        return np.empty((0, 2), dtype=np.int32)
    return np.rint(corners.reshape(-1, 2)).astype(np.int32)


def detect_fast(image, parameters=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    settings = dict(threshold=10, nonmaxSuppression=True)
    settings.update(parameters or {})
    detector = cv2.FastFeatureDetector_create(**settings)
    return _keypoint_coordinates(detector.detect(gray, None))


def detect_harris(image, parameters=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    settings = dict(blockSize=2, ksize=3, k=0.04, response_threshold_fraction=0.01)
    settings.update(parameters or {})
    fraction = settings.pop("response_threshold_fraction")
    response = cv2.cornerHarris(gray, **settings)
    dilated = cv2.dilate(response, None)
    local_maxima = response == dilated
    threshold = fraction * response.max()
    strong = response > threshold
    mask = local_maxima & strong
    y_coordinates, x_coordinates = np.where(mask)
    return np.column_stack((x_coordinates, y_coordinates)).astype(np.int32)


def detect_orb(image, parameters=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    settings = dict(nfeatures=1000)
    settings.update(parameters or {})
    detector = cv2.ORB_create(**settings)
    return _keypoint_coordinates(detector.detect(gray, None))


def run_detectors(image):
    return {
        "shi_tomasi": detect_shi_tomasi(image),
        "fast": detect_fast(image),
        "harris": detect_harris(image),
        "orb": detect_orb(image),
    }


def draw_keypoints(image, keypoints, detector_name):
    annotated = image.copy()
    for x, y in keypoints:
        cv2.circle(annotated, (int(x), int(y)), 3, (0, 255, 0), 1)
    label = f"{detector_name.replace('_', '-').upper()} | {len(keypoints)} keypoints"
    # Black outline keeps the label readable over both light and dark scenes.
    for color, thickness in [((0, 0, 0), 3), ((0, 255, 0), 1)]:
        cv2.putText(
            annotated, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, color, thickness, cv2.LINE_AA,
        )
    return annotated


def save_visualisation(image, keypoints, detector_name, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = draw_keypoints(image, keypoints, detector_name)
    if not cv2.imwrite(str(output_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 98]):
        raise OSError(f"Could not save visualisation: {output_path}")


def save_counts_csv(rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["image", "detector", "num_keypoints"]
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    images = sorted(PROBE_DIRECTORY.glob("*.jpg"))
    assert len(images) == 20, (
        f"Expected exactly 20 JPG probes in {PROBE_DIRECTORY}; found {len(images)}"
    )
    print("=" * 70)
    print("SKD K-target detector baseline")
    print("=" * 70)
    print(f"\nProbe directory: {PROBE_DIRECTORY}")
    print(f"Images found: {len(images)}")
    rows = []
    for index, path in enumerate(images, 1):
        print("\n" + "-" * 70)
        print(f"[{index:02}/{len(images)}] Processing {path.name}")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not load probe image: {path}")
        for detector_name, keypoints in run_detectors(image).items():
            print(f"  {detector_name:<13} {len(keypoints):>6} keypoints")
            save_visualisation(
                image, keypoints, detector_name,
                OUTPUT_DIRECTORY / detector_name / path.name,
            )
            rows.append({
                "image": path.name,
                "detector": detector_name,
                "num_keypoints": len(keypoints),
            })
    csv_path = OUTPUT_DIRECTORY / "detector_counts.csv"
    save_counts_csv(rows, csv_path)
    print(f"\nProcessed {len(images)} images; saved {len(rows)} detector results.")
    print(f"Visualisations: {OUTPUT_DIRECTORY}")
    print(f"Counts CSV: {csv_path}")


if __name__ == "__main__":
    main()
