"""Detect LightSEAD keypoints in an image."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from lightsead import LightSEAD
from lightsead.detector import resize

load_model = LightSEAD.from_pretrained
detect = LightSEAD.detect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("keypoints.npz"))
    parser.add_argument("--mode", choices=("full", "coarse"), default="full")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--weights", type=Path, help="Path to a LightSEAD state dictionary")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--max-points", type=int, help="Keypoint ceiling (default: 500 with NMS, uncapped otherwise)")
    parser.add_argument("--nms-radius", type=int, default=0, help="NMS radius in response-map pixels")
    parser.add_argument("--spatial-balanced", action="store_true",
                        help="Use grid-balanced selection with a default budget of 500")
    parser.add_argument("--verbose", action="store_true", help="Print keypoint count and stage timings")
    parser.add_argument("--save-image", type=Path, help="Save an image with keypoint overlays")
    parser.add_argument("--show", action="store_true", help="Open the annotated image in the system viewer")
    args = parser.parse_args()
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.max_points is not None and args.max_points < 1:
        parser.error("--max-points must be positive")
    if args.nms_radius < 0:
        parser.error("--nms-radius must be nonnegative")
    if args.spatial_balanced and (args.threshold is not None or args.nms_radius):
        parser.error("--spatial-balanced uses its own suppression and no score threshold")
    model = load_model(args.device, weights=args.weights)
    with Image.open(args.image) as image:
        xy, scores = detect(
            model, image, mode=args.mode, threshold=args.threshold,
            max_points=args.max_points, nms_radius=args.nms_radius,
            spatial_balanced=args.spatial_balanced, verbose=args.verbose,
        )
        if args.save_image is not None or args.show:
            annotated = model.visualize(image, xy)
            if args.save_image is not None:
                annotated.save(args.save_image)
            if args.show:
                annotated.show()
    with args.output.open("wb") as output:
        np.savez_compressed(output, xy=xy, scores=scores)


if __name__ == "__main__":
    main()
