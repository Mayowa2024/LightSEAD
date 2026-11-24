"""Detect LightSEAD keypoints in an image."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn.functional import interpolate, max_pool2d

from skd.models.encoder import SKDEncoder
from skd.models.heads import KHead

WEIGHTS = Path(__file__).resolve().with_name("lightsead.pt")


class LightSEAD(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SKDEncoder()
        self.k_head = KHead()

    def forward(self, image):
        return self.k_head(self.encoder(image))


def load_model(device="cpu"):
    model = LightSEAD()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def resize(image, shape):
    return interpolate(image, size=shape, mode="bilinear", align_corners=False, antialias=True)


@torch.inference_mode()
def detect(model, image, *, mode="full", threshold=0.5, max_points=None, nms_radius=0):
    """Return (x, y) coordinates in input-image pixels and their scores."""
    if mode not in ("full", "coarse"):
        raise ValueError("mode must be full or coarse")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if max_points is not None and max_points < 1:
        raise ValueError("max_points must be positive")

    if nms_radius < 0:
        raise ValueError("nms_radius must be nonnegative")

    rgb = np.array(image.convert("RGB"), copy=True)
    height, width = rgb.shape[:2]
    scale = min(1.0, 960 / max(height, width))
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()[None].float().div_(255)
    if (h, w) != (height, width):
        tensor = resize(tensor, (h, w))
    tensor = tensor.to(next(model.parameters()).device)
    if mode == "coarse":
        tensor = resize(tensor, ((h + 1) // 2, (w + 1) // 2))
    probabilities = model(tensor).float().sigmoid()[0, 0]
    keep = probabilities >= threshold
    if nms_radius:
        local_maxima = max_pool2d(
            probabilities[None], 2 * nms_radius + 1, stride=1, padding=nms_radius
        )[0]
        keep &= probabilities == local_maxima
    y, x = torch.where(keep)
    scores = probabilities[y, x].cpu().numpy()
    xy = torch.stack((x, y), dim=1).cpu().numpy().astype(np.float64)
    if mode == "coarse":
        sh, sw = probabilities.shape
        xy = (xy + 0.5) * (w / sw, h / sh) - 0.5
    xy /= (w / width, h / height)
    order = np.lexsort((xy[:, 0], xy[:, 1], -scores))[:max_points]
    return xy[order], scores[order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("keypoints.npz"))
    parser.add_argument("--mode", choices=("full", "coarse"), default="full")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-points", type=int)
    parser.add_argument("--nms-radius", type=int, default=0, help="NMS radius in response-map pixels")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.max_points is not None and args.max_points < 1:
        parser.error("--max-points must be positive")
    if args.nms_radius < 0:
        parser.error("--nms-radius must be nonnegative")
    model = load_model(args.device)
    with Image.open(args.image) as image:
        xy, scores = detect(
            model, image, mode=args.mode, threshold=args.threshold,
            max_points=args.max_points, nms_radius=args.nms_radius,
        )
    with args.output.open("wb") as output:
        np.savez_compressed(output, xy=xy, scores=scores)


if __name__ == "__main__":
    main()
