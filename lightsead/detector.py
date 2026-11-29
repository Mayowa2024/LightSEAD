"""LightSEAD detector and keypoint extraction."""

from importlib.resources import files
from os import PathLike
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn.functional import interpolate, max_pool2d

from .models.encoder import LightSEADEncoder
from .models.heads import KHead
from .selection import select_balanced


def _rgb_image(image):
    if isinstance(image, (str, PathLike)):
        with Image.open(image) as source:
            return source.convert("RGB")
    return image.convert("RGB")


def resize(image, shape):
    return interpolate(image, size=shape, mode="bilinear", align_corners=False, antialias=True)


class LightSEAD(nn.Module):
    def __init__(self, *, mode="full", spatial_balanced=False, max_points=None):
        super().__init__()
        self._configure_detection(mode, spatial_balanced, max_points)
        self.encoder = LightSEADEncoder()
        self.k_head = KHead()

    def _configure_detection(self, mode, spatial_balanced, max_points):
        if mode not in ("full", "coarse"):
            raise ValueError("mode must be full or coarse")
        if max_points is not None and max_points < 1:
            raise ValueError("max_points must be positive")
        self.max_points = max_points
        self.mode = mode
        self.spatial_balanced = spatial_balanced

    def forward(self, image):
        return self.k_head(self.encoder(image))

    @classmethod
    def from_pretrained(
        cls, device="cpu", *, weights=None, mode="full", spatial_balanced=False, max_points=None,
    ):
        """Load a LightSEAD state dictionary from a local path or the package."""
        model = cls(mode=mode, spatial_balanced=spatial_balanced, max_points=max_points)
        path = files("lightsead").joinpath("lightsead.pt") if weights is None else Path(weights)
        with path.open("rb") as stream:
            model.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
        return model.to(device).eval()

    @classmethod
    def from_engine(cls, path, *, device="cuda", mode="full", spatial_balanced=False, max_points=None):
        """Load a fixed-shape TensorRT engine exported by LightSEAD."""
        return _EngineDetector(path, device, mode, spatial_balanced, max_points).eval()

    def _detection_device(self):
        return next(self.parameters()).device

    def _engine_input_size(self):
        return None

    def export(self, *, format="onnx", imgsz=640, half=False, output=None):
        """Export loaded weights for a fixed input size and return the file path."""
        from .export import export_model

        return export_model(self, format=format, imgsz=imgsz, half=half, output=output)

    @torch.inference_mode()
    def detect(
        self, image, *, mode=None, threshold=None, max_points=None, nms_radius=0,
        spatial_balanced=None, verbose=False,
    ):
        """Return keypoints and scores for a PIL image or local image path."""
        mode = self.mode if mode is None else mode
        spatial_balanced = self.spatial_balanced if spatial_balanced is None else spatial_balanced
        if mode not in ("full", "coarse"):
            raise ValueError("mode must be full or coarse")
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if max_points is not None and max_points < 1:
            raise ValueError("max_points must be positive")

        if nms_radius < 0:
            raise ValueError("nms_radius must be nonnegative")

        if spatial_balanced and (threshold is not None or nms_radius):
            raise ValueError("spatial balancing uses its own suppression and no score threshold")

        max_points = self.max_points if max_points is None else max_points
        if max_points is None and (spatial_balanced or nms_radius):
            max_points = 500

        device = self._detection_device()
        engine_size = self._engine_input_size()
        if verbose:
            def timestamp():
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                return perf_counter()

            def report(count):
                end = timestamp()
                backend = "TensorRT" if engine_size is not None else "PyTorch"
                print(
                    f"LightSEAD {mode.title()} ({backend}, {device}, {tensor.shape[-2]}×{tensor.shape[-1]})"
                    f" | {count} keypoints | {(end - start) * 1000:.2f} ms total"
                    f" ({(preprocessed - start) * 1000:.2f} ms preprocess,"
                    f" {(forwarded - preprocessed) * 1000:.2f} ms forward,"
                    f" {(end - forwarded) * 1000:.2f} ms selection)"
                )

            start = timestamp()
        rgb = np.array(_rgb_image(image), copy=True)
        height, width = rgb.shape[:2]
        if engine_size is None:
            scale = min(1.0, 960 / max(height, width))
            h, w = max(1, round(height * scale)), max(1, round(width * scale))
        else:
            h, w = engine_size
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()[None].float().div_(255)
        if (h, w) != (height, width):
            tensor = resize(tensor, (h, w))
        tensor = tensor.to(device)
        if mode == "coarse" and engine_size is None:
            tensor = resize(tensor, ((h + 1) // 2, (w + 1) // 2))
        if verbose:
            preprocessed = timestamp()
        logits = self(tensor)
        if verbose:
            forwarded = timestamp()
        probabilities = logits.float().sigmoid()[0, 0]
        if spatial_balanced:
            sh, sw = probabilities.shape
            scale = np.array([w / width, h / height])
            ratio = np.array([sw / w, sh / h])
            offset = (0.5 / ratio - 0.5) / scale
            scale *= ratio
            indices = select_balanced(probabilities, scale, offset, (height, width), max_points)
            flat_ids = indices.cpu().numpy()
            xy = np.column_stack((flat_ids % sw, flat_ids // sw)) / scale + offset
            scores = probabilities.flatten()[indices].cpu().numpy()
            if verbose:
                report(len(xy))
            return xy, scores

        keep = probabilities >= (0.5 if threshold is None else threshold)
        if nms_radius:
            local_maxima = max_pool2d(
                probabilities[None], 2 * nms_radius + 1, stride=1, padding=nms_radius
            )[0]
            keep &= probabilities == local_maxima
        y, x = torch.where(keep)
        scores = probabilities[y, x].cpu().numpy()
        xy = torch.stack((x, y), dim=1).cpu().numpy().astype(np.float64)
        if mode == "coarse" and engine_size is None:
            sh, sw = probabilities.shape
            xy = (xy + 0.5) * (w / sw, h / sh) - 0.5
        xy /= (w / width, h / height)
        order = np.lexsort((xy[:, 0], xy[:, 1], -scores))[:max_points]
        xy, scores = xy[order], scores[order]
        if verbose:
            report(len(xy))
        return xy, scores


    def visualize(self, image, keypoints=None, **detect_options):
        """Return an RGB PIL image with keypoints drawn in original-image pixels."""
        annotated = _rgb_image(image)
        if keypoints is None:
            keypoints, _ = self.detect(annotated, **detect_options)
        elif detect_options:
            raise ValueError("Detection options require keypoints to be omitted")

        draw = ImageDraw.Draw(annotated)
        for x, y in keypoints:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(80, 255, 130), outline=(20, 35, 25))
        return annotated


class _EngineDetector(LightSEAD):
    def __init__(self, path, device, mode, spatial_balanced, max_points):
        from .engine import TensorRTEngine

        nn.Module.__init__(self)
        self._configure_detection(mode, spatial_balanced, max_points)
        self.engine = TensorRTEngine(path, device)

    def forward(self, image):
        return self.engine(image)

    def _detection_device(self):
        return self.engine.device

    def _engine_input_size(self):
        return self.engine.input_size

    def export(self, **kwargs):
        raise ValueError("Export requires a PyTorch model loaded with from_pretrained()")
