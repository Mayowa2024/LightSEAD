"""LightSEAD detector and keypoint extraction."""

from functools import lru_cache
from importlib.resources import files
from os import PathLike
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn.functional import interpolate, max_pool2d

from .cuda_graph import CudaDetector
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


@lru_cache(maxsize=None)
def _cuda_groupnorm(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    try:
        from .fused import groupnorm_relu
    except ModuleNotFoundError as exc:
        if exc.name != "triton":
            raise
        return None
    return groupnorm_relu


class LightSEAD(nn.Module):
    def __init__(self, *, mode="full", spatial_balanced=False, max_points=None):
        super().__init__()
        self._configure_detection(mode, spatial_balanced, max_points)
        self.encoder = LightSEADEncoder()
        self.k_head = KHead()
        self._cuda_detector = CudaDetector()

    def _configure_detection(self, mode, spatial_balanced, max_points):
        if mode not in ("full", "coarse"):
            raise ValueError("mode must be full or coarse")
        if max_points is not None and max_points < 1:
            raise ValueError("max_points must be positive")
        self.max_points = max_points
        self.mode = mode
        self.spatial_balanced = spatial_balanced

    def forward(self, image):
        if (self.training or torch.is_grad_enabled()
                or image.device.type != "cuda" or image.dtype != torch.float32 or image.shape[0] != 1
                or self.encoder.layer1.block[0].weight.dtype != torch.float32
                or torch.is_autocast_enabled()):
            return self.k_head(self.encoder(image))

        groupnorm_relu = _cuda_groupnorm(image.device)
        if groupnorm_relu is None:
            return self.k_head(self.encoder(image))

        for block in self.encoder.children():
            convolution, normalization, _ = block.block
            image = groupnorm_relu(convolution(image), normalization)
        convolution, normalization, _, output = self.k_head.head
        return output(groupnorm_relu(convolution(image), normalization))

    def _detection_forward(self, tensor):
        if (not self.training and tensor.is_cuda and not torch.is_autocast_enabled()
                and _cuda_groupnorm(tensor.device) is not None):
            logits = self._cuda_detector(self, tensor)
            if logits is not None:
                return logits
        return self(tensor)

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
    def from_engine(cls, path, *, device="cuda", mode="full", spatial_balanced=False,
                    max_points=None, imgsz=None):
        """Load an engine, optionally selecting a default input (height, width)."""
        return _EngineDetector(path, device, mode, spatial_balanced, max_points, imgsz).eval()

    def _detection_device(self):
        return next(self.parameters()).device

    def _engine_input_size(self, image, imgsz):
        if imgsz is not None:
            raise ValueError("imgsz on detect() is only supported for TensorRT engines")
        return None

    def _prepare_image(self, image, mode, device, engine_size):
        use_grayscale = device.type == "cuda" and image.mode == "L"
        pixels = np.array(image if use_grayscale else _rgb_image(image), copy=True)
        height, width = pixels.shape[:2]
        if engine_size is None:
            scale = min(1.0, 960 / max(height, width))
            h, w = max(1, round(height * scale)), max(1, round(width * scale))
        else:
            h, w = engine_size

        if use_grayscale:
            tensor = torch.from_numpy(pixels)[None, None].to(device).float().div_(255)
        else:
            tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()[None].float().div_(255)
        if (h, w) != (height, width):
            tensor = resize(tensor, (h, w))
        tensor = tensor.to(device)
        if mode == "coarse" and engine_size is None:
            tensor = resize(tensor, ((h + 1) // 2, (w + 1) // 2))
        if use_grayscale:
            tensor = tensor.expand(-1, 3, -1, -1).contiguous()
        return tensor, (height, width), (h, w)

    def export(self, *, format="onnx", imgsz=640, half=False, output=None,
               dynamic=True, min_shape=None, opt_shape=None, max_shape=None):
        """Export loaded weights, with dynamic spatial dimensions by default."""
        from .export import export_model

        return export_model(self, format=format, imgsz=imgsz, half=half, output=output,
                            dynamic=dynamic, min_shape=min_shape, opt_shape=opt_shape, max_shape=max_shape)

    @torch.inference_mode()
    def detect(
        self, image, *, mode=None, threshold=None, max_points=None, nms_radius=0,
        spatial_balanced=None, verbose=False, image_shape=None, return_tensors=False, imgsz=None,
    ):
        """Detect from an image or a preprocessed network-input tensor.

        Tensors use float32 RGB NCHW at batch size one, normalized to [0, 1].
        Pass image_shape=(height, width) to map back to the original frame.
        Set return_tensors=True to keep outputs on the model device.
        Verbose image timings start after loading and decoding.
        For TensorRT, imgsz can select a network input size within the engine profile.
        """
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
        engine_size = self._engine_input_size(image, imgsz)
        if image_shape is not None and not isinstance(image, torch.Tensor):
            raise ValueError("image_shape is only used for tensor input")

        if verbose:
            if isinstance(image, (str, PathLike)):
                with Image.open(image) as source:
                    source.load()
                    image = source
            elif isinstance(image, Image.Image):
                image.load()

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
        if isinstance(image, torch.Tensor):
            if (image.ndim != 4 or image.shape[:2] != (1, 3)
                    or min(image.shape[2:]) < 1 or image.dtype != torch.float32):
                raise ValueError("Expected a float32 tensor shaped (1, 3, H, W)")
            if (not isinstance(image_shape, (tuple, list)) or len(image_shape) != 2
                    or any(type(size) is not int or size < 1 for size in image_shape)):
                raise ValueError("Tensor input requires original image_shape=(height, width)")
            height, width = image_shape
            sh, sw = image.shape[-2:]
            if engine_size is not None:
                h, w = engine_size
                expected = engine_size
            else:
                scale = min(1.0, 960 / max(height, width))
                h, w = max(1, round(height * scale)), max(1, round(width * scale))
                expected = ((h + 1) // 2, (w + 1) // 2) if mode == "coarse" else (h, w)
            if (sh, sw) != expected:
                raise ValueError(f"Expected network input size {expected}, got {(sh, sw)}")
            tensor = image.to(device)
        else:
            if isinstance(image, (str, PathLike)):
                with Image.open(image) as source:
                    tensor, (height, width), (h, w) = self._prepare_image(source, mode, device, engine_size)
            else:
                tensor, (height, width), (h, w) = self._prepare_image(image, mode, device, engine_size)
        if verbose:
            preprocessed = timestamp()
        logits = self._detection_forward(tensor)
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
            xy = torch.stack((indices % sw, indices // sw), dim=1).double()
            xy[:, 0].div_(scale[0]).add_(offset[0])
            xy[:, 1].div_(scale[1]).add_(offset[1])
            scores = probabilities.flatten()[indices]
        else:
            keep = probabilities >= (0.5 if threshold is None else threshold)
            if nms_radius:
                local_maxima = max_pool2d(
                    probabilities[None], 2 * nms_radius + 1, stride=1, padding=nms_radius
                )[0]
                keep &= probabilities == local_maxima
            y, x = torch.where(keep)
            scores = probabilities[y, x]
            # torch.where orders ties by y and then x.
            order = torch.argsort(scores, descending=True, stable=True)[:max_points]
            xy = torch.stack((x[order], y[order]), dim=1).double()
            if mode == "coarse" and engine_size is None:
                sh, sw = probabilities.shape
                xy[:, 0].add_(0.5).mul_(w / sw).sub_(0.5)
                xy[:, 1].add_(0.5).mul_(h / sh).sub_(0.5)
            xy[:, 0].div_(w / width)
            xy[:, 1].div_(h / height)
            scores = scores[order]

        if not return_tensors:
            packed = torch.cat((xy, scores[:, None]), dim=1).cpu().numpy()
            xy, scores = packed[:, :2].copy(), packed[:, 2].astype(np.float32)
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
    def __init__(self, path, device, mode, spatial_balanced, max_points, imgsz=None):
        from .engine import TensorRTEngine

        nn.Module.__init__(self)
        self._configure_detection(mode, spatial_balanced, max_points)
        self.engine = TensorRTEngine(path, device, imgsz)

    def forward(self, image):
        return self.engine(image)

    def _detection_forward(self, tensor):
        return self(tensor)

    def _detection_device(self):
        return self.engine.device

    def _engine_input_size(self, image, imgsz):
        if imgsz is not None:
            return self.engine.validate_size(imgsz)
        if self.engine.dynamic and isinstance(image, torch.Tensor) and image.ndim == 4:
            return self.engine.validate_size(image.shape[-2:])
        return self.engine.input_size

    def export(self, **kwargs):
        raise ValueError("Export requires a PyTorch model loaded with from_pretrained()")
