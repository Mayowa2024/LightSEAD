"""TensorRT execution for LightSEAD exports."""

from collections import OrderedDict
from pathlib import Path
from threading import Lock
from warnings import warn

import torch
from torch import nn

from .cuda_graph import _CapturedForward
from .export import image_size


class TensorRTEngine(nn.Module):
    def __init__(self, path, device, imgsz=None):
        super().__init__()
        try:
            import tensorrt as trt
        except ModuleNotFoundError as exc:
            if exc.name != "tensorrt":
                raise
            raise ModuleNotFoundError(
                "LightSEAD engine inference requires TensorRT in this Python environment"
            ) from exc

        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("TensorRT engine inference requires a CUDA device")
        self.device = torch.device("cuda", torch.cuda.current_device()) if device.index is None else device
        with torch.cuda.device(self.device):
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
            if self.engine is None:
                raise RuntimeError("Could not load the TensorRT engine on this GPU and TensorRT version")

            names = {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
            if names != {"image", "logits"}:
                raise ValueError("Expected a LightSEAD engine with image input and logits output")
            shape = tuple(self.engine.get_tensor_shape("image"))
            if (len(shape) != 4 or shape[:2] != (1, 3)
                    or tuple(self.engine.get_tensor_shape("logits")) != (1, 1, *shape[2:])
                    or self.engine.get_tensor_mode("image") != trt.TensorIOMode.INPUT
                    or self.engine.get_tensor_mode("logits") != trt.TensorIOMode.OUTPUT
                    or any(self.engine.get_tensor_dtype(name) != trt.float32 for name in names)):
                raise ValueError("Expected a LightSEAD engine with FP32 input and output")
            self.dynamic = any(size < 0 for size in shape[2:])
            if self.dynamic:
                profile = self.engine.get_tensor_profile_shape("image", 0)
                self.minimum, optimum, self.maximum = (tuple(dims[2:]) for dims in profile)
            else:
                self.minimum = optimum = self.maximum = shape[2:]
            self.input_size = optimum if imgsz is None else self.validate_size(imgsz)
        self.lock = Lock()
        self._graphs = OrderedDict()
        self._eager_context = None
        self._active_size = None

    def _new_context(self):
        context = self.engine.create_execution_context()
        if context is None:
            raise RuntimeError("Could not create the TensorRT execution context")
        return context

    def _set_shape(self, context, size):
        if self.dynamic and not context.set_input_shape("image", (1, 3, *size)):
            raise RuntimeError(f"TensorRT rejected input size {size}")
        if tuple(context.get_tensor_shape("logits")) != (1, 1, *size):
            raise RuntimeError("TensorRT logits shape does not match the input raster")

    def _enqueue(self, context, image, logits):
        stream = torch.cuda.current_stream(self.device)
        if not (context.set_tensor_address("image", image.data_ptr())
                and context.set_tensor_address("logits", logits.data_ptr())
                and context.execute_async_v3(stream.cuda_stream)):
            raise RuntimeError("TensorRT inference failed")

    def _capture(self, image, size):
        context = self._new_context()
        self._set_shape(context, size)
        logits = torch.empty((1, 1, *size), device=self.device, dtype=torch.float32)

        def run(static):
            self._enqueue(context, static, logits)
            return logits

        graph = _CapturedForward(run, image, dtype=torch.float32, memory_format=torch.contiguous_format)
        return context, graph

    def validate_size(self, size):
        size = image_size(size)
        if not all(lo <= dim <= hi for dim, lo, hi in zip(size, self.minimum, self.maximum)):
            if not self.dynamic:
                raise ValueError(f"Fixed TensorRT engine requires input size {self.minimum}, got {size}")
            raise ValueError(f"TensorRT input size {size} is outside profile {self.minimum}–{self.maximum}")
        return size

    def forward(self, image):
        if (image.ndim != 4 or image.shape[:2] != (1, 3)
                or image.device != self.device or image.dtype != torch.float32):
            raise ValueError("Expected FP32 TensorRT input shaped (1, 3, H, W) on the engine device")
        size = self.validate_size(image.shape[2:])
        with self.lock, torch.cuda.device(self.device):
            if not torch.cuda.is_current_stream_capturing():
                if size not in self._graphs:
                    if len(self._graphs) == 2:
                        _, oldest = self._graphs.popitem(last=False)
                        if oldest is not None:
                            oldest[1].finished.synchronize()
                    try:
                        self._graphs[size] = self._capture(image, size)
                    except RuntimeError as exc:
                        warn(f"LightSEAD TensorRT CUDA Graph capture failed. Using standard inference: {exc}",
                             RuntimeWarning)
                        self._graphs[size] = None
                self._graphs.move_to_end(size)
                cached = self._graphs[size]
                if cached is not None:
                    return cached[1](image)

            if self._eager_context is None:
                self._eager_context = self._new_context()
            if size != self._active_size:
                self._set_shape(self._eager_context, size)
                self._active_size = size
            logits = torch.empty((1, 1, *size), device=self.device, dtype=torch.float32)
            image = image.contiguous()
            self._enqueue(self._eager_context, image, logits)
            torch.cuda.current_stream(self.device).synchronize()
            return logits
