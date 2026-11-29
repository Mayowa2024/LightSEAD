"""TensorRT execution for fixed-shape LightSEAD exports."""

from pathlib import Path
from threading import Lock

import torch
from torch import nn


class TensorRTEngine(nn.Module):
    def __init__(self, path, device):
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
            if (len(shape) != 4 or shape[:2] != (1, 3) or min(shape[2:]) < 1
                    or tuple(self.engine.get_tensor_shape("logits")) != (1, 1, *shape[2:])
                    or self.engine.get_tensor_mode("image") != trt.TensorIOMode.INPUT
                    or self.engine.get_tensor_mode("logits") != trt.TensorIOMode.OUTPUT
                    or any(self.engine.get_tensor_dtype(name) != trt.float32 for name in names)):
                raise ValueError("Expected a fixed-shape LightSEAD engine with FP32 input and output")
            self.input_size = shape[2:]
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("Could not create the TensorRT execution context")
        self.lock = Lock()

    def forward(self, image):
        if (tuple(image.shape) != (1, 3, *self.input_size)
                or image.device != self.device or image.dtype != torch.float32):
            raise ValueError("Input does not match the TensorRT engine shape, device, or dtype")
        image = image.contiguous()
        logits = torch.empty((1, 1, *self.input_size), device=self.device, dtype=torch.float32)
        with self.lock, torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            if not (self.context.set_tensor_address("image", image.data_ptr())
                    and self.context.set_tensor_address("logits", logits.data_ptr())
                    and self.context.execute_async_v3(stream.cuda_stream)):
                raise RuntimeError("TensorRT inference failed")
            stream.synchronize()
        return logits
