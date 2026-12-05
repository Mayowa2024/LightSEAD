"""Fixed-shape CUDA inference for LightSEAD detection."""
from collections import OrderedDict
from copy import deepcopy
from threading import Lock
from warnings import warn

import torch


class _CapturedForward:
    def __init__(self, fn, image, *, dtype=torch.float16, memory_format=torch.channels_last):
        self.input = torch.empty_like(image, dtype=dtype, memory_format=memory_format)
        self.input.copy_(image)
        current = torch.cuda.current_stream(image.device)
        side = torch.cuda.Stream(device=image.device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(5):
                fn(self.input)
        current.wait_stream(side)
        side.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side, capture_error_mode="thread_local"):
            self.output = fn(self.input)
        current.wait_stream(side)
        self.finished = torch.cuda.Event()

    def __call__(self, image):
        self.finished.wait()
        self.input.copy_(image)
        self.graph.replay()
        output = self.output.clone()
        self.finished.record()
        return output


class CudaDetector:
    """Cache half-precision weights and captures for the last two input shapes."""

    def __init__(self):
        self.lock = Lock()
        self.signature = None
        self.graphs = OrderedDict()
        self.encoder = self.head = None

    def __deepcopy__(self, memo):
        # Model copies and exports rebuild captures on demand.
        return type(self)()

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self.__init__()

    def __call__(self, model, image):
        from .fused_nhwc import groupnorm_relu

        parameters = tuple(model.parameters())
        if any(p.is_inference() or p.dtype != torch.float32 for p in parameters):
            return None
        signature = (image.device, tuple((p.data_ptr(), p._version) for p in parameters))
        shape = tuple(image.shape)

        with self.lock, torch.cuda.device(image.device):
            if torch.cuda.is_current_stream_capturing():
                return None
            if signature != self.signature:
                for graph in self.graphs.values():
                    if graph is not None:
                        graph.finished.synchronize()
                self.graphs.clear()
                self.encoder = deepcopy(model.encoder).to(dtype=torch.float16, memory_format=torch.channels_last)
                self.head = deepcopy(model.k_head).to(dtype=torch.float16, memory_format=torch.channels_last)
                self.signature = signature

            if shape not in self.graphs:
                def forward(x):
                    for block in self.encoder.children():
                        conv, norm, _ = block.block
                        x = groupnorm_relu(conv(x).contiguous(memory_format=torch.channels_last), norm)
                    conv, norm, _, output = self.head.head
                    x = conv(x).contiguous(memory_format=torch.channels_last)
                    return output(groupnorm_relu(x, norm))

                if len(self.graphs) == 2:
                    _, oldest = self.graphs.popitem(last=False)
                    if oldest is not None:
                        oldest.finished.synchronize()
                try:
                    self.graphs[shape] = _CapturedForward(forward, image)
                except RuntimeError as exc:
                    warn(f"LightSEAD CUDA Graph capture failed. Using standard inference: {exc}", RuntimeWarning)
                    self.graphs[shape] = None

            self.graphs.move_to_end(shape)
            graph = self.graphs[shape]
            return graph(image) if graph is not None else None
