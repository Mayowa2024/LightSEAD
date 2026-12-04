"""Export the LightSEAD network and build TensorRT engines."""

from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def mixed_precision(graph):
    from onnxruntime.transformers.float16 import convert_float_to_float16

    graph = convert_float_to_float16(graph, keep_io_types=True,
                                     op_block_list=["InstanceNormalization"])
    available = {value.name for value in graph.graph.input}
    available.update(value.name for value in graph.graph.initializer)
    pending = list(graph.graph.node)
    ordered = []
    while pending:
        ready = [node for node in pending if all(not name or name in available for name in node.input)]
        if not ready:
            raise ValueError("Unable to order the converted ONNX graph")
        for node in ready:
            ordered.append(node)
            available.update(node.output)
            pending.remove(node)
    del graph.graph.node[:]
    graph.graph.node.extend(ordered)
    return graph


def export_onnx(model, output, shape, half):
    import onnx

    detector = deepcopy(model).cpu().float().eval()
    detector.fast_coarse = False
    image = torch.zeros(1, 3, *shape, device="cpu", dtype=torch.float32)
    buffer = io.BytesIO()
    torch.onnx.export(
        detector, (image,), buffer, input_names=["image"],
        output_names=["logits"], opset_version=18, dynamo=False,
    )
    graph = onnx.load_model_from_string(buffer.getvalue())
    if half:
        graph = mixed_precision(graph)
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, output)


def build_engine(onnx_path, output):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    onnx_parser = trt.OnnxParser(network, logger)
    if not onnx_parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors)))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024**2)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT engine build failed")
    output.write_bytes(bytes(engine))



def export_model(model, *, format, imgsz, half, output):
    if format not in ("onnx", "engine"):
        raise ValueError("format must be onnx or engine")
    shape = (imgsz, imgsz) if isinstance(imgsz, int) else imgsz
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2
            or any(type(size) is not int or size < 1 for size in shape)):
        raise ValueError("imgsz must be a positive integer or (height, width)")
    path = Path(output) if output is not None else Path(
        f"lightsead{'_fp16' if half else ''}.{format}"
    )
    if format == "onnx":
        export_onnx(model, path, shape, half)
    else:
        with TemporaryDirectory() as directory:
            graph = Path(directory) / "lightsead.onnx"
            export_onnx(model, graph, shape, half)
            build_engine(graph, path)
    return path
