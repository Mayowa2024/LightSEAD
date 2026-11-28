"""Export the LightSEAD detector network to ONNX."""

import argparse
import io
from pathlib import Path

import onnx
import torch

from infer import load_model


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--fp16", action="store_true", help="Export FP16 convolutions with FP32 normalization and I/O")
    args = parser.parse_args()
    if min(args.height, args.width) < 1:
        parser.error("height and width must be positive")
    model = load_model()
    image = torch.zeros(1, 3, args.height, args.width)
    buffer = io.BytesIO()
    torch.onnx.export(
        model, (image,), buffer, input_names=["image"],
        output_names=["logits"], opset_version=18, dynamo=False,
    )
    graph = onnx.load_model_from_string(buffer.getvalue())
    if args.fp16:
        graph = mixed_precision(graph)
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, args.output)


if __name__ == "__main__":
    main()
