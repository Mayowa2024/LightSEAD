"""Export the LightSEAD detector network to ONNX."""

import argparse
from pathlib import Path

from infer import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--fp16", action="store_true", help="Export FP16 convolutions with FP32 normalization and I/O")
    parser.add_argument("--fixed", action="store_true", help="Export a fixed-shape ONNX graph")
    args = parser.parse_args()
    if min(args.height, args.width) < 1:
        parser.error("height and width must be positive")
    load_model().export(format="onnx", imgsz=(args.height, args.width),
                        half=args.fp16, output=args.output, dynamic=not args.fixed)


if __name__ == "__main__":
    main()
