"""Build a strongly typed TensorRT engine from a LightSEAD ONNX export."""

import argparse
from pathlib import Path

from lightsead.export import build_engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("engine", type=Path)
    for name in ("min", "opt", "max"):
        parser.add_argument(f"--{name}-shape", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"))
    args = parser.parse_args()
    sizes = (args.min_shape, args.opt_shape, args.max_shape)
    if any(size is not None for size in sizes) and any(size is None for size in sizes):
        parser.error("Supply --min-shape, --opt-shape, and --max-shape together")
    build_engine(args.onnx, args.engine, profile=sizes if sizes[0] is not None else None)


if __name__ == "__main__":
    main()
