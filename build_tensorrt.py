"""Build a strongly typed TensorRT engine from a LightSEAD ONNX export."""

import argparse
from pathlib import Path

from lightsead.export import build_engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("engine", type=Path)
    args = parser.parse_args()
    build_engine(args.onnx, args.engine)


if __name__ == "__main__":
    main()
