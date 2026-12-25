"""Render an LR infrared image at a requested scale or resolution."""
import argparse
from pathlib import Path

import torch

from iisr.data import read, save, tensor
from iisr.evaluation import load_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--scale", type=float, default=4.)
    group.add_argument("--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    p.add_argument("--chunk", type=int, default=32768)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    lr = tensor(read(args.input))[None].to(args.device)
    size = args.size or [round(n * args.scale) for n in lr.shape[-2:]]
    model = load_model(args.model, args.device)
    save(model.render(lr, size, args.chunk), args.output)


if __name__ == "__main__":
    main()
