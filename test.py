"""Save super-resolved infrared images as grayscale PNGs."""
import argparse
import math
from pathlib import Path

import torch

from iisr.data import files, read, resize, save, tensor
from iisr.evaluation import load_model


def paired_lr(folder, path, scale):
    for name in (f"{path.stem}x{scale:g}.png", f"{path.stem}_x{scale:g}.png", path.name):
        candidate = folder / name
        if candidate.is_file():
            return tensor(read(candidate))
    raise FileNotFoundError(f"No x{scale:g} input for {path.name} in {folder}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="weights/FT120.pth")
    parser.add_argument("--lr-dir", help="LR folder, optionally containing {scale}")
    parser.add_argument("--input", help="HR folder or manifest for exact output sizes. "
                        "Without --lr-dir, generate LR inputs by bicubic downsampling.")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--scale", type=float, nargs="+", default=[4])
    parser.add_argument("--chunk", type=int, default=32768)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (args.lr_dir or args.input):
        parser.error("Specify --lr-dir or --input")
    if args.chunk < 1 or any(not math.isfinite(s) or s <= 0 for s in args.scale):
        parser.error("Chunk size and scales must be positive and finite")

    model = load_model(args.model, args.device)
    for scale in args.scale:
        folder = Path(args.lr_dir.format(scale=f"{scale:g}")) if args.lr_dir else None
        paths = files(args.input or folder)
        output = args.out / f"x{scale:g}"
        for path in paths:
            image = read(path)
            if args.input:
                size = image.size[::-1]
                if folder is None:
                    lr = resize(image, tuple(max(1, round(n / scale)) for n in size))
                else:
                    lr = paired_lr(folder, path, scale)
                    if any(abs(a - b / scale) > 1 for a, b in zip(lr.shape[-2:], size)):
                        raise ValueError(f"Unexpected LR size for {path.name} at x{scale:g}")
            else:
                lr = tensor(image)
                size = tuple(max(1, round(n * scale)) for n in image.size[::-1])
            sr = model.render(lr[None].to(args.device), size, args.chunk)
            save(sr, output / (path.stem + ".png"))
        print(f"Saved {len(paths)} images to {output}", flush=True)


if __name__ == "__main__":
    main()
