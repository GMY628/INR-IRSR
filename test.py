"""Evaluate a single trained INR-IISR model across output scales."""
import argparse
import csv
import json
from pathlib import Path

import torch

from iisr.data import files
from iisr.evaluation import evaluate, load_model, means


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/test-m3fd.json"))
    p.add_argument("--model", required=True)
    p.add_argument("--input", help="HR folder or manifest")
    p.add_argument("--lr-dir", help="Paired LR directory, optionally containing {scale}")
    p.add_argument("--out", type=Path)
    p.add_argument("--scale", type=float, nargs="+")
    p.add_argument("--chunk", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--lpips", action="store_true", help="Include LPIPS at x4")
    p.add_argument("--save", action="store_true", help="Save reconstructed PNGs")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    paths = files(args.input or cfg["test_dataset"])
    scales = args.scale or cfg["scales"]
    out = args.out or Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, args.device)
    perceptual = None
    if args.lpips:
        if 4 not in scales:
            p.error("--lpips requires scale 4")
        import lpips
        perceptual = lpips.LPIPS(net="alex").to(args.device).eval()
    with (out / "metrics.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["scale", "image", "PSNR", "SSIM", "LPIPS"])
        for scale in scales:
            folder = out / f"x{scale:g}" if args.save else None
            lr_dir = args.lr_dir.format(scale=f"{scale:g}") if args.lr_dir else None
            rows = evaluate(model, paths, scale, args.chunk or cfg["chunk"], folder,
                            perceptual if scale == 4 else None, lr_dir)
            writer.writerows((scale, *row) for row in rows)
            psnr, ssim, distance = means(rows)
            writer.writerow([scale, "MEAN", psnr, ssim, distance])
            f.flush()
            print(f"x{scale:g} PSNR={psnr:.4f} SSIM={ssim:.6f}" +
                  (f" LPIPS={distance:.5f}" if distance is not None else ""), flush=True)


if __name__ == "__main__":
    main()
