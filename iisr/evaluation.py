"""Shared validation and test routines."""
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from iisr import IISR
from iisr.data import read, resize, tensor


def metrics(sr, hr):
    if min(hr.shape[-2:]) < 11:
        raise ValueError("SSIM requires images at least 11x11")
    x, y = sr.double(), hr.double()
    mse = (x - y).square().mean().item()
    psnr = -10 * math.log10(mse) if mse else math.inf
    t = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    k = torch.softmax(-t.square() / (2 * 1.5**2), 0)
    window = torch.outer(k, k)[None, None]

    def average(z):
        return F.conv2d(z, window)

    mx, my = average(x), average(y)
    vx, vy = average(x*x) - mx*mx, average(y*y) - my*my
    cov = average(x*y) - mx*my
    ssim = ((2*mx*my + .01**2) * (2*cov + .03**2) /
            ((mx*mx + my*my + .01**2) * (vx + vy + .03**2)))
    return psnr, ssim.mean().item()


def load_parameters(model, checkpoint):
    """Load a training checkpoint or a plain mapping of named parameters."""
    weights = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    state = model.state_dict()
    for name, value in model.named_buffers():
        if name in state and name not in weights:
            weights = {**weights, name: value}
        elif name not in state and name in weights:
            weights = {k: v for k, v in weights.items() if k != name}
    model.load_state_dict(weights, strict=True)


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = IISR(**checkpoint.get("config", {}).get("model", {}))
    load_parameters(model, checkpoint)
    return model.to(device).eval()


@torch.inference_mode()
def evaluate(model, paths, scale, chunk, output=None, perceptual=None, lr_dir=None):
    """Return one row per HR image, optionally reading aligned LR inputs."""
    from .data import save

    if scale <= 0:
        raise ValueError("Scale must be positive")
    device = next(model.parameters()).device
    rows = []
    for path in paths:
        image = read(path)
        hr = tensor(image)[None].to(device)
        size = hr.shape[-2:]
        if lr_dir is None:
            lr = resize(image, tuple(max(1, round(n / scale)) for n in size))
        else:
            candidate = Path(lr_dir) / f"{path.stem}x{scale:g}.png"
            if not candidate.is_file():
                candidate = Path(lr_dir) / f"{path.stem}_x{scale:g}.png"
            if not candidate.is_file():
                candidate = Path(lr_dir) / path.name
            lr = tensor(read(candidate))
            if any(abs(a - b / scale) > 1 for a, b in zip(lr.shape[-2:], size)):
                raise ValueError(f"Unexpected LR size for {candidate} at x{scale:g}")
        sr = model.render(lr[None].to(device), size, chunk).clamp(0, 1)
        psnr, ssim = metrics(sr, hr)
        distance = None
        if perceptual is not None:
            distance = perceptual(*(x.repeat(1, 3, 1, 1) * 2 - 1 for x in (sr, hr))).item()
        rows.append((path.name, psnr, ssim, distance))
        if output is not None:
            save(sr, output / (path.stem + ".png"))
    return rows


def means(rows):
    return tuple(sum(values) / len(values) if values[0] is not None else None
                 for values in list(zip(*rows))[1:])
