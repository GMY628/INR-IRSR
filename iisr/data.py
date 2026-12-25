import io
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

from .model import queries


def files(source):
    path = Path(source)
    if path.is_dir():
        items = sorted(p for p in path.iterdir() if p.suffix.lower() in
                       {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"})
    else:
        items = [path.parent / line.strip() for line in path.read_text(
            encoding="utf-8-sig").splitlines() if line.strip()]
    if not items or not all(p.is_file() for p in items):
        raise ValueError(f"Empty or invalid image list: {source}")
    return items


def read(path):
    with Image.open(path) as im:
        if im.mode.startswith("I") or im.mode == "F":
            raise ValueError(f"Convert high-bit-depth image with a fixed range first: {path}")
        return im.convert("L")


def tensor(im):
    return torch.from_numpy(np.array(im, dtype=np.float32))[None] / 255


def save(x, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(x.clamp(0, 1).mul(255).round().byte().cpu().reshape(
        x.shape[-2:]).numpy()).save(path)


def resize(im, size):
    return tensor(im.resize(size[::-1], Image.Resampling.BICUBIC))


def _blur(x, second=False, final=False):
    # Grayscale adaptation of the kernel distributions in DifIISR_train.yaml.
    k = random.choice(range(3, 15 if second or final else 21, 2))
    a = torch.arange(k).float() - k // 2
    y, z = torch.meshgrid(a, a, indexing="ij")
    if final or random.random() < 0.1:
        omega = random.uniform(math.pi / (3 if final or k < 13 else 5), math.pi)
        r = torch.hypot(y, z)
        kernel = omega * torch.special.bessel_j1(omega * r) / (2 * math.pi * r.clamp_min(1))
        kernel[k // 2, k // 2] = omega**2 / (4 * math.pi)
    else:
        kind = random.choices(range(6), [45, 25, 12, 3, 12, 3])[0]
        upper = 1.5 if second else 3.
        sx = random.uniform(.2, upper)
        sy = random.uniform(.2, upper) if kind % 2 else sx
        angle = random.uniform(-math.pi, math.pi)
        c, s = math.cos(angle), math.sin(angle)
        q = ((z*c + y*s) / sx)**2 + ((y*c - z*s) / sy)**2
        if kind >= 4:
            kernel = 1 / (1 + q.pow(random.uniform(1, 2)))
        else:
            beta = random.uniform(*random.choice([(.5, 1), (1, 4)])) if kind >= 2 else 1
            kernel = torch.exp(-.5 * q.pow(beta))
    pad = "reflect" if min(x.shape[-2:]) > k // 2 else "replicate"
    return F.conv2d(F.pad(x, [k // 2] * 4, mode=pad), (kernel / kernel.sum())[None, None])


def _resize(x, size):
    return F.interpolate(x, size=size, mode=random.choice(["area", "bilinear", "bicubic"]))


def _jpeg(x):
    buf = io.BytesIO()
    im = Image.fromarray(x[0, 0].clamp(0, 1).mul(255).round().byte().numpy())
    im.save(buf, "JPEG", quality=random.randint(30, 95))
    buf.seek(0)
    with Image.open(buf) as result:
        return tensor(result)[None]


def degrade(im, patch):
    """Two-stage DifIISR-style training degradation adapted to variable HR sizes."""
    x = tensor(im)[None]
    for second in (False, True):
        if second and random.random() >= .5:
            break
        if not second or random.random() < .8:
            x = _blur(x, second)
        weights = [3, 4, 3] if second else [2, 7, 1]
        factor = random.choices([random.uniform(1, 1.2 if second else 1.5),
                                 random.uniform(.3 if second else .15, 1), 1], weights)[0]
        side = max(1, int((patch if second else im.width) * factor))
        x = _resize(x, (side, side))
        if random.random() < .5:
            x = x + torch.randn_like(x) * (random.uniform(1, 25 if second else 30) / 255)
        else:
            base = x.clamp(0, 1).mul(255).round() / 255
            levels = 2 ** math.ceil(math.log2(base.unique().numel()))
            noise = torch.poisson(base * levels) / levels - base
            x = x + noise * random.uniform(.05, 2.5 if second else 3)
        x = x.clamp(0, 1)
        if not second:
            x = _jpeg(x)
    jpeg_first = random.random() < .5
    x = _resize(_jpeg(x) if jpeg_first else x, (patch, patch))
    if random.random() < .8:
        x = _blur(x, final=True)
    if not jpeg_first:
        x = _jpeg(x)
    return x[0].clamp(0, 1).mul(255).round() / 255


def sample_queries(hr, count, gradient_fraction=0., edge_fraction=0.):
    """Draw disjoint uniform, gradient-weighted and perimeter queries."""
    side = hr.shape[-1]
    if count > hr.numel():
        raise ValueError("Too many queries")
    n_grad = round(count * gradient_fraction)
    n_edge = round(count * edge_fraction)
    if not n_grad and not n_edge:
        return torch.randperm(hr.numel())[:count]
    if min(n_grad, n_edge, count - n_grad - n_edge) < 0 or count > hr.numel():
        raise ValueError("Invalid query mixture")
    available = torch.ones_like(hr, dtype=torch.bool)
    width = max(1, round(side / 16))
    available[..., width:-width, width:-width] = False
    border = available.flatten().nonzero().flatten()
    edge = border[torch.randperm(len(border))[:n_edge]]
    available = available.flatten().fill_(True)
    available[edge] = False
    gy, gx = torch.gradient(hr[0])
    weights = (torch.hypot(gx, gy).flatten() + 1e-6).sqrt()
    weights[~available] = 0
    grad = torch.multinomial(weights, n_grad, replacement=False) if n_grad else edge[:0]
    available[grad] = False
    pool = available.nonzero().flatten()
    uniform = pool[torch.randperm(len(pool))[:count - len(grad) - len(edge)]]
    return torch.cat((uniform, grad, edge))


class PatchBatches(torch.utils.data.BatchSampler):
    """Pass the same patch size to every sample in a microbatch."""
    def __init__(self, dataset, batch_size, sizes, weights):
        super().__init__(torch.utils.data.RandomSampler(dataset), batch_size, False)
        self.sizes, self.weights = sizes, weights

    def __iter__(self):
        for indices in super().__iter__():
            size = random.choices(self.sizes, self.weights)[0]
            yield [(i, size) for i in indices]


class Patches(Dataset):
    def __init__(self, source, patch, scales, count, degradation, augment_dihedral=False,
                 scale_mix=None, gradient_fraction=0., edge_fraction=0.):
        self.scale_mix = scale_mix
        self.gradient_fraction, self.edge_fraction = gradient_fraction, edge_fraction
        self.augment_dihedral = augment_dihedral
        self.paths = files(source)
        self.patch, self.scales, self.count = patch, scales, count
        self.degradation = degradation
        if degradation not in ("difiisr", "bicubic"):
            raise ValueError(degradation)
        if not 0 < count <= round(patch * scales[0])**2:
            raise ValueError("Invalid query count for minimum HR patch")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        i, n = i if isinstance(i, tuple) else (i, self.patch)
        im = read(self.paths[i])
        lo, hi = self.scales
        hi = min(hi, min(im.size) / n)
        if hi < lo:
            raise ValueError(f"{self.paths[i]} too small for {n}px LR at x{lo}")
        mix = self.scale_mix
        if mix and random.random() < mix["fixed_probability"]:
            valid = [(s, w) for s, w in zip(mix["values"], mix["weights"]) if lo <= s <= hi]
            scale = random.choices(*zip(*valid))[0] if valid else random.uniform(lo, hi)
        else:
            scale = random.uniform(lo, hi)
        side = round(n * scale)
        if min(im.size) < side:
            raise ValueError(f"{self.paths[i]} is too small for a {side}px crop")
        x, y = (random.randint(0, d - side) for d in im.size)
        hr = im.crop((x, y, x + side, y + side))
        if random.random() < .5:
            hr = hr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if getattr(self, "augment_dihedral", False):
            if random.random() < .5:
                hr = hr.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if random.random() < .5:
                hr = hr.transpose(Image.Transpose.TRANSPOSE)
        lr = degrade(hr, n) if self.degradation == "difiisr" else resize(hr, (n, n))
        target = tensor(hr)
        idx = sample_queries(target, self.count, self.gradient_fraction, self.edge_fraction)
        xy, cell = queries(idx, (n, n), (side, side))
        return lr, xy, cell, target.reshape(-1, 1)[idx]
