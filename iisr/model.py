"""INR-IISR. Coordinates and cell widths are (x, y) in LR pixel units."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .rdn import RDN


def queries(index, lr_size, hr_size):
    h, w = lr_size
    H, W = hr_size
    xy = torch.stack((index % W, index // W), dim=-1).float()
    cell = xy.new_tensor([w / W, h / H])
    return (xy + 0.5) * cell - 0.5, cell.expand_as(xy)


def sample(field, xy):
    h, w = field.shape[-2:]
    grid = (xy + 0.5) * field.new_tensor([2 / w, 2 / h]) - 1
    z = F.grid_sample(field, grid[:, None], mode="bilinear",
                      padding_mode="border", align_corners=False)
    return z.squeeze(2).transpose(1, 2)


def predictor(inputs, hidden, outputs=1, gate=True):
    layers = [
        nn.Conv2d(inputs, hidden, 3, padding=1), nn.ReLU(),
        nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(),
        nn.Conv2d(hidden, outputs, 3, padding=1),
    ]
    if gate:
        layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)


class TGCA(nn.Module):
    """Thermal-gradient coordinate alignment, equations 1–7."""
    def __init__(self, channels, hidden, sigmas, delta):
        super().__init__()
        self.delta = delta
        if not sigmas or min(sigmas) <= 0:
            raise ValueError("Gaussian scales must be positive")
        radius = math.ceil(3 * max(sigmas))
        t = torch.arange(-radius, radius + 1).float()
        kernels = []
        for sigma in sigmas:
            k = torch.softmax(-t.square() / (2 * sigma**2), dim=0)
            kernels.append(torch.outer(k, k))
        self.register_buffer("kernels", torch.stack(kernels)[:, None], persistent=False)
        self.register_buffer("diff", torch.tensor([
            [[0, 0, 0], [-0.5, 0, 0.5], [0, 0, 0]],
            [[0, -0.5, 0], [0, 0, 0], [0, 0.5, 0]],
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
        ])[:, None], persistent=False)
        self.refine = predictor(channels + 4 * len(sigmas), hidden, 2, gate=False)
        self.offset = nn.Sequential(nn.Linear(3, 256), nn.ReLU(),
                                    nn.Linear(256, 1), nn.Tanh())

    def field(self, image, features):
        b, _, h, w = image.shape
        pad = self.kernels.size(-1) // 2
        smooth = F.conv2d(F.pad(image, [pad] * 4, mode="replicate"), self.kernels)
        u = smooth.reshape(-1, 1, h, w)
        d = F.conv2d(F.pad(u, [1] * 4, mode="replicate"), self.diff)
        grad = d[:, :2]
        mag = torch.linalg.vector_norm(grad, dim=1, keepdim=True)
        prior = torch.cat((grad, mag, d[:, 2:]), 1).reshape(b, -1, h, w)
        base = grad.reshape(b, -1, 2, h, w).mean(1)
        return base + self.refine(torch.cat((features, prior), 1))

    def forward(self, field, xy):
        g = sample(field, xy)
        m = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
        shift = self.delta * self.offset(torch.cat((g, m), -1))
        shift = shift * (g / (m + 1e-6))
        h, w = field.shape[-2:]
        return torch.minimum((xy + shift).clamp_min(0), xy.new_tensor([w - 1, h - 1]))


class TAFG(nn.Module):
    """Thermal-target-aware frequency gating, equations 8–16."""
    def __init__(self, channels, hidden):
        super().__init__()
        self.saliency = predictor(2 * channels, hidden)
        self.mask = predictor(channels, hidden)
        self.noise = predictor(channels + 1, hidden)

    def forward(self, f):
        low = F.avg_pool2d(f, 3, 1, 1, count_include_pad=False)
        high = f - low
        saliency = self.saliency(torch.cat((f, low), 1))
        spectrum = torch.fft.rfft2(high)
        filtered = torch.fft.irfft2((1 - self.mask(spectrum.abs())) * spectrum,
                                   s=f.shape[-2:])
        confidence = self.noise(torch.cat(((high - filtered).abs(), saliency), 1))
        return low + saliency * ((1 - confidence) * high + confidence * filtered)


class IISR(nn.Module):
    def __init__(self, channels=64, blocks=16, layers=8, growth=64, hidden=32,
                 sigmas=(0.5, 1., 2.), delta=0.5, depth=4):
        super().__init__()
        self.encoder = RDN(channels, blocks, layers, growth)
        self.tgca = TGCA(channels, hidden, sigmas, delta)
        self.tafg = TAFG(channels, hidden)
        decoder = []
        dim = channels + 4
        for _ in range(depth):
            decoder.extend([nn.Linear(dim, 256), nn.ReLU()])
            dim = 256
        self.decoder = nn.Sequential(*decoder, nn.Linear(dim, 1))

    def encode(self, image):
        f = self.encoder(image)
        return self.tafg(f), self.tgca.field(image, f)

    def query(self, state, xy, cell):
        features, field = state
        aligned = self.tgca(field, xy)
        z = sample(features, aligned)
        return self.decoder(torch.cat((z, xy - aligned, cell), -1))

    def forward(self, image, xy, cell):
        return self.query(self.encode(image), xy, cell)

    @torch.inference_mode()
    def render(self, image, size, chunk=32768):
        h, w = size
        if min(h, w, chunk) < 1:
            raise ValueError("Output dimensions and chunk must be positive")
        b = image.size(0)
        state = self.encode(image)
        result = image.new_empty(b, h * w, 1)
        for start in range(0, h * w, chunk):
            end = min(start + chunk, h * w)
            idx = torch.arange(start, end, device=image.device).expand(b, -1)
            xy, cell = queries(idx, image.shape[-2:], size)
            result[:, start:end] = self.query(state, xy, cell)
        return result.view(b, 1, h, w)
