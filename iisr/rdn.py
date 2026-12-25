"""Single-channel feature extractor adapted from yinboc/liif models/rdn.py.
See the LIIF notice in LICENSE. Default dimensions and parameter names follow RDN-B.
"""
import torch
from torch import nn


class DenseLayer(nn.Module):
    def __init__(self, channels, growth):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(channels, growth, 3, padding=1), nn.ReLU())

    def forward(self, x):
        return torch.cat((x, self.conv(x)), dim=1)


class RDB(nn.Module):
    def __init__(self, channels, layers, growth):
        super().__init__()
        self.convs = nn.Sequential(*(
            DenseLayer(channels + i * growth, growth) for i in range(layers)
        ))
        self.LFF = nn.Conv2d(channels + layers * growth, channels, 1)

    def forward(self, x):
        return x + self.LFF(self.convs(x))


class RDN(nn.Module):
    def __init__(self, channels=64, blocks=16, layers=8, growth=64):
        super().__init__()
        self.SFENet1 = nn.Conv2d(1, channels, 3, padding=1)
        self.SFENet2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.RDBs = nn.ModuleList(RDB(channels, layers, growth) for _ in range(blocks))
        self.GFF = nn.Sequential(
            nn.Conv2d(blocks * channels, channels, 1),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, image):
        shallow = self.SFENet1(image)
        x = self.SFENet2(shallow)
        outputs = []
        for block in self.RDBs:
            x = block(x)
            outputs.append(x)
        return shallow + self.GFF(torch.cat(outputs, dim=1))
