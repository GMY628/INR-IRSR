import unittest

import numpy as np
import torch
from PIL import Image

from iisr import IISR
from iisr.data import degrade, sample_queries, PatchBatches
from iisr.model import queries, sample
from iisr.evaluation import metrics


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(31)
        cls.small = dict(channels=8, blocks=2, layers=2, growth=4, hidden=8)

    def test_geometry(self):
        x = torch.arange(15.).view(1, 1, 3, 5)
        xy, cell = queries(torch.arange(15)[None], (3, 5), (3, 5))
        torch.testing.assert_close(sample(x, xy).flatten(), x.flatten())
        torch.testing.assert_close(cell, torch.ones_like(cell))
        xy, cell = queries(torch.tensor([0, 59]), (3, 5), (6, 10))
        torch.testing.assert_close(xy, torch.tensor([[-.25, -.25], [4.25, 2.25]]))
        torch.testing.assert_close(cell, torch.full_like(cell, .5))

    def test_mixed_queries(self):
        hr = torch.zeros(1, 128, 128)
        hr[:, :, 64:] = 1
        idx = sample_queries(hr, 4096, .3, .1)
        self.assertEqual(idx.unique().numel(), 4096)
        self.assertGreater(((idx % 128 == 63) | (idx % 128 == 64)).sum().item(), 180)
        idx = sample_queries(torch.zeros_like(hr), 4096, .3, .1)
        self.assertEqual(idx.unique().numel(), 4096)

    def test_mixed_batches(self):
        batches = list(PatchBatches(range(19), 4, [64, 80, 96], [4, 3, 3]))
        self.assertEqual(sorted(i for batch in batches for i, _ in batch), list(range(19)))
        for batch in batches:
            self.assertEqual(len({size for _, size in batch}), 1)

    def test_alignment(self):
        tgca = IISR(**self.small).tgca
        xy = torch.tensor([[[0., 0.], [2., 3.], [6., 4.]]])
        g = torch.zeros(1, 2, 5, 7)
        torch.testing.assert_close(tgca(g, xy), xy)
        g[:, 0] = 3
        shifted = tgca(g, xy)
        torch.testing.assert_close(shifted[..., 1], xy[..., 1])
        self.assertLessEqual((shifted - xy).abs().max().item(), .500001)
        self.assertTrue(((shifted >= 0) & (shifted <= torch.tensor([6, 4]))).all())

    def test_backprop_and_chunks(self):
        model = IISR(**self.small)
        image = torch.rand(2, 1, 7, 9)
        xy, cell = queries(torch.arange(221).expand(2, -1), (7, 9), (13, 17))
        pred = model(image, xy, cell)
        (pred - torch.rand_like(pred)).abs().mean().backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        for module in (model.tgca.offset, model.tgca.refine, model.encoder,
                       model.tafg.mask, model.tafg.saliency, model.tafg.noise, model.decoder):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()), 0)
        torch.testing.assert_close(model.render(image, (13, 17), 23),
                                   pred.view(2, 1, 13, 17))

    def test_metrics_and_degradation(self):
        x = torch.rand(1, 1, 24, 31)
        self.assertEqual(metrics(x, x), (float("inf"), 1.))
        im = Image.fromarray(np.arange(96 * 96).reshape(96, 96).astype("uint8"))
        for _ in range(12):
            y = degrade(im, 32)
            self.assertEqual(y.shape, (1, 32, 32))
            self.assertTrue(((y >= 0) & (y <= 1)).all())


if __name__ == "__main__":
    unittest.main()
