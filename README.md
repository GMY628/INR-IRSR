<div align="center">

# INR-IRSR

### An Infrared Characteristics-Driven Model for Arbitrary-Scale Infrared Image Super-Resolution

**AAAI 2027**

Haiyu Song¹ · Mingyu Ge¹ · Zeyu Wang¹ · Tao Ning¹ · Haoran Duan²

<sub>¹ Dalian Minzu University &nbsp;&nbsp; ² Tsinghua University</sub>

<br>

[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](#quick-start)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![License](https://img.shields.io/badge/License-MIT-287C70)](LICENSE)
[![Weights](https://img.shields.io/badge/Weights-FT120-475569)](weights/README.md)

[Overview](#overview) · [Pipeline](#pipeline) · [Quick start](#quick-start) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

</div>

## Overview

INR-IRSR reconstructs a single infrared image at any requested resolution. One set of weights supports integer and fractional scales, such as **2.5×**, as well as an explicit output height and width.

<p align="center">
  <a href="assets/overview.png"><img src="assets/overview.png" width="100%" alt="A fixed sampling grid mixes points across thermal boundaries. Gradient-aligned sampling follows the boundary, while frequency gating attenuates stripe noise."></a>
</p>

**Figure 1 · Why infrared images need special treatment.** Near a warm object, a fixed sampling grid can mix the object's response with the cooler background. In smooth regions, sharpening can amplify sensor stripes. Our model addresses these problems separately by learning where to sample and which high-frequency details to retain.

## Pipeline

<p align="center">
  <a href="assets/pipeline.png"><img src="assets/pipeline.png" width="100%" alt="RDN-B encoder feeding parallel TGCA and TAFG branches. Aligned coordinates index the filtered features before the decoder predicts an infrared intensity."></a>
</p>

**Figure 2 · From an LR image to a continuous intensity field.** A grayscale RDN-B encoder computes features once. Two branches use those features in parallel.

| Component | Role |
| --- | --- |
| **TGCA** · Thermal-Gradient Coordinate Alignment | Estimates the local thermal gradient across Gaussian scales. A learned signed offset moves each query up to half an LR pixel along that direction. |
| **TAFG** · Thermal-Target-Aware Frequency Gating | Filters stripe-like frequencies and uses thermal saliency and noise confidence to blend the original and filtered detail. |
| **Implicit decoder** | Samples the regulated features at each aligned position, then uses the relative offset and pixel-cell size to predict one intensity per target pixel. |

See the [model implementation](iisr/model.py) and [encoder](iisr/rdn.py). Click either figure for the full-resolution version.

## Quick start

Use Python 3.10+ and PyTorch 2.6+. For GPU acceleration, install a CUDA-enabled build of PyTorch first.

```bash
git clone https://github.com/GMY628/INR-IRSR.git
cd INR-IRSR
python -m pip install -r requirements.txt
python -m unittest -v
```

### Reconstruct an image

Use an 8-bit infrared image as `lr.png`. Replace the filename with your own input path.

```bash
python demo.py --model weights/FT120.pth --input lr.png --output results/sr.png --scale 2.5
python demo.py --model weights/FT120.pth --input lr.png --output results/custom.png --size 720 1280
```

`--size` takes height followed by width. The scripts select CUDA when available. Use `--device cpu` to run on CPU. Reduce `--chunk` from 32768 to limit decoder memory.

### FT120 weights

[Download FT120.pth](https://github.com/GMY628/INR-IRSR/raw/refs/heads/main/weights/FT120.pth) · [Model card](weights/README.md) · [SHA-256](weights/SHA256SUMS)

FT120 contains **22,323,847 learned parameters** from the exponential moving average at fine-tuning epoch 120. The file contains only named tensors. If you download it separately, place it in `weights/`.

> [!IMPORTANT]
> FT120 was fine-tuned on 653 images, including all 10 M3FD and 20 RoadScene references in our local evaluation folders. Scores on those images measure training-set reconstruction. Use previously unseen images to evaluate generalization. For a clean benchmark, train from scratch on disjoint splits.

<details>
<summary><b>Load FT120 in Python</b></summary>

```python
import torch
from iisr import IISR

model = IISR().eval()
params = torch.load("weights/FT120.pth", map_location="cpu", weights_only=True)
model.load_state_dict(params, strict=True)

lr = torch.rand(1, 1, 32, 48)
sr = model.render(lr, size=(80, 120)).clamp(0, 1)
assert sr.shape == (1, 1, 80, 120)
```

Use float32 inputs shaped `[B, 1, H, W]` in [0, 1]. For differentiable point queries, call `model(lr, xy, cell)`. Both query tensors have shape `[B, Q, 2]` in (x, y) order, measured in LR pixels. The first pixel center is (0, 0). For output size (H_out, W_out), the cell is (W / W_out, H / H_out).

</details>

## Training

### Prepare the data

Supply two flat directories of infrared HR images. RGB files are converted to grayscale. Convert higher bit depths with a fixed sensor range before use. The baseline requires at least 256 pixels along each dimension.

```bash
python split.py data/M3FD/Ir data/RoadScene/Ir --seed 42 --val-count 10
```

The split tool writes four manifests under a new `splits/` directory. It reserves 20 test images per dataset and 10 additional M3FD images for validation. The remaining M3FD images are used for training. The original images stay in place. Check for duplicate content across folders before training.

### Train from scratch

```bash
python train.py --config configs/train-m3fd-bicubic.json --out save/rdn-iisr
```

Each epoch samples a crop per image, a continuous scale in [2, 4] and 4,096 queries. The default recipe uses 64×64 LR crops and an L1 objective.

| Configuration | Purpose |
| --- | --- |
| [Bicubic](configs/train-m3fd-bicubic.json) | Default baseline with AdamW, batch size 8, initial learning rate 1e-4 and EMA decay 0.999. |
| [Degradation](configs/train-rdn-iisr.json) | Variable-scale grayscale adaptation of DifIISR with blur, resampling, noise and JPEG compression. |
| [Fine-tuning](configs/finetune.json) | Mixed patch sizes, stratified scales, gradient-guided query sampling and L1 + 10 × MSE. |

These recipes provide starting points for new experiments. The [model card](weights/README.md) describes how the historical FT120 run changed over time.

<details>
<summary><b>Resume, fine-tune and inspect checkpoints</b></summary>

```bash
python train.py --config configs/train-m3fd-bicubic.json --out save/rdn-iisr --resume
python train.py --config configs/finetune.json --out save/finetune
```

The first command restores AdamW and the scheduler from `epoch-last.pth`. The second starts a new run from `save/rdn-iisr/epoch-best.pth`. To initialize from FT120 instead, set `pretrained` to `weights/FT120.pth` in the fine-tuning configuration.

| Output | Contents |
| --- | --- |
| `epoch-last.pth` | Training state for resuming |
| `epoch-best.pth` | Model selected by mean validation PSNR at 4× |
| `epoch-N.pth` | Periodic model snapshot |
| `log.csv`, `config.json` | Learning rate, losses, validation metrics and run settings |

Use `--epochs 1 --workers 0` for a short check. The trainer clips the global gradient norm to 1.0 by default. If training becomes unstable, use `--resume --resume-lr 0.0001` with a finite checkpoint.

</details>

## Evaluation

Evaluate at **2×, 2.5×, 3×, 3.5×, 4×, 6× and 8×**. The following commands use your own trained checkpoint and the manifests from `split.py`.

```bash
python test.py --config configs/test-m3fd.json --model save/rdn-iisr/epoch-best.pth --save
python test.py --config configs/test-roadscene.json --model save/rdn-iisr/epoch-best.pth
```

For existing LR/HR pairs, supply both folders. For `a.png` in HR, the loader checks `ax4.png`, `a_x4.png` and `a.png` in LR, in that order.

```bash
python test.py --model weights/FT120.pth --input data/HR --lr-dir data/LR/X4 --scale 4 --out results/paired --save
```

- **Inputs.** Without `--lr-dir`, Pillow bicubic downsampling generates LR images. Each dimension is rounded independently. Reconstruction uses the exact HR size.
- **Metrics.** PSNR and SSIM use floating-point grayscale intensities clipped to [0, 1] without border shaving. SSIM uses an 11×11 valid Gaussian window with σ = 1.5. For optional LPIPS at 4×, install `lpips` and a compatible torchvision build, then add `--lpips`.
- **Outputs.** Each run writes per-image results and scale means to `metrics.csv` in the output directory. Use `--save` for reconstructed PNGs and a distinct `--out` to preserve earlier results.

## Citation

If you use this work in your research, please cite the paper.

```bibtex
@inproceedings{song2027infrared,
  title     = {An Infrared Characteristics-Driven Model for Arbitrary-Scale Infrared Image Super-Resolution},
  author    = {Song, Haiyu and Ge, Mingyu and Wang, Zeyu and Ning, Tao and Duan, Haoran},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements and license

The encoder builds on [LIIF](https://github.com/yinboc/liif) and the degradation pipeline draws on [DifIISR](https://github.com/zirui0625/DifIISR). We thank the authors for sharing their implementations.

The [MIT license](LICENSE) covers the new code and FT120 weights. Keep the [LIIF](LICENSE-LIIF) and [DifIISR](LICENSE-DifIISR) notices with their respective components. Dataset and paper figure rights remain with their respective owners.
