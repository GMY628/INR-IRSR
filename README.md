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
[![Weights](https://img.shields.io/badge/Weights-Download-475569)](#model-weights)

[Overview](#overview) · [Pipeline](#pipeline) · [Quick start](#quick-start) · [Training](#training) · [Batch inference](#batch-inference) · [Citation](#citation)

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
```

### Reconstruct an image

Use an 8-bit infrared image as `lr.png`. Replace the filename with your own input path.

```bash
python demo.py --model weights/FT120.pth --input lr.png --output results/sr.png --scale 2.5
python demo.py --model weights/FT120.pth --input lr.png --output results/custom.png --size 720 1280
```

`--size` takes height followed by width. The scripts select CUDA when available. Use `--device cpu` to run on CPU. Reduce `--chunk` from 32768 to limit decoder memory.

### Model weights

[Download FT120.pth](https://github.com/GMY628/INR-IRSR/raw/refs/heads/main/weights/FT120.pth)

Place the file in `weights/`. It contains **22,323,847 learned parameters**.

> [!NOTE]
> The local M3FD and RoadScene examples overlap with the training data. Use a separate, unseen test set to measure generalization.

<details>
<summary><b>Load the weights in Python</b></summary>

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

Prepare separate sets of 8-bit infrared HR images for training and validation. The baseline requires images at least 256 pixels wide and tall. RGB inputs are converted to grayscale.

List one image path per line in `splits/train.txt` and `splits/val.txt`. Paths can be absolute or relative to the manifest. Alternatively, set `train_dataset` and `val_dataset` in the configuration to two image directories.

### Train from scratch

```bash
python train.py --config configs/train-m3fd-bicubic.json --out save/rdn-iisr
```

Each epoch samples a crop per image, a continuous scale in [2, 4] and 4,096 queries. The default recipe uses 64×64 LR crops and an L1 objective.

| Configuration | Purpose |
| --- | --- |
| [Bicubic](configs/train-m3fd-bicubic.json) | Default baseline with AdamW, batch size 8, initial learning rate 1e-4 and EMA decay 0.999. |
| [Degradation](configs/train-rdn-iisr.json) | Variable-scale grayscale adaptation of DifIISR with blur, resampling, noise and JPEG compression. |

<details>
<summary><b>Resume training and inspect checkpoints</b></summary>

```bash
python train.py --config configs/train-m3fd-bicubic.json --out save/rdn-iisr --resume
```

The trainer restores the model, AdamW optimizer and scheduler from `epoch-last.pth`.

| Output | Contents |
| --- | --- |
| `epoch-last.pth` | Training state for resuming |
| `epoch-best.pth` | Model selected by mean validation PSNR at 4× |
| `epoch-N.pth` | Periodic model snapshot |
| `log.csv`, `config.json` | Learning rate, losses, validation metrics and run settings |

Use `--epochs 1 --workers 0` for a short check. The trainer clips the global gradient norm to 1.0 by default. If training becomes unstable, use `--resume --resume-lr 0.0001` with a finite checkpoint.

</details>

## Batch inference

Run `test.py` on a folder of low-resolution images. It saves grayscale PNGs in one directory per scale, such as `results/x4/`. No reference images are required.

```bash
python test.py --lr-dir data/LR --scale 4 --out results
python test.py --lr-dir data/LR --scale 2 2.5 3 3.5 4 6 8 --out results
```

The default model is `weights/FT120.pth`. To use your own checkpoint, pass `--model save/rdn-iisr/epoch-best.pth`.

For paired images, add `--input data/HR` to match the exact reference dimensions. For example, `data/HR/scene.png` matches `scenex4.png`, `scene_x4.png` or `scene.png` in the LR folder. Using `--input` alone creates LR inputs by bicubic downsampling.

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

The [MIT license](LICENSE) covers the new code and model weights. The same file includes the BSD 3-Clause notice for LIIF and the MIT notice for DifIISR. Dataset and paper figure rights remain with their respective owners.
