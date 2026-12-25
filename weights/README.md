# FT120 model card

**Intended use.** Single-channel infrared super-resolution at integer or fractional scales. Inputs are 8-bit grayscale intensities scaled to [0, 1]. The network predicts intensities, not calibrated temperatures. Generated fine detail may be inaccurate.

## Artifact

FT120.pth contains a flat mapping from 334 parameter names to 22,323,847 floating-point values. It holds the exponential moving average at fine-tuning epoch 120. There is no training configuration, optimizer state, epoch counter, dataset or fixed kernel in the file. Instantiate IISR() with the defaults before strict loading. The model constructs the fixed Gaussian and derivative filters locally. Verify the file against [SHA256SUMS](SHA256SUMS).

## Provenance and limitations

The backbone is a grayscale LIIF RDN-B with 16 residual dense blocks, 8 layers per block and growth 64. TGCA uses Gaussian scales 0.5, 1 and 2, a maximum offset of half an LR pixel and a learned gradient refinement. TAFG uses real 2D Fourier transforms. The decoder has four hidden layers of width 256.

The initial run trained for 1,000 epochs with a change to bicubic degradation during training. Fine-tuning began from the EMA weights selected at base epoch 977. The first seven fine-tuning epochs used 614 images. From epoch 8, training used all 653 local images, including the 10 monitoring images and all 30 local test references. The later schedule reduced the learning rate every ten epochs. FT120 was selected by ×4 training-subset PSNR among the saved late-stage checkpoints. Training used 64, 80 and 96 pixel LR crops, mixed continuous and fixed scales in [2, 4], 4,096 queries, L1 + 10 × MSE and EMA decay 0.999.

The original evaluation images overlap with training. The checkpoint is provided for inference, inspection and initialization. It does not establish independent benchmark performance or reproduce the paper's reported scores. Use separate, previously unseen data for evaluation. The release excludes dataset images and split manifests.

## License

The FT120 weights are released under the [MIT license](../LICENSE). Copyright (c) 2026 Mingyu Ge.
