# U-Net Image Deblurring Baseline - Implementation Report

Generated: 2026-11-26 15:48 UTC  
Status: **IMPLEMENTED AND VERIFIED**  
Scope: architecture implementation and smoke tests only. **No training or optimizer update was performed.**

## Purpose and provenance

This adds a separate U-Net image-restoration baseline alongside Original NAFNet, NAFNet-SA, NAFNet-CA, and NAFNet-SCA. The implementation follows the standard U-shaped encoder/decoder and feature-concatenation skip-connection pattern, with the exact channel widths requested for this project. The U-shaped concept is described by Ronneberger, Fischer, and Brox in [U-Net (2015)](https://arxiv.org/abs/1505.04597). This project implementation is independently written in PyTorch; it does not import another U-Net implementation or load pretrained weights.

The expected task is paired restoration: a blurry RGB tensor is input, and a predicted sharp RGB tensor is output. It uses the existing data transform convention: RGB, float32, values scaled to `[0, 1]`. No resizing or normalization is done inside the model.

## Architecture

Each convolution block is two repetitions of `Conv2d(3x3, padding=1) -> BatchNorm2d -> ReLU`. Encoder stages use `MaxPool2d(2, stride=2)`. The bottleneck uses 1024 channels. Four `ConvTranspose2d(2, stride=2)` layers upsample decoder features; each upsample is concatenated with the matching encoder feature and passed through a convolution block. A final `Conv2d(1x1)` predicts three output channels.

| Position | Channels | Operation |
|---|---:|---|
| Encoder 1 | 64 | Conv block, save skip, max pool |
| Encoder 2 | 128 | Conv block, save skip, max pool |
| Encoder 3 | 256 | Conv block, save skip, max pool |
| Encoder 4 | 512 | Conv block, save skip, max pool |
| Bottleneck | 1,024 | Conv block |
| Decoder 4 to 1 | 512, 256, 128, 64 | Transposed convolution, concatenate corresponding skip, conv block |
| Output | 3 | 1x1 convolution for RGB prediction |

Total parameters: **31,037,763**, all trainable.

This is a plain U-Net baseline, not a residual-output model. Predictions are not clamped inside the network; the project’s metric/inference paths can apply their existing output handling. This leaves the training target convention unchanged.

## Spatial dimensions

Four max-pooling levels imply a downsampling factor of 16. Before the encoder, the model pads only the bottom/right edges to the next multiple of 16. After decoding, it crops to the input height and width. Decoder features are also aligned with each skip tensor before concatenation. Thus odd dimensions and dimensions not divisible by 16 are supported without resizing the image.

Verified examples:

- `[1, 3, 256, 256] -> [1, 3, 256, 256]`
- `[1, 3, 255, 257] -> [1, 3, 255, 257]`
- `[4, 3, 256, 256] -> [4, 3, 256, 256]`
- `[1, 3, 720, 1280] -> [1, 3, 720, 1280]`

All outputs tested were finite and retained 3 RGB channels.

## Verification environment and results

Environment: Python 3.13.17; PyTorch 2.14.1+cu126; PyTorch CUDA runtime 12.6; NVIDIA GeForce RTX 4050 Laptop GPU; reported device capacity 6,438,780,928 bytes (6,141 MiB).

| Check | Result | Measurement |
|---|---|---|
| Import/config/model initialization | PASS | `UNet` loads using `configs/unet_gopro.json`. |
| Parameter count | PASS | 31,037,763 total and trainable. |
| CPU 256x256 forward | PASS | `[1,3,256,256]` preserved; finite RGB output; 0.390 s. |
| Odd-size CPU forward | PASS | `[1,3,255,257]` preserved; finite RGB output; 0.334 s. |
| CUDA available and device identified | PASS | RTX 4050 Laptop GPU; 6,141 MiB reported. |
| Batch-4 CUDA forward and backward | PASS | `[4,3,256,256]` input/output; all 64 gradient tensors finite; no optimizer step; 0.718 s. |
| Batch-4 CUDA peak memory | PASS | 1,645,404,160 bytes allocated (about 1.53 GiB); 2,503,999,488 bytes reserved (about 2.33 GiB). |
| Full-resolution CUDA forward | PASS | `[1,3,720,1280]` preserved; finite output; 0.236 s. |
| Full-resolution CUDA peak memory | PASS | 1,760,581,632 bytes allocated (about 1.64 GiB); 2,480,930,816 bytes reserved (about 2.31 GiB). |
| Errors/OOMs | PASS | None. No configurations were skipped. |

The timings are single smoke-test observations, not averaged performance benchmarks. Peak values include the model and measured forward/backward allocations within that process. The CUDA gradient test deliberately does not create an optimizer or update weights, so it does not establish the full memory footprint or stability of an actual training step.

Machine-readable measurements are in `results/unet_verification_report.json`.

## Files created or updated

- `src/models/unet.py` - independent configurable U-Net implementation and config loader.
- `src/models/__init__.py` - exports `UNet`, `UNetConfig`, and `load_unet_config`.
- `configs/unet_gopro.json` - model and proposed GoPro training-preparation settings; `training_enabled` is false.
- `scripts/verify_unet.py` - sequential CPU/CUDA architecture verification; writes the JSON verification record.
- `results/unet_verification_report.json` - measured verification results.
- `docs/unet_implementation_report.md` - this report.

No NAFNet architecture or training configuration was changed. No dataset image, split, prior checkpoint, or prior result was modified. No official test evaluation was run.

## Limitations and next stage boundary

- This architecture has not been trained and has no learned U-Net checkpoint or restoration-quality metrics.
- The full-resolution test used inference mode; a full-resolution backward/training pass was not attempted.
- The batch-4 check verifies gradients but performs no optimizer update. A training preflight should measure optimizer-state memory and sustained throughput before committing to full training.
- The configuration is preparation-only. This work did not add U-Net to the trainer, select a checkpoint, change the application, or begin training.
- The original U-Net paper addressed biomedical segmentation; this project adapts its general encoder/decoder pattern for RGB image restoration on paired GoPro data.
