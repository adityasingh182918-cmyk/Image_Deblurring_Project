# Original NAFNet architecture

This document describes the unmodified NAFNet baseline implemented for Stage 3. It does not contain the proposed NAFNet-SCA additions.

## Official GoPro configuration

The official GoPro width-32 configuration sets `width=32`, encoder block counts `[1, 1, 1, 28]`, `middle_blk_num=1`, and decoder block counts `[1, 1, 1, 1]`. The official config calls the network `NAFNetLocal`; the model here implements the canonical `NAFNet` graph with those same architecture settings, without BasicSR's local conversion wrapper. Its input/output channels are RGB (3), depthwise expansion is 2, feed-forward expansion is 2, and dropout is 0. The architecture values live in `configs/nafnet_gopro_width32.json`, separate from any training settings.

Official references:

- [GoPro width-32 configuration](https://github.com/megvii-research/NAFNet/blob/main/options/train/GoPro/NAFNet-width32.yml)
- [Official NAFNet architecture](https://github.com/megvii-research/NAFNet/blob/main/basicsr/models/archs/NAFNet_arch.py)
- [Paper: Simple Baselines for Image Restoration](https://arxiv.org/abs/2204.04676)

## NAFBlock

Each NAFBlock has two residual branches. The first branch applies channel-wise LayerNorm2d, a 1×1 expansion, a 3×3 depthwise convolution, SimpleGate, the original Simplified Channel Attention (SCA), a 1×1 projection, and optional dropout. The second branch applies LayerNorm2d, another 1×1 expansion, SimpleGate, a 1×1 projection, and optional dropout.

The residual scale parameters `beta` and `gamma` start at zero, following the original implementation. There are no ReLU/GELU activations. SimpleGate multiplies the two channel halves elementwise. SCA is the original block-internal operation: global average pooling followed by a pointwise channel convolution and multiplication. It is not the project's future external Channel Attention module.

LayerNorm2d computes mean and variance over channels independently at each pixel, with learnable per-channel affine parameters and epsilon `1e-6`. The depthwise convolution uses `groups=expanded_channels`.

## Encoder, middle, decoder, and residual output

The initial 3×3 convolution maps RGB to width 32. Four encoder stages contain `[1, 1, 1, 28]` NAFBlocks at widths 32, 64, 128, and 256. Each stage is followed by a 2×2 stride-2 convolution that doubles channels. The single middle NAFBlock operates at 512 channels.

Each of the four decoder steps maps channels with a 1×1 convolution and PixelShuffle(2), adds the matching encoder skip feature, and applies its `[1, 1, 1, 1]` NAFBlocks at widths 256, 128, 64, and 32. A final 3×3 convolution predicts an image residual, which is added to the input.

Four downsampling stages require height and width divisible by 16. The model pads only the bottom and right with zeros to the next multiple of 16, runs the network, then crops the output back to the original height and width. This keeps arbitrary positive spatial dimensions intact without resizing.

## Project implementation boundary

The implementation uses plain PyTorch modules and keeps official module names (`intro`, `ending`, `encoders`, `downs`, `middle_blks`, `ups`, and `decoders`) to make future weight mapping straightforward. No BasicSR dependency or pretrained weights are used. There are no spatial attention, CBAM, SE, ECA, or proposed NAFNet-SCA modules. The implementation's only project-level adaptations are a validated JSON/dataclass configuration and explicit input/padding checks.
