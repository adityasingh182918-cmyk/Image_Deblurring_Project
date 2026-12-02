# Stage 5: NAFNet-CA and SE-style Channel Attention

## Independent Channel Attention module

`src/models/channel_attention.py` implements an SE-style channel gate. Given a feature map `F` with shape `[B,C,H,W]`, `AdaptiveAvgPool2d(1)` produces a channel descriptor `[B,C]`. A fully connected bottleneck maps `C → max(1, C // reduction_ratio)`, ReLU, then a second fully connected layer maps back to `C`; sigmoid yields `[B,C,1,1]` channel weights that multiply `F`. The default reduction ratio is 16 and is configurable.

The linear layers use Xavier/Kaiming initialization with zero biases. They are newly initialized and contain no downloaded or pretrained parameters.

## NAFNet-CA integration

`src/models/nafnet_ca.py` wraps the original NAFNet backbone. It applies one independent Channel Attention module immediately after every NAFBlock output in the encoder, middle, and decoder. The original NAFBlock implementation, including its original Simplified Channel Attention, remains intact. NAFNet-CA does not include Stage 4 Spatial Attention.

At width 32, its gate channel sizes follow the NAFNet feature stages:

- Encoder: 32, 64, 128, and 256 channels.
- Middle: 512 channels.
- Decoder: 256, 128, 64, and 32 channels.

There are 36 gates. With reduction ratio 16 and hidden width `max(1, C // 16)`, each gate adds `2*C*hidden + hidden + C` parameters. Total extra parameters are 284,620, taking the model from 17,111,907 to 17,396,527 parameters.

## How the three models differ

| Model | Additional module after each NAFBlock | Stage-specific external gate parameters |
|---|---|---:|
| Original NAFNet | None; original internal SCA remains in every NAFBlock | 0 |
| NAFNet-SA | 7×7 spatial gate using channel mean/max maps | 3,564 |
| NAFNet-CA | SE-style channel gate using global average pooling and a two-layer MLP | 284,620 |

NAFNet-SA and NAFNet-CA are independent experiments based on the same unchanged original NAFNet backbone. They are not combined in this stage.

## Baseline checkpoint compatibility

NAFNet-CA stores the original network under `backbone.*` keys and the new gate parameters under the attention module paths. Use `NAFNetCA.load_backbone_state_dict(...)` to load a raw original NAFNet state dict or common `state_dict`, `params`, and `params_ema` wrappers. It also strips a `module.` prefix. Only backbone parameters are loaded; new Channel Attention layers keep their initialization. No checkpoint was downloaded or loaded during verification.

## Verification boundary

The Stage 5 test scripts use synthetic tensors only. The visualization is an internal feature channel, its per-channel weights, and the recalibrated feature channel. It is not a restored image or evidence of improved deblurring. No model training or PSNR/SSIM evaluation was performed.
