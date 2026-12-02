# Stage 4: NAFNet-SA spatial attention

## Spatial Attention module

`src/models/spatial_attention.py` implements only the spatial branch described for this experiment. For an NCHW feature tensor, it computes channel mean and channel maximum maps, concatenates them into a two-channel tensor, applies a padded 7×7 convolution, and applies sigmoid. The resulting `[B,1,H,W]` weights multiply the original `[B,C,H,W]` features, so the input dimensions are preserved for any positive channel and spatial dimensions.

The convolution is initialized with Xavier-uniform weights and zero bias. Attention weights are newly learned parameters; they are not pretrained.

## NAFNet-SA placement

`src/models/nafnet_sa.py` wraps an instance of the existing `NAFNet` class and reuses its encoder, downsamplers, middle blocks, upsamplers, decoder blocks, skip connections, padding, ending convolution, and residual output. It applies a separate `SpatialAttention` module immediately after each NAFBlock output:

- Encoder feature channels: 32, 64, 128, 256.
- Middle feature channels: 512.
- Decoder feature channels: 256, 128, 64, 32.
- One independent gate per NAFBlock: 36 spatial gates total.

NAFBlock itself is unchanged, including its original Simplified Channel Attention. No external Channel Attention, CBAM wrapper, SE, or ECA module is used. The original `src/models/nafnet.py` and original NAFNet config remain separate and unchanged.

## Configuration and parameters

`configs/nafnet_gopro_width32_sa.json` repeats the original GoPro width-32 backbone settings and adds `spatial_attention_enabled`, kernel size 7, and placement `after_each_nafblock`. Each spatial gate has a 7×7 convolution with two input channels and one output channel: 99 parameters. Across 36 gates, NAFNet-SA adds 3,564 parameters to the original 17,111,907, for 17,115,471 total parameters.

## Baseline weight compatibility

The SA model stores the original network under `backbone.*` keys and gates under `encoder_attentions.*`, `middle_attentions.*`, and `decoder_attentions.*`. Consequently, a raw original NAFNet state dictionary does not load directly with `NAFNetSA.load_state_dict`. Use `NAFNetSA.load_backbone_state_dict(...)` to load matching original backbone parameters while leaving newly initialized spatial-attention parameters unchanged. No pretrained checkpoint was downloaded or used for Stage 4 verification.

## Verification boundary

The Stage 4 tests use synthetic tensors. The saved visualization shows an internal synthetic feature channel, its spatial gate, and the gated feature channel; it is not a restored image and does not demonstrate deblurring improvement. No model training or image-quality evaluation was performed.
