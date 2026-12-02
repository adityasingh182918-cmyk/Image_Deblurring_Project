# Stage 3 Original NAFNet Verification

Generated: 2026-11-19T17:57:58.640636+00:00

Overall status: **PASS**

## Architecture configuration

`{"decoder_blocks": [1, 1, 1, 1], "dropout_rate": 0.0, "dw_expand": 2, "encoder_blocks": [1, 1, 1, 28], "ffn_expand": 2, "input_channels": 3, "middle_blocks": 1, "output_channels": 3, "padding_factor": 16, "width": 32}`

Total parameters: **17,111,907**
Trainable parameters: **17,111,907**

## Verification checks

| Check | Result | Details |
|---|---|---|
| Official GoPro width-32 architecture settings | **PASS** | NAFNetConfig(input_channels=3, output_channels=3, width=32, encoder_blocks=(1, 1, 1, 28), middle_blocks=1, decoder_blocks=(1, 1, 1, 1), dw_expand=2, ffn_expand=2, dropout_rate=0.0) |
| CPU model initialization | **PASS** | 17,111,907 total parameters; 17,111,907 trainable |
| CPU forward on GoPro patch | **PASS** | input=(1, 3, 256, 256), output=(1, 3, 256, 256), 0.242s |
| Padding and original-size restoration | **PASS** | input=(1, 3, 255, 257), output=(1, 3, 255, 257), factor=16 |
| Full-resolution CPU forward | **PASS** | synthetic 720x1280 input -> (1, 3, 720, 1280) in 4.77s; no resize |
| No proposed attention modules | **PASS** | forbidden module classes found: none; original NAFBlock SCA remains |
| CUDA model initialization | **PASS** | NVIDIA GeForce RTX 4050 Laptop GPU; 17,111,907 parameters |
| CUDA forward on batch-1 GoPro patch | **PASS** | input=(1, 3, 256, 256), output=(1, 3, 256, 256) |
| CUDA backward with synthetic loss | **PASS** | L1 loss=1.178459; backward completed |
| Finite CUDA gradients | **PASS** | 664 parameter tensors have finite gradients |

Peak GPU memory allocated: `1034051584` bytes.
Peak GPU memory reserved: `1098907648` bytes.

## Limitations and scope

- Synthetic inputs only; no GoPro images or pretrained weights were loaded.
- No optimizer, training loop, or model training was started.
- This is the original NAFNet baseline; Spatial Attention and proposed external Channel Attention are not implemented.

Architecture notes and official references: [`docs/nafnet_original_architecture.md`](../../docs/nafnet_original_architecture.md).
