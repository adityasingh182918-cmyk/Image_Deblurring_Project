# Stage 5 NAFNet-CA Verification

Generated: 2026-11-19T18:21:12.685674+00:00

Overall status: **PASS**

## NAFNet-CA configuration

`{"attention_placement": "after_each_nafblock", "attention_type": "se", "channel_attention_enabled": true, "decoder_blocks": [1, 1, 1, 1], "encoder_blocks": [1, 1, 1, 28], "input_channels": 3, "middle_blocks": 1, "output_channels": 3, "reduction_ratio": 16, "width": 32}`

## Three-model comparison (same batch-1 256×256 CUDA methodology)

| Model | Total parameters | Trainable parameters | Additional vs NAFNet | CUDA forward | Peak allocated | Peak reserved | Output |
|---|---:|---:|---:|---:|---:|---:|---|
| Original NAFNet | 17,111,907 | 17,111,907 | 0 | 188.22923333694538 ms | 137406464 bytes | 188743680 bytes | `[1, 3, 256, 256]` |
| NAFNet-SA | 17,115,471 | 17,115,471 | 3,564 | 231.62543333213156 ms | 137443328 bytes | 188743680 bytes | `[1, 3, 256, 256]` |
| NAFNet-CA | 17,396,527 | 17,396,527 | 284,620 | 234.59479999534474 ms | 147083264 bytes | 211812352 bytes | `[1, 3, 256, 256]` |

CUDA forward measurements use two warm-up passes and three timed forwards averaged on the RTX 4050. Memory numbers include model parameters and forward working memory. These are synthetic smoke-test comparisons, not training or image-quality results.

NAFNet-CA forward/backward synthetic peak: `1164463616` allocated bytes, `1214251008` reserved bytes.

## Verification checks

| Check | Result | Details |
|---|---|---|
| Separate NAFNet-CA configuration | **PASS** | NAFNetCAConfig(backbone=NAFNetConfig(input_channels=3, output_channels=3, width=32, encoder_blocks=(1, 1, 1, 28), middle_blocks=1, decoder_blocks=(1, 1, 1, 1), dw_expand=2, ffn_expand=2, dropout_rate=0.0), channel_attention_enabled=True, attention_type='se', reduction_ratio=16, attention_placement='after_each_nafblock') |
| CPU model initialization and parameters | **PASS** | NAFNet=17,111,907; NAFNet-SA=17,115,471; NAFNet-CA=17,396,527; CA addition=284,620; gates=36 |
| Original NAFNet checkpoint compatibility | **PASS** | wrapped/prefixed original state dict loads into backbone; new CA weights remain initialized |
| No Spatial Attention in NAFNet-CA | **PASS** | SpatialAttention module count=0 |
| Original internal NAFBlock SCA preserved | **PASS** | 36 original SCA modules remain in the backbone |
| CPU forward and finite output | **PASS** | input=(1, 3, 256, 256), output=(1, 3, 256, 256) |
| Odd-size padding and output restoration | **PASS** | input=(1, 3, 255, 257), output=(1, 3, 255, 257), factor=16 |
| Standalone Channel Attention test suite | **PASS** | 20/20 checks passed |
| Channel module: Case 1: shape preservation | **PASS** | input=(1, 1, 8, 8), output=(1, 1, 8, 8), weights=(1, 1, 1, 1) |
| Channel module: Case 1: hidden dimension floor | **PASS** | hidden_channels=1 |
| Channel module: Case 1: finite outputs | **PASS** | refined features and channel weights are finite |
| Channel module: Case 1: sigmoid weight bounds | **PASS** | range=[0.500000,0.500000] |
| Channel module: Case 1: backward gradients | **PASS** | input and both fully connected layers have finite gradients |
| Channel module: Case 2: shape preservation | **PASS** | input=(4, 8, 31, 19), output=(4, 8, 31, 19), weights=(4, 8, 1, 1) |
| Channel module: Case 2: hidden dimension floor | **PASS** | hidden_channels=1 |
| Channel module: Case 2: finite outputs | **PASS** | refined features and channel weights are finite |
| Channel module: Case 2: sigmoid weight bounds | **PASS** | range=[0.497077,0.503056] |
| Channel module: Case 2: backward gradients | **PASS** | input and both fully connected layers have finite gradients |
| Channel module: Case 3: shape preservation | **PASS** | input=(1, 32, 64, 40), output=(1, 32, 64, 40), weights=(1, 32, 1, 1) |
| Channel module: Case 3: hidden dimension floor | **PASS** | hidden_channels=2 |
| Channel module: Case 3: finite outputs | **PASS** | refined features and channel weights are finite |
| Channel module: Case 3: sigmoid weight bounds | **PASS** | range=[0.498752,0.501297] |
| Channel module: Case 3: backward gradients | **PASS** | input and both fully connected layers have finite gradients |
| Channel module: Case 4: shape preservation | **PASS** | input=(4, 3, 1, 5), output=(4, 3, 1, 5), weights=(4, 3, 1, 1) |
| Channel module: Case 4: hidden dimension floor | **PASS** | hidden_channels=1 |
| Channel module: Case 4: finite outputs | **PASS** | refined features and channel weights are finite |
| Channel module: Case 4: sigmoid weight bounds | **PASS** | range=[0.353221,0.525718] |
| Channel module: Case 4: backward gradients | **PASS** | input and both fully connected layers have finite gradients |
| baseline CUDA comparison forward | **PASS** | shape=(1, 3, 256, 256), 188.23 ms avg |
| nafnet_sa CUDA comparison forward | **PASS** | shape=(1, 3, 256, 256), 231.63 ms avg |
| NAFNet-CA initializes on CUDA | **PASS** | NVIDIA GeForce RTX 4050 Laptop GPU |
| nafnet_ca CUDA comparison forward | **PASS** | shape=(1, 3, 256, 256), 234.59 ms avg |
| NAFNet-CA CUDA backward and finite gradients | **PASS** | shape=(1, 3, 256, 256); synthetic L1=1.130891; finite gradient tensors=808 |
| CUDA output shapes across all three models | **PASS** | all comparison outputs preserve the 1x3x256x256 input shape |
| Synthetic Channel Attention visualization | **PASS** | saved C:\Users\Lenovo\Desktop\Image project\results\stage5\visualizations\channel_attention_internal_features.png; internal features only, not restored imagery |

## Limitations

- All tests used synthetic features/images; no GoPro test images were used.
- No training, optimizer, PSNR/SSIM evaluation, or pretrained-weight download was performed.
- CUDA comparison used batch size 1 and 256x256 inputs; full-resolution GPU inference was not tested.
- Visualization shows synthetic internal feature maps and channel weights, not restored imagery or proof of quality improvement.
- NAFNet-CA checkpoints store original backbone weights under `backbone.`; load original weights with load_backbone_state_dict.
