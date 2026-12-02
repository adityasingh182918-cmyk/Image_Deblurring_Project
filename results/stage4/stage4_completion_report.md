# Stage 4 NAFNet-SA Verification

Generated: 2026-11-19T18:08:01.029331+00:00

Overall status: **PASS**

## Architecture configuration

`{"attention_placement": "after_each_nafblock", "decoder_blocks": [1, 1, 1, 1], "encoder_blocks": [1, 1, 1, 28], "input_channels": 3, "middle_blocks": 1, "output_channels": 3, "spatial_attention_enabled": true, "spatial_attention_kernel": 7, "width": 32}`

Original NAFNet: **17,111,907** parameters (17,111,907 trainable).
NAFNet-SA: **17,115,471** parameters (17,115,471 trainable); **3,564 additional** parameters across 36 spatial gates.

## Baseline comparison (batch 1, 256×256 CUDA forward)

| Model | Parameters | Peak allocated GPU memory | Peak reserved GPU memory | Average forward time | Output shape |
|---|---:|---:|---:|---:|---|
| Original NAFNet | 17,111,907 | 137406464 bytes | 188743680 bytes | 25.422099997134257 ms | `[1, 3, 256, 256]` |
| NAFNet-SA | 17,115,471 | 205905920 bytes | 245366784 bytes | 32.75603333410496 ms | `[1, 3, 256, 256]` |

Timing is a short synthetic forward measurement after two warm-up passes, averaged over three forwards. It is an architecture smoke-test comparison, not a benchmark or quality result.

## Verification checks

| Check | Result | Details |
|---|---|---|
| Separate NAFNet-SA configuration | **PASS** | NAFNetSAConfig(backbone=NAFNetConfig(input_channels=3, output_channels=3, width=32, encoder_blocks=(1, 1, 1, 28), middle_blocks=1, decoder_blocks=(1, 1, 1, 1), dw_expand=2, ffn_expand=2, dropout_rate=0.0), spatial_attention_enabled=True, spatial_attention_kernel=7, attention_placement='after_each_nafblock') |
| Original baseline initializes on CPU | **PASS** | 17,111,907 total; 17,111,907 trainable |
| NAFNet-SA initializes on CPU | **PASS** | 17,115,471 total; 17,115,471 trainable |
| Parameter counts and one spatial gate per NAFBlock | **PASS** | baseline=17,111,907; NAFNet-SA=17,115,471; additional=3,564; gates=36 |
| Baseline state-dictionary compatibility | **PASS** | all matching NAFNet backbone tensors loaded; new spatial gates retained their initialization |
| CPU forward and RGB shape | **PASS** | input=(1, 3, 256, 256), output=(1, 3, 256, 256) |
| Odd-size padding and output restoration | **PASS** | input=(1, 3, 255, 257), output=(1, 3, 255, 257), pad factor=16 |
| Standalone Spatial Attention unit suite | **PASS** | 16/16 unit checks passed |
| Spatial module: Case 1: shape preservation | **PASS** | input=(1, 1, 8, 8), output=(1, 1, 8, 8), map=(1, 1, 8, 8) |
| Spatial module: Case 1: finite outputs | **PASS** | features and map are finite |
| Spatial module: Case 1: sigmoid map bounds | **PASS** | range=[0.143040,0.908386] |
| Spatial module: Case 1: backward gradients | **PASS** | input and spatial convolution gradients are finite |
| Spatial module: Case 2: shape preservation | **PASS** | input=(4, 8, 31, 19), output=(4, 8, 31, 19), map=(4, 1, 31, 19) |
| Spatial module: Case 2: finite outputs | **PASS** | features and map are finite |
| Spatial module: Case 2: sigmoid map bounds | **PASS** | range=[0.115113,0.899987] |
| Spatial module: Case 2: backward gradients | **PASS** | input and spatial convolution gradients are finite |
| Spatial module: Case 3: shape preservation | **PASS** | input=(1, 32, 64, 40), output=(1, 32, 64, 40), map=(1, 1, 64, 40) |
| Spatial module: Case 3: finite outputs | **PASS** | features and map are finite |
| Spatial module: Case 3: sigmoid map bounds | **PASS** | range=[0.048216,0.828017] |
| Spatial module: Case 3: backward gradients | **PASS** | input and spatial convolution gradients are finite |
| Spatial module: Case 4: shape preservation | **PASS** | input=(4, 3, 1, 5), output=(4, 3, 1, 5), map=(4, 1, 1, 5) |
| Spatial module: Case 4: finite outputs | **PASS** | features and map are finite |
| Spatial module: Case 4: sigmoid map bounds | **PASS** | range=[0.372420,0.638005] |
| Spatial module: Case 4: backward gradients | **PASS** | input and spatial convolution gradients are finite |
| Baseline initializes on CUDA | **PASS** | NVIDIA GeForce RTX 4050 Laptop GPU |
| Baseline CUDA comparison forward | **PASS** | shape=(1, 3, 256, 256), 25.42 ms avg |
| NAFNet-SA initializes on CUDA | **PASS** | NVIDIA GeForce RTX 4050 Laptop GPU; batch=1; patch=256x256 |
| NAFNet-SA CUDA forward | **PASS** | shape=(1, 3, 256, 256), 32.76 ms avg |
| NAFNet-SA CUDA backward and finite gradients | **PASS** | synthetic L1=1.151552; finite gradient tensors=736 |
| Internal attention visualization | **PASS** | synthetic feature maps saved to C:\Users\Lenovo\Desktop\Image project\results\stage4\visualizations\spatial_attention_internal_features.png; not a restored image or quality result |

## Limitations

- All architecture and attention tests use synthetic tensors; no GoPro test images were used.
- No training, optimizer, image-quality evaluation, or pretrained weight download was performed.
- CUDA comparison is batch 1 at 256x256; no full-resolution GPU forward was run.
- The spatial maps are internal feature visualizations, not restored images or evidence of quality improvement.
- NAFNet-SA state dict stores the original backbone under the `backbone.` prefix; use load_backbone_state_dict for original NAFNet checkpoints.
