# Stage 6 NAFNet-SCA Verification

Generated: 2026-11-19T18:26:28.809535+00:00

Overall: **PASS** (18/18 checks)

## Four-model synthetic CUDA benchmark

| Model | Total parameters | Additional vs baseline | Trainable | CUDA forward | Peak allocated | Peak reserved |
|---|---:|---:|---:|---:|---:|---:|
| NAFNet | 17,111,907 | 0 | 17,111,907 | 27.77003333903849 ms | 155232768 bytes | 207618048 bytes |
| NAFNet-SA | 17,115,471 | 3,564 | 17,115,471 | 29.276966670295224 ms | 155269632 bytes | 207618048 bytes |
| NAFNet-CA | 17,396,527 | 284,620 | 17,396,527 | 30.99810000276193 ms | 156389888 bytes | 207618048 bytes |
| NAFNet-SCA | 17,400,091 | 288,184 | 17,400,091 | 36.01179999532178 ms | 226083328 bytes | 281018368 bytes |

Same device, synthetic input `[1,3,256,256]`, two warm-ups and three timed forwards. Timing and peak forward memory are measured in eval/inference mode. These are architecture smoke-test benchmarks, not image-quality results.

## Checks

| Check | Result | Details |
|---|---|---|
| SCA config and spatial-then-channel order | PASS | NAFNetSCAConfig(backbone=NAFNetConfig(input_channels=3, output_channels=3, width=32, encoder_blocks=(1, 1, 1, 28), middle_blocks=1, decoder_blocks=(1, 1, 1, 1), dw_expand=2, ffn_expand=2, dropout_rate=0.0), spatial_attention_enabled=True, spatial_attention_kernel=7, channel_attention_enabled=True, attention_type='se', reduction_ratio=16, attention_placement='after_each_nafblock') |
| Combined attention shapes, finite bounded weights, gradients and varied inputs | PASS | 3 synthetic shapes/batch sizes passed |
| CPU initialization and parameter counts | PASS | params={'nafnet_parameters': 17111907, 'nafnet_sa_parameters': 17115471, 'nafnet_ca_parameters': 17396527, 'nafnet_sca_parameters': 17400091}; combined gates=36 |
| Original NAFBlock SCA remains | PASS | 36 backbone NAFBlocks |
| CPU forward finite and shape preserving | PASS | (1, 3, 256, 256) |
| Odd dimensions and batch-2 CPU input | PASS | (2, 3, 255, 257) |
| Original baseline checkpoint maps to backbone | PASS | Backbone loaded; new attention parameters remain independently initialized |
| CUDA and RTX 4050 detected | PASS | NVIDIA GeForce RTX 4050 Laptop GPU; VRAM=6438780928; CUDA runtime=12.6 |
| NAFNet CUDA batch-1 256x256 forward | PASS | (1, 3, 256, 256) |
| NAFNet-SA CUDA batch-1 256x256 forward | PASS | (1, 3, 256, 256) |
| NAFNet-CA CUDA batch-1 256x256 forward | PASS | (1, 3, 256, 256) |
| NAFNet-SCA CUDA batch-1 256x256 forward | PASS | (1, 3, 256, 256) |
| SCA CUDA backward and finite gradients | PASS | peak allocated=1163202048; reserved=1224736768 |
| NAFNet comparative CUDA benchmark | PASS | 27.77 ms |
| NAFNet-SA comparative CUDA benchmark | PASS | 29.28 ms |
| NAFNet-CA comparative CUDA benchmark | PASS | 31.00 ms |
| NAFNet-SCA comparative CUDA benchmark | PASS | 36.01 ms |
| Architecture and internal attention visualizations | PASS | PNG diagrams/features saved; synthetic only |

## Limits

- Synthetic inputs only; no GoPro images used.
- No model training, PSNR/SSIM, or image-quality conclusions.
- CUDA timings are synthetic architecture benchmarks at batch 1 and 256x256.
- Original checkpoint loads only matching baseline backbone weights; added attention gates require independent parameters.
