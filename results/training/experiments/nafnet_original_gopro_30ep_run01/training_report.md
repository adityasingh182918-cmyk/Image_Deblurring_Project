# Original NAFNet GoPro 30-Epoch Training Report

Status: **COMPLETED**

- Completed: 30/30 epochs.
- Training data: 1725 pairs / 432 batches per epoch.
- Architecture: Original NAFNet, width 32, encoder [1, 1, 1, 28], one middle block, decoder [1, 1, 1, 1], RGB.
- Initialization: scratch; no old checkpoint loaded.
- Training: batch 4, 256×256, FP32, AdamW (lr 0.001, wd 0.001, betas 0.9/0.9), PSNRLoss, 30-epoch cosine schedule.
- Total runtime: 3.43 hours; summed epoch time 3.42 hours.
- Peak CUDA memory: 3.92 GiB allocated / 5.54 GiB reserved.
- Best full-validation result: epoch 30, PSNR 26.5555 dB, SSIM 0.797952, loss -26.551598 over 378 images.
- Latest checkpoint: `C:\Users\Lenovo\Desktop\Image project\results\training\experiments\nafnet_original_gopro_30ep_run01\checkpoints\latest.pth`.
- Best checkpoint: `C:\Users\Lenovo\Desktop\Image project\results\training\experiments\nafnet_original_gopro_30ep_run01\checkpoints\best_psnr.pth`.
- Official GoPro test split used: **No**.

## Epoch metrics

| Epoch | Train loss | Validation kind | Val loss | PSNR dB | SSIM | Images | Train min | Val min | Peak allocated GiB | Peak reserved GiB |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -26.671365 | quick | -24.900054 | 24.9014 | 0.741892 | 16 | 2.93 | 0.18 | 3.92 | 5.54 |
| 2 | -27.133961 | quick | -25.182663 | 25.1833 | 0.748941 | 16 | 3.54 | 0.35 | 3.92 | 5.54 |
| 3 | -27.247903 | quick | -25.192781 | 25.1945 | 0.749379 | 16 | 3.71 | 0.44 | 3.92 | 5.54 |
| 4 | -27.379364 | quick | -25.297975 | 25.3024 | 0.750225 | 16 | 3.64 | 0.52 | 3.92 | 5.54 |
| 5 | -27.439158 | full | -25.420844 | 25.4226 | 0.770983 | 378 | 3.57 | 12.91 | 3.92 | 5.54 |
| 6 | -27.383050 | quick | -25.289011 | 25.2902 | 0.750249 | 16 | 3.69 | 0.60 | 3.92 | 5.54 |
| 7 | -27.548971 | quick | -25.377473 | 25.3802 | 0.749463 | 16 | 3.61 | 0.56 | 3.92 | 5.54 |
| 8 | -27.532782 | quick | -25.503657 | 25.5055 | 0.751445 | 16 | 3.52 | 0.64 | 3.92 | 5.54 |
| 9 | -27.627411 | quick | -25.457136 | 25.4579 | 0.754217 | 16 | 3.48 | 0.59 | 3.92 | 5.54 |
| 10 | -27.628786 | full | -25.619237 | 25.6206 | 0.777205 | 378 | 3.46 | 14.45 | 3.92 | 5.54 |
| 11 | -27.771536 | quick | -25.589220 | 25.5922 | 0.758799 | 16 | 3.47 | 0.62 | 3.92 | 5.54 |
| 12 | -27.876709 | quick | -25.591593 | 25.5931 | 0.757641 | 16 | 3.47 | 0.63 | 3.92 | 5.54 |
| 13 | -27.834053 | quick | -25.694474 | 25.6955 | 0.759581 | 16 | 3.48 | 0.62 | 3.92 | 5.54 |
| 14 | -27.963178 | quick | -25.582900 | 25.5838 | 0.757600 | 16 | 3.49 | 0.63 | 3.92 | 5.54 |
| 15 | -27.918105 | full | -25.821409 | 25.8237 | 0.781664 | 378 | 3.49 | 14.63 | 3.92 | 5.54 |
| 16 | -28.134548 | quick | -25.561201 | 25.5619 | 0.756511 | 16 | 3.46 | 0.61 | 3.92 | 5.54 |
| 17 | -28.100385 | quick | -25.757439 | 25.7593 | 0.761684 | 16 | 3.46 | 0.65 | 3.92 | 5.54 |
| 18 | -28.242032 | quick | -25.896048 | 25.8986 | 0.765790 | 16 | 3.48 | 0.64 | 3.92 | 5.54 |
| 19 | -28.347004 | quick | -25.846290 | 25.8475 | 0.765651 | 16 | 3.48 | 0.63 | 3.92 | 5.54 |
| 20 | -28.396484 | full | -26.097161 | 26.0996 | 0.788265 | 378 | 3.68 | 15.26 | 3.92 | 5.54 |
| 21 | -28.497172 | quick | -26.170185 | 26.1727 | 0.771686 | 16 | 3.46 | 0.62 | 3.92 | 5.54 |
| 22 | -28.551477 | quick | -26.174500 | 26.1764 | 0.770553 | 16 | 3.51 | 0.62 | 3.92 | 5.54 |
| 23 | -28.731434 | quick | -26.299262 | 26.3008 | 0.773969 | 16 | 3.47 | 0.62 | 3.92 | 5.54 |
| 24 | -28.634448 | quick | -26.426937 | 26.4289 | 0.777189 | 16 | 3.49 | 0.62 | 3.92 | 5.54 |
| 25 | -28.875742 | full | -26.434690 | 26.4374 | 0.795691 | 378 | 3.47 | 14.70 | 3.92 | 5.54 |
| 26 | -28.715780 | quick | -26.463026 | 26.4653 | 0.779219 | 16 | 3.46 | 0.63 | 3.92 | 5.54 |
| 27 | -28.885953 | quick | -26.516968 | 26.5196 | 0.780396 | 16 | 3.53 | 0.63 | 3.92 | 5.54 |
| 28 | -28.997208 | quick | -26.574296 | 26.5772 | 0.781494 | 16 | 3.47 | 0.63 | 3.92 | 5.54 |
| 29 | -28.782726 | quick | -26.574955 | 26.5777 | 0.781558 | 16 | 3.58 | 0.62 | 3.92 | 5.54 |
| 30 | -29.050839 | full | -26.551598 | 26.5555 | 0.797952 | 378 | 3.45 | 14.46 | 3.92 | 5.54 |

Quick-subset validation is monitoring-only. Best checkpoint selection uses full validation over all 378 images.
