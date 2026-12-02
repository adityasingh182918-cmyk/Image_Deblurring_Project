# Final NAFNet-SCA Validation Report

Quick-subset metrics (16 fixed validation images) are monitoring-only. Full validation reports use all 378 images at scheduled epochs. The official test split was not used.

## Full validation

| Epoch | Loss | PSNR (dB) | SSIM | Images |
|---:|---:|---:|---:|---:|
| 5 | -25.576011 | 25.5764 | 0.776774 | 378 |
| 10 | -25.800823 | 25.8019 | 0.781708 | 378 |

## Quick validation (16 images; not full split)

| Epoch | Loss | PSNR (dB) | SSIM | Images |
|---:|---:|---:|---:|---:|
| 1 | -25.284248 | 25.2846 | 0.752051 | 16 |
| 2 | -25.290540 | 25.2912 | 0.751775 | 16 |
| 3 | -25.393942 | 25.3953 | 0.753047 | 16 |
| 4 | -25.415819 | 25.4202 | 0.752588 | 16 |
| 5 | -25.483461 | 25.4839 | 0.755365 | 16 |
| 6 | -25.498554 | 25.5007 | 0.757642 | 16 |
| 7 | -25.567851 | 25.5710 | 0.755651 | 16 |
| 8 | -25.577219 | 25.5799 | 0.756931 | 16 |
| 9 | -25.727781 | 25.7306 | 0.760494 | 16 |
| 10 | -25.714349 | 25.7152 | 0.761663 | 16 |
