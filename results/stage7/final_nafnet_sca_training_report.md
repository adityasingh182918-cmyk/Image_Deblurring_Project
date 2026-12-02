# Final NAFNet-SCA Training Report

Status: **COMPLETED**
Completed epochs: **30/30**
Training seconds across completed epochs: **11025.6**
Official test split used: **No**

Quick validation covers 16 deterministic images; full validation covers all 378 images at scheduled milestone epochs. Quick results do not choose the best full-validation checkpoint.

| Epoch | Train loss | Quick PSNR | Quick SSIM | Full PSNR | Full SSIM | Minutes |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | -27.297632 | 25.2846 | 0.752051 | nan | nan | 34.12 |
| 2 | -27.390398 | 25.2912 | 0.751775 | nan | nan | 3.89 |
| 3 | -27.499218 | 25.3953 | 0.753047 | nan | nan | 3.78 |
| 4 | -27.599998 | 25.4202 | 0.752588 | nan | nan | 3.78 |
| 5 | -27.781473 | 25.4839 | 0.755365 | 25.5764 | 0.776774 | 10.20 |
| 6 | -27.547606 | 25.5007 | 0.757642 | nan | nan | 3.79 |
| 7 | -27.887632 | 25.5710 | 0.755651 | nan | nan | 3.78 |
| 8 | -27.910309 | 25.5799 | 0.756931 | nan | nan | 3.79 |
| 9 | -27.909641 | 25.7306 | 0.760494 | nan | nan | 3.78 |
| 10 | -27.996027 | 25.7152 | 0.761663 | 25.8019 | 0.781708 | 10.20 |
| 11 | -28.062822 | 25.7873 | 0.764603 | nan | nan | 3.86 |
| 12 | -28.109976 | 25.7263 | 0.760196 | nan | nan | 3.89 |
| 13 | -28.105339 | 25.8171 | 0.760598 | nan | nan | 4.09 |
| 14 | -28.263252 | 25.7066 | 0.759942 | nan | nan | 3.95 |
| 15 | -28.252914 | 25.9290 | 0.766458 | 25.9507 | 0.784425 | 10.43 |
| 16 | -28.318525 | 25.9142 | 0.767035 | nan | nan | 3.95 |
| 17 | -28.400513 | 25.9801 | 0.768037 | nan | nan | 3.79 |
| 18 | -28.409101 | 25.9976 | 0.767625 | nan | nan | 3.90 |
| 19 | -28.610296 | 25.9738 | 0.765675 | nan | nan | 3.81 |
| 20 | -28.537968 | 25.9937 | 0.767476 | 26.0979 | 0.787170 | 10.22 |
| 21 | -28.520164 | 26.0867 | 0.770641 | nan | nan | 3.80 |
| 22 | -28.759069 | 26.0444 | 0.771055 | nan | nan | 3.79 |
| 23 | -28.788879 | 26.1095 | 0.770606 | nan | nan | 3.80 |
| 24 | -28.836473 | 26.1143 | 0.770397 | nan | nan | 3.79 |
| 25 | -28.583914 | 26.1147 | 0.770821 | 26.2152 | 0.790334 | 10.22 |
| 26 | -28.796297 | 26.1650 | 0.770623 | nan | nan | 3.78 |
| 27 | -28.883665 | 26.1537 | 0.771865 | nan | nan | 3.79 |
| 28 | -28.849316 | 26.1796 | 0.771553 | nan | nan | 3.78 |
| 29 | -28.695284 | 26.1608 | 0.771783 | nan | nan | 3.79 |
| 30 | -28.832121 | 26.1715 | 0.771985 | 26.2289 | 0.789816 | 10.20 |

Best full-validation checkpoint epoch: **30**
PSNR: **26.2289 dB** · SSIM: **0.789816** · loss: **-26.225735**

## Artifacts

- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\gpu_utilization.png`
- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\memory_utilization.png`
- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\training_loss.png`
- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\validation_loss.png`
- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\validation_psnr.png`
- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\validation_ssim.png`
- `results\stage7\final_gpu_memory_report.md`
