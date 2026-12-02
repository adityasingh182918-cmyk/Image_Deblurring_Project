# Final NAFNet-SCA Training Report

Status: **RUNNING**
Completed epochs: **10/30**
Training seconds across completed epochs: **4867.2**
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

Best full-validation checkpoint epoch: **10**
PSNR: **25.8019 dB** · SSIM: **0.781708** · loss: **-25.800823**

## Artifacts

- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\gpu_utilization.png`
- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\memory_utilization.png`
- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\training_loss.png`
- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\validation_loss.png`
- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\validation_psnr.png`
- `results\training\experiments\nafnet_sca_final_20261120_run02\plots\validation_ssim.png`
- `results\stage7\final_gpu_memory_report.md`
