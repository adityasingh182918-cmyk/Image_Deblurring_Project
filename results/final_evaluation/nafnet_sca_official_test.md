# NAFNet-SCA Official GoPro Test Evaluation

Status: **COMPLETED**  
Evaluated: 2026-11-20   
Checkpoint: `results/training/experiments/nafnet_sca_final_20261120_run02/checkpoints/best_psnr.pth` (epoch 30, global step 12,960)  
Split: official test, all 1,111 native-resolution pairs. This evaluation ran only after training and checkpoint selection were complete.

| Metric | Result |
|---|---:|
| PSNR | **26.888419 dB** |
| RGB SSIM | **0.822841** |
| PSNRLoss | **−26.881156** |
| Total evaluation time | 459.20 s |
| Model inference time | 393.18 s |
| Mean model inference time per image | 0.3539 s |
| Throughput | 2.83 images/s |
| Device | NVIDIA GeForce RTX 4050 Laptop GPU |
| Precision | FP32 |

The evaluator used the project's clipped RGB PSNR definition and skimage-compatible RGB SSIM at `data_range=1`, preserving native dimensions. The complete machine-readable record, including peak VRAM and test sequences, is in `nafnet_sca_official_test.json`.

LPIPS was not computed. The Python `lpips` package is present, but pretrained AlexNet/VGG backbone weights are not cached locally. No weights were downloaded.

These are aggregate metrics for the GoPro held-out split and do not guarantee results for each image or blur outside the training distribution.
