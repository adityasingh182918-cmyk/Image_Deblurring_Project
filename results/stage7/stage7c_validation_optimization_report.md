# Stage 7C Validation and Loader Optimization

Status: **GPU metric parity PASS; implementation ready for the separate final run**.

## Metric equivalence

- Tolerance: absolute error <= 1e-04.
- CPU skimage parity: max difference 9.298e-06 across 3 real 720p validation pairs.
- GPU parity: max SSIM difference 7.927e-06; max PSNR difference 3.676e-06 across 3 real 720p validation pairs.
- GPU PSNR and SSIM preserve RGB handling, range 1.0, sigma 1.5/truncate 3.5 (11x11), population covariance, channel mean, and the valid-center border crop.
- Validation uses inference_mode and accumulates metric scalars on the device with a single final CPU transfer.

## DataLoader benchmark

96 actual training pairs per setting. Fastest: workers=0, pin_memory=True, 4.91s (19.54 pairs/s).

| Workers | Pin memory | Seconds | Pairs/s |
|---:|:---:|---:|---:|
| 0 | on | 4.91 | 19.54 |
| 0 | off | 4.95 | 19.40 |
| 1 | on | 8.09 | 11.87 |
| 2 | on | 8.08 | 11.88 |
| 4 | on | 11.88 | 8.08 |

Recommendation: retain workers=0 and pinned memory. Increasing workers reduced throughput in this measured workload. The benchmark did not move tensors to CUDA.

## Final run validation policy

A fixed 16-image validation subset (4 deterministic images per validation sequence) is used for quick monitoring every epoch. The complete 378-image 1280x720 validation runs at epochs 5, 10, 15, 20, 25, and 30. Quick subset values are never labeled full validation and never select the full-validation best checkpoint.

The previous scratch experiment remains preserved at 0/30 with no completed-epoch checkpoint. Official test images were not used.
