# Stage 7C Safe Stop Report

Generated UTC: 2026-11-19T19:44:10.865347+00:00
Status: **Stopped at user request**

Waited until NAFNet epoch 4 validation and checkpoint writes completed, then interrupted during epoch 5 training; no validation pass was interrupted.

## Completed runs

| Model | Status | Completed epochs | Latest checkpoint | Best checkpoint |
|---|---|---:|---|---|
| NAFNet | Stopped | 4/20 | `C:\Users\Lenovo\Desktop\Image project\results\training\nafnet\latest.pt` (epoch 4, step 1728) | `C:\Users\Lenovo\Desktop\Image project\results\training\nafnet\best_psnr.pt` (epoch 4) |
| nafnet_sa | Not started | 0/20 | None | None |
| nafnet_ca | Not started | 0/20 | None | None |
| nafnet_sca | Not started | 0/20 | None | None |

## NAFNet completed epoch metrics

| Epoch | Train PSNRLoss | Validation loss | PSNR (dB) | SSIM | LR | Duration (min) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | -26.682829 | -24.991728 | 24.9932 | 0.762892 | 0.0009938448 | 7.78 |
| 2 | -27.141510 | -25.173539 | 25.1769 | 0.767563 | 0.0009755307 | 7.38 |
| 3 | -27.374361 | -25.303107 | 25.3043 | 0.770581 | 0.0009455087 | 7.44 |
| 4 | -27.358002 | -25.384885 | 25.3860 | 0.770827 | 0.000904518 | 8.83 |

Best validation result: epoch 4, PSNR 25.3860 dB, SSIM 0.770827, loss -25.384885.
Completed-epoch duration sum: 31.45 minutes. Peak allocated VRAM: 4075415552 bytes; peak reserved: 5807013888 bytes.

## Stop and recovery state

Epoch 5 had 150/432 batches observed when interrupted. Those partial updates were not saved; the authoritative resume point is the epoch-4 checkpoint at global step 1,728. The process is stopped and no validation pass was interrupted.

A resume issue was recorded: `load_checkpoint(..., map_location=device)` remaps the saved CPU RNG tensor to CUDA, and `torch.set_rng_state` then raises `RNG state must be a torch.ByteTensor`. This was not changed as part of this stop request. Fix and verify the resume loader before continuing.

## Data and configuration safeguards

- Official GoPro test data was not used; validation used the held-out 378-pair train-partition split.
- Training configuration was not modified.
- No NAFNet-SA, NAFNet-CA, or NAFNet-SCA training began.
- Original aggregate Stage 7C report files were preserved; this supplemental report is cross-checked against the actual epoch log and both checkpoints.
