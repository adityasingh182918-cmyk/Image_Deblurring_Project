# Master Execution Audit

Created UTC: 2026-11-19T21:25:07.053849+00:00

## Checkpoints

| Path | Model | Epoch / step | Best validation PSNR | Optimizer + scheduler |
|---|---|---:|---:|---|
| `results/training/nafnet/latest.pt` | NAFNet | 4 / 1,728 | 25.386 dB | present |
| `results/training/nafnet/best_psnr.pt` | NAFNet | 4 / 1,728 | 25.386 dB | present |

No trained NAFNet-SCA checkpoint is present. Both baseline checkpoints have 664 state tensors. A strict 664-key backbone load into SCA succeeds; all 36 combined attention gates (288,184 parameters) must be newly initialized and trained. No baseline optimizer/scheduler state will be reused.

## Training

The first SCA scratch attempt is stopped at 0/30 completed epochs. Its epoch-1 validation was interrupted before a checkpoint could be saved. It remains preserved with a separate interruption addendum.

A new independent final experiment is prepared at `results/training/experiments/nafnet_sca_final_20261120_run02/`. It uses baseline backbone weights, fresh attention initialization, and fresh optimizer/scheduler states. Quick validation covers 16 fixed native-resolution validation images each epoch. Full validation covers all 378 images every 5 epochs; quick metrics never stand in for full metrics.

## Verification completed

- GPU SSIM and PSNR parity on three real 1280×720 validation pairs: PASS; max absolute differences 7.93e-6 (SSIM) and 3.68e-6 (PSNR), tolerance 1e-4.
- CPU SSIM parity on three real 1280×720 validation pairs: PASS; max absolute difference 9.30e-6.
- Loader benchmark: 0 workers was fastest (96 pairs, 4.91 sec, 19.54 pairs/s); pinned-memory setting was retained for asynchronous H2D transfer.
- FastAPI/Uvicorn/multipart dependencies installed in `.venv`; application modules compile. Health and model-status function checks pass. Prediction correctly refuses without a trained SCA checkpoint.
- GPU model training and trained-SCA inference remain pending. Official test data was not used.

Git status unavailable because the project folder is not a Git repository. No original dataset files were modified.
