# Final Project Completion Report

Snapshot: 2026-11-20 06:25 Asia/Calcutta

## A. Training

- Status: **COMPLETED — NAFNet-SCA 30/30 epochs**.
- Experiment: `results/training/experiments/nafnet_sca_final_20261120_run02/`.
- Training process exited normally (code 0); no trainer is running.
- Configuration: NAFNet-SCA width 32; batch size 4; 256×256 paired patches; FP32; AdamW (LR 0.001, weight decay 0.001, betas 0.9/0.9); PSNRLoss; 30-epoch cosine schedule.
- Dataset coverage: every epoch processed 1,725/1,725 training pairs in 432/432 batches; final step 12,960.
- Latest checkpoint: `results/training/experiments/nafnet_sca_final_20261120_run02/checkpoints/latest.pth` — epoch 30, step 12,960.
- Best checkpoint: `results/training/experiments/nafnet_sca_final_20261120_run02/checkpoints/best_psnr.pth` — epoch 30, step 12,960.
- Both checkpoints were loaded and audited. Each contains 880 model tensors, optimizer states for 880 parameters, scheduler state, and Python/NumPy/CPU/CUDA/DataLoader RNG states. The checkpoint writer uses a temporary file followed by replacement.
- Best validation PSNR: **26.228875 dB**, epoch 30. Corresponding validation SSIM: **0.789816**, validation loss: **−26.225735**, over all 378 native-resolution validation pairs.
- Highest full-validation SSIM was **0.790334 at epoch 25**. Best-checkpoint selection followed the configured full-validation PSNR criterion.
- Epoch-30 training loss: **−28.832121**. Epoch-30 quick validation (16 images): PSNR 26.1715, SSIM 0.771985, loss −26.169983; it is not full-validation data.
- Recorded epoch durations sum to **11,025.6 seconds (3 h 3 min 45.6 sec)**. The final resumed process itself reported 8,992.8 seconds; epoch 1 had completed before that resumed segment.
- Refreshed curves and training/validation/resource reports are under `results/training/experiments/nafnet_sca_final_20261120_run02/plots/` and `results/stage7/`. Previous generated Stage 7 reports and plots are preserved under `results/stage7/archive/pre_final_refresh_20261120/`.

## B. Dataset and held-out evaluation

- Training: 1,725 pairs used for each of 30 epochs.
- Validation: 378 pairs; full validation completed at epochs 5, 10, 15, 20, 25, and 30.
- Official GoPro test split: **not used for training, validation, checkpoint selection, or tuning**.
- After training and model selection were complete, the separate final evaluation ran once on all 1,111 official test pairs using the epoch-30 best checkpoint.
- Official test metrics: **26.888419 dB PSNR**, **0.822841 SSIM**, PSNRLoss **−26.881156**.
- Test inference timing: 393.18 seconds model time total; mean **0.3539 seconds/image** (2.83 images/sec). End-to-end evaluation took 459.20 seconds.
- Full metrics and hardware timing: `results/final_evaluation/nafnet_sca_official_test.json`.
- LPIPS was not run. The `lpips` package is present, but its AlexNet/VGG backbone weights are not cached locally; no weights were downloaded.

## C. Application

- Backend endpoints `GET /`, `/health`, `/model-status`, and `POST /api/v1/predict/image`: **COMPLETED AND TESTED**.
- Actual NAFNet-SCA epoch-30 checkpoint loading and RTX 4050 CUDA inference: **COMPLETED AND TESTED**.
- Genuine GoPro validation blur input: `GOPRO_Large/train/GOPR0374_11_00/blur/000001.png` (not an official test image).
- API returned HTTP 200 and a PNG at 1280×720, matching the input dimensions. Full-resolution inference took **1.1275 seconds**; output pixels differ from the input.
- Output image: `results/application/nafnet_sca_validation_sample_restored_epoch30.png`.
- The application server is running at `http://127.0.0.1:8017` and resolves the epoch-30 best checkpoint.
- Frontend controls (upload, drag/drop, previews, dimensions, progress, before/after, reset, download) are implemented; JavaScript syntax passed. **Visible browser upload-to-download acceptance remains untested** because both Windows computer-use runtimes failed initialization with a missing kernel-assets path. The API upload/PNG path passed, but no browser-click test is claimed.
- Tiled inference and CUDA-OOM fallback remain untested.

## D. Hardware and resource monitoring

- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB reported capacity.
- Training peak tensor memory: **4.25 GiB allocated / 5.90 GiB reserved**. Peak device memory use in resource samples: 5,908 MiB.
- GPU utilization: mean 69.46%, peak 100%. Peak temperature 69°C; mean power 39.42 W.
- RAM log: mean available 4.51 GiB, minimum 0.014 GiB during the earlier concurrent-trainer memory-pressure event; epoch-30 end sample had 5.63 GiB available (64% load).
- Final evaluation completed with no training process active. GPU was idle before app server restart.

## E. Verification classification

- **COMPLETED AND TESTED:** all 30 training epochs; all six full-validation milestones; checkpoint and state audit; final official-test PSNR/SSIM/loss evaluation; app root/health/model-status/API prediction; actual epoch-30 CUDA inference; 1280×720 PNG output verification; training plots and reports generated.
- **IMPLEMENTED BUT NOT TESTED:** visible browser controls and click-through; tiled inference and OOM fallback; LPIPS metric.
- **BLOCKED:** visible browser automation because the computer-use runtime failed initialization. Browser test can be performed manually at the running local URL.
- **NOT COMPLETED:** none of the 30-epoch training budget remains. The optional browser click-through and LPIPS metric are the remaining unverified items.

## F. Startup commands

The app is currently running at `http://127.0.0.1:8017`. To start it again later from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8017
```

Open the URL, choose a JPG/JPEG/PNG, click **Deblur image**, compare the original and restored previews, then select **Download restored PNG**.

## G. Remaining steps

1. If desired, manually exercise the browser upload-to-download workflow at `http://127.0.0.1:8017`; the API path and saved PNG are already verified.
2. LPIPS requires compatible pretrained AlexNet or VGG weights. It was skipped rather than downloading model weights; no other training or official-test evaluation remains.
