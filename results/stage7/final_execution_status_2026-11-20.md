# Final Execution Status — 2026-11-20

## Training process check

- Warm-start NAFNet-SCA trainer: PID **15708**, command `python -u scripts/train_final_sca.py --optimized-metrics --workers 0 --stop-after-epoch 1`.
- Its live terminal was at **epoch 1/30, batch 144/432** during the 03:23 local check. No epoch was complete yet, and no run02 checkpoint was present at that observation.
- Experiment: `results/training/experiments/nafnet_sca_final_20261120_run02/`.
- The process has an explicit checkpoint-safe pause-after-epoch-1 flag. It must be allowed to save and exit; do not start a continuation process before it exits.
- Older scratch trainer: PID **19932**, command `python scripts/train_nafnet_sca_exp30.py`. It was also running at the elevated Windows process query, contrary to the earlier process snapshot. Its metrics log confirms **3 completed epochs**, and epoch-3 latest/best checkpoint files exist at `results/training/experiments/nafnet_sca_scratch_30ep_20261120_run01/checkpoints/`.
- RAM: approximately **24.7 MiB free** out of 15.71 GiB at the elevated query.
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, **100% utilization**, 5,908/6,141 MiB VRAM, 53°C, 21.41 W in the adjacent sample.
- Both known training runs were left untouched by this check. No new trainer or inference process was launched. No configuration or checkpoint was modified.

## Application readiness

The FastAPI backend and static UI are implemented. They strictly reject baseline-only or random weights, preserve image dimensions, return PNG bytes, and expose processing/device/dimension headers. The configured inference service currently looks only in the final warm-start run directory. Since run02 had not yet saved a completed checkpoint at the observed batch, real SCA inference and the browser acceptance test remain pending. Do not run heavy inference while memory is critically low or training is active.

## What must happen next

1. Keep the warm-start trainer running until it exits after epoch 1 and writes a valid checkpoint, metrics, and training report.
2. Recheck both training PIDs and available memory. The older scratch run must be handled only as a positively identified process and with its saved epoch-3 checkpoint preserved.
3. Once there is a safe checkpoint and no competing trainer, resume the same run02 experiment without `--stop-after-epoch 1` only if required and resource-safe.
4. After training yields an available checkpoint and GPU/RAM are not occupied, test actual inference and the browser UI using a validation image, then record the exact status.

Official GoPro test images were not used in this check.

## Follow-up after stopping the obsolete run

An elevated query confirmed PID 19932 was still executing the scratch script and PID 15708 was the warm-start trainer. The scratch process had not updated its epoch-3 metrics or latest checkpoint since 03:14:24. Its current epoch-4 work was uncheckpointed. To protect the warm-start process from the severe memory pressure, only scratch PID 19932 was stopped, after verifying its epoch-3 latest checkpoint existed and had a plausible size. Its small wrapper PID 2692 also exited; the epoch-3 latest file remained unchanged at 209,975,343 bytes. The active warm-start PID 15708 remained running with the exact same command line. This discards uncheckpointed epoch-4 scratch work; all checkpointed scratch progress through epoch 3 remains intact.

After the scratch process exited, available RAM rose from about 58 MiB to **4,913 MiB** and GPU memory use fell from 5,908 MiB to **3,247 MiB**. The warm-start terminal then advanced from batch 172 to batch 183; its rolling batch estimate fell to about **2.8 sec/batch** in the latest short sample. This is an immediate observation, not a long-run timing guarantee. GPU temperature was 54°C. No inference or other training process was started.

## Application test and training resume

- Epoch 1 of the final warm-start run completed all **1,725/1,725 pairs and 432/432 batches**, with average training loss **-27.297632**. Its quick 16-image validation (not full validation) had loss **-25.284248**, PSNR **25.284584 dB**, and SSIM **0.752051**. Epoch duration was **34.12 minutes**, including the severe paging period before the scratch trainer stopped. The run saved its epoch-1 checkpoint with model, AdamW, scheduler, and Python/NumPy/CPU/CUDA/DataLoader RNG state.
- The API served the app and performed genuine full-resolution CUDA inference on validation image `GOPRO_Large/train/GOPR0374_11_00/blur/000001.png`: HTTP 200, RTX 4050, **1.3531 seconds**, 1280×720 input and output, valid PNG. The result is `results/application/nafnet_sca_validation_sample_restored.png`. The computer-use browser runtime could not initialize, so visible browser interaction remains untested; see `results/application/application_verification_report.md`.
- The temporary app server was stopped to free its GPU model allocation. The same experiment resumed from epoch 1 with `scripts/train_final_sca.py --optimized-metrics --workers 0`; it is now on **epoch 2/30**. The old scratch process remains stopped at epoch 3; its uncheckpointed epoch-4 work was discarded and its saved checkpoint remains intact.
