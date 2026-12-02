# Stage 7C Memory and Throughput Diagnosis

Snapshot taken 2026-11-20 03:11 Asia/Calcutta. This diagnosis is read-only with respect to both training processes and their configurations.

## Finding

The slowdown is primarily **RAM commit pressure from two simultaneous NAFNet-SCA training processes**, followed by Windows paging. It is not caused by a worker-heavy DataLoader or an image cache.

At the 03:05 process sample, Windows had only 68–88 MiB free out of 16 GiB. `\Memory\Pages/sec` ranged from 560 to 15,109 pages/sec, while pagefile capacity still had about 21 GiB available. Disk active time peaked at 18.1% and CPU use ranged 24–52%, so the disk itself was not saturated. RTX 4050 temperature remained 54–59°C; GPU utilization ranged from 33% to 100%, ruling out thermal throttling as the primary limit.

| Process | Purpose | Working set | Private commit | State |
|---|---|---:|---:|---|
| PID 19932 | Earlier scratch NAFNet-SCA run (`scripts/train_nafnet_sca_exp30.py`) | 3,372 MiB | 9,366 MiB | Two complete epochs are logged; epoch 2 checkpoint exists; process was still active at audit time. |
| PID 15708 | New warm-start final SCA run (`scripts/train_final_sca.py`) | 3,142 MiB | 8,120 MiB | Epoch 1, batch 70/432 at latest terminal sample; no completed checkpoint yet. |
| PIDs 22508, 11484 | Abandoned stdin-based application test processes from prior checks | ~482 MiB combined | ~2,736 MiB combined | Both had exited by the follow-up audit; neither was a training job. |

The two training processes alone held about 6.4 GiB in resident memory and 17.5 GiB of private commit, before the desktop and other applications. The newer run's throughput was 10–13 sec/batch while both trainers were active.

## DataLoader and image handling

- Active final loader: batch size 4, `num_workers=0`, `pin_memory=True`, `persistent_workers=False`, `drop_last=False`.
- Dataset `__getitem__` opens and decodes each blur/sharp pair on demand, crops paired 256×256 patches, converts to tensors, and releases the Pillow image handles. No decoded-image cache or full-dataset copy exists.
- All 1,725 pairs remain in the loader and each full epoch has 432 batches.
- CPU loader benchmark on 96 real training pairs: 0 workers + pinned memory was fastest (4.91 sec); 0 workers without pinning was 4.95 sec; 1, 2, and 4 workers were 8.09, 8.08, and 11.88 sec. More workers would add RAM pressure and reduce throughput on this machine.

## Smallest safe fix proposed

Keep batch 4, FP32, 256×256 patches, the model, optimizer, learning rate, and DataLoader worker count unchanged. Stop the obsolete scratch run only after its next latest checkpoint and epoch metrics are saved, then continue the warm-start final run as the sole trainer. That removes one roughly 3.3-GiB resident/9.1-GiB committed training process and is expected to reduce paging. No training process has been changed yet; the safe checkpoint boundary is being monitored.

## Training checkpoint correction

The earlier claim that the scratch run had stopped at 0/30 was incorrect: PID 19932 was still alive. Its metrics log records two complete epochs on all 1,725 training pairs and all 378 validation pairs. The epoch-2 metrics are training loss -27.258032, validation loss -25.321125, PSNR 25.321341 dB, SSIM 0.772019, 432 batches, and 1,725 training images. Epoch-2 `latest.pth` and `best_psnr.pth` were saved at 02:46:21. The correction is recorded separately so the original reports remain preserved.

Official test images were not used.

## Follow-up: checkpoint boundary and process state

At 03:14 Asia/Calcutta, the scratch run wrote complete epoch 3 metrics and refreshed both `checkpoints/latest.pth` and `checkpoints/best_psnr.pth`. Epoch 3 used all 1,725 training pairs and 378 validation pairs; validation PSNR was 25.4111 dB and SSIM was 0.773049. The scratch process (PID 19932) has since exited. Its epoch-3 latest checkpoint is 209,975,343 bytes and best checkpoint is 209,985,930 bytes; both timestamps are 03:14:24 or earlier. No checkpoint or log was removed.

The independent warm-start run (PID 15708) remains active; its terminal progressed from batch 70 to batch 90 during the follow-up, and the displayed rolling batch time improved from about 11.1 to 9.5 seconds. This is an early observation, not a controlled throughput guarantee. No settings or training code were changed, no additional run was launched, and no process was terminated by this follow-up. The obsolete scratch process had already stopped after its safe epoch-3 checkpoint boundary.
