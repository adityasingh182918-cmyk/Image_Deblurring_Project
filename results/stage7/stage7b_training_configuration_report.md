# Stage 7B Training Configuration and Preparation

Generated: 2026-11-19T18:58:51.440436+00:00
Overall verification: **PASS (12/12)**

## Environment

- Python 3.13.17; PyTorch 2.14.1+cu126; torchvision 0.29.1+cu126.
- NVIDIA GeForce RTX 4050 Laptop GPU; CUDA runtime 12.6; approximately 6 GiB VRAM.
- Stage 7A measured FP32 batch 4 / 256×256; workers 0 and pinned memory. FP32 was faster than FP16 on the sampled real batches.

## Final shared configuration

| Setting | Value |
|---|---|
| schema_version | `1` |
| project | `"GoPro NAFNet four-model controlled experiment"` |
| seed | `42` |
| deterministic | `true` |
| dataset_root | `"GOPRO_Large"` |
| split_manifest | `"data/splits/sequence_splits.json"` |
| train_split_key | `"training_sequences"` |
| validation_split_key | `"validation_sequences"` |
| official_test_access | `false` |
| batch_size | `4` |
| patch_size | `256` |
| num_workers | `0` |
| pin_memory | `true` |
| persistent_workers | `false` |
| epochs | `20` |
| optimizer | `{"type": "AdamW", "learning_rate": 0.001, "weight_decay": 0.001, "betas": [0.9, 0.9], "eps": 1e-08}` |
| loss | `{"type": "psnr", "weight": 1.0, "reduction": "mean", "to_y": false, "mse_epsilon": 1e-08}` |
| scheduler | `{"type": "cosine_annealing_per_optimizer_step", "minimum_learning_rate": 1e-07, "warmup_steps": 0, "total_steps": "epochs * ceil(training_pairs / batch_size)", "extension_policy": "continue_from_current_lr_to_min_lr_over_new_remaining_steps", "resolved_total_steps": 8640}` |
| precision | `"fp32"` |
| validation | `{"every_epochs": 1, "batch_size": 1, "metrics": ["loss", "psnr", "ssim"], "best_checkpoint_metric": "psnr", "psnr_data_range": 1.0, "ssim_data_range": 1.0, "clip_predictions_for_metrics": true}` |
| checkpointing | `{"save_latest_every_epochs": 1, "save_best_on_validation_psnr": true, "save_rng_state": true, "resume_boundary": "epoch"}` |
| output_root | `"results/stage7/checkpoints"` |
| training_pairs | `1725` |
| validation_pairs | `378` |
| model_name | `"NAFNet"` |
| model_config | `"configs/nafnet_gopro_width32.json"` |

All four model-specific references point to the same shared training settings. Each model gets its own checkpoint/output folder.

## Official NAFNet reference comparison

The official GoPro width-32 YAML uses AdamW (lr 1e-3, weight decay 1e-3, betas 0.9/0.9), PSNRLoss, cosine annealing (`T_max=200000`), 256 crops, batch 4 per GPU, width 32, and seed 42. [Official configuration](https://github.com/megvii-research/NAFNet/blob/main/options/train/GoPro/NAFNet-width32.yml). The PSNRLoss expression follows the official implementation: `10/ln(10) * mean(log(MSE + 1e-8))`. [Official loss source](https://raw.githubusercontent.com/megvii-research/NAFNet/main/basicsr/models/losses/losses.py).

Retained: optimizer hyperparameters, loss formula, crop and batch, baseline width/config, seed and cosine policy. Adapted: one GPU, 20 epochs (8,640 steps), epoch-level cosine progression, the existing paired PNG loader, zero workers (Stage 7A found workers=2 slower and RAM constrained), pinned memory, and the held-out 378-pair validation split instead of official test data. This is not an exact reproduction of the official 200,000-iteration experiment.

## Loss and schedule

PSNRLoss is the single primary objective; Charbonnier is exposed by the loss factory for a separate experiment and is not combined. Schedule steps per epoch are `ceil(1725 / 4) = 432`; total steps are `20 × 432 = 8,640`. LR starts at 1e-3, cosine decays after each optimizer update, and reaches 1e-7 on the final update. `ExtendableCosineScheduler.extend()` continues from the current LR to the minimum across a longer remaining budget; resume rejects changed budgets unless explicit extension is requested.

## Validation and checkpoints

After every epoch, validate only on the persisted 378-pair held-out sequence subset from the training partition, with full-resolution paired images and batch size 1. Record PSNRLoss, RGB PSNR, and RGB SSIM (data range 1; predictions clipped for metrics). Do not read official test images for selection. Save `latest.pt` each epoch and `best_psnr.pt` when validation PSNR improves, plus metrics JSONL and per-step LR history. Checkpoints store model, AdamW, scheduler, epoch/global step, best PSNR, config, RNG state, and DataLoader generator state; resume is epoch-boundary.

## Per-model outputs

The setup verification created four separate empty output directories:
- `C:\Users\Lenovo\Desktop\Image project\results\stage7\checkpoints\nafnet`
- `C:\Users\Lenovo\Desktop\Image project\results\stage7\checkpoints\nafnet_sa`
- `C:\Users\Lenovo\Desktop\Image project\results\stage7\checkpoints\nafnet_ca`
- `C:\Users\Lenovo\Desktop\Image project\results\stage7\checkpoints\nafnet_sca`

## Estimated duration

Based on Stage 7A only: about 2.69–2.98 minutes per epoch before validation/optimizer/checkpoint overhead; 20 epochs about 0.90–0.99 hours before overhead. This is an estimate, not a guarantee.

## Verification results

| Check | Result | Details |
|---|---|---|
| Shared configuration loading and fairness | PASS | 4 model refs share training settings; steps/epoch=432, total=8640 |
| Separate per-model output directories | PASS | [WindowsPath('C:/Users/Lenovo/Desktop/Image project/results/stage7/checkpoints/nafnet'), WindowsPath('C:/Users/Lenovo/Desktop/Image project/results/stage7/checkpoints/nafnet_sa'), WindowsPath('C:/Users/Lenovo/Desktop/Image project/results/stage7/checkpoints/nafnet_ca'), WindowsPath('C:/Users/Lenovo/Desktop/Image project/results/stage7/checkpoints/nafnet_sca')] |
| Training and validation use stored non-test split | PASS | Train 1,725 pairs; held-out train validation 378 pairs; official test excluded |
| Model selection and CPU/CUDA compatibility | PASS | ['NAFNet:(1, 3, 32, 32) finite=True', 'NAFNet-SA:(1, 3, 32, 32) finite=True', 'NAFNet-CA:(1, 3, 32, 32) finite=True', 'NAFNet-SCA:(1, 3, 32, 32) finite=True'] |
| Configured AdamW optimizer creation | PASS | ['NAFNet:AdamW lr=0.001 wd=0.001 betas=(0.9, 0.9)', 'NAFNet-SA:AdamW lr=0.001 wd=0.001 betas=(0.9, 0.9)', 'NAFNet-CA:AdamW lr=0.001 wd=0.001 betas=(0.9, 0.9)', 'NAFNet-SCA:AdamW lr=0.001 wd=0.001 betas=(0.9, 0.9)'] |
| Official-reference PSNRLoss and configurable alternative | PASS | PSNRLoss=-4.839607; Charbonnier factory available but not selected |
| Step-based cosine schedule and continuous extension | PASS | starts=0.001, ends=1e-07, extended ending=1e-07, monotone |
| Scheduler factory uses actual full-budget optimizer step count | PASS | 8640 steps; min_lr=1e-07 |
| Validation loss, PSNR and SSIM calculations | PASS | identity PSNR=[120.00000001735356, 120.00000001735356]; SSIM=[1.0, 1.0]; perturbed SSIM=[0.9519850611686707, 0.9519877433776855]; validation={'validation_loss': -80.0, 'psnr': 120.00000001735356, 'ssim': 1.0, 'images': 2} |
| Synthetic atomic checkpoint and resume restoration | PASS | weights/AdamW/scheduler/RNG restored; epoch=3, step=3; temp file cleaned |
| Resume with explicit longer epoch budget | PASS | continued schedule total=20; current LR unchanged |
| Deterministic seed setup | PASS | Python/NumPy/PyTorch/CUDA seeds configured; deterministic cuDNN; warn-only deterministic algorithms |

## Reproducibility limitations

Seeds are set for Python, NumPy, CPU/CUDA PyTorch; cuDNN benchmark is disabled and deterministic algorithms are requested with warnings for unsupported operations. PIL decoding, worker/process scheduling, unsupported CUDA kernels, software/hardware changes can still introduce nondeterminism. Workers are configured to zero; exact resume is at epoch boundaries.

## Stage boundary

No NAFNet model was trained. Verification used synthetic tensors and a temporary tiny synthetic checkpoint only. No model checkpoints remain from verification, no dataset files/splits were altered, Stage 7A reports were preserved, and Stage 7C was not started.
