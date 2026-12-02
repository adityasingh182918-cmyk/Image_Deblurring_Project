# Stage 7C Actual Training Report

Status: **STOPPED**
Started UTC: 2026-11-19T19:30:12.940319+00:00
Finished UTC: 2026-11-19T19:30:17.689148+00:00

## Run summary

- Models requested: NAFNet, NAFNet-SA, NAFNet-CA, NAFNet-SCA
- Official test data used: **No**
- CUDA: `NVIDIA GeForce RTX 4050 Laptop GPU`; runtime `12.6`
- Total elapsed: 0.00 hours

## Results

| Model | Status | Epochs completed | Best epoch | Best val PSNR | Best val SSIM | Best val loss | Total hours | Peak allocated | Peak reserved |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NAFNet | FAILED | 2 | — | — | — | — | 0.00 | — | — |
| NAFNet-SA | NOT_STARTED | 0 | — | — | — | — | 0.00 | — | — |
| NAFNet-CA | NOT_STARTED | 0 | — | — | — | — | 0.00 | — | — |
| NAFNet-SCA | NOT_STARTED | 0 | — | — | — | — | 0.00 | — | — |

## Epoch metrics and artifacts

### NAFNet

- Output: `C:\Users\Lenovo\Desktop\Image project\results\training\nafnet`
- Epoch log: `C:\Users\Lenovo\Desktop\Image project\results\training\nafnet\metrics.jsonl`
- Best checkpoint: `C:\Users\Lenovo\Desktop\Image project\results\training\nafnet\best_psnr.pt`
- Latest checkpoint: `C:\Users\Lenovo\Desktop\Image project\results\training\nafnet\latest.pt`
- Training curve: `—`
- Validation examples: 0

  - Epoch 1: train loss -26.682829, val loss -24.991728, PSNR 24.9932 dB, SSIM 0.762892, LR 0.000994, 7.78 min.
  - Epoch 2: train loss -27.141510, val loss -25.173539, PSNR 25.1769 dB, SSIM 0.767563, LR 0.000976, 7.38 min.
### NAFNet-SA

- Output: `—`
- Epoch log: `—`
- Best checkpoint: `—`
- Latest checkpoint: `—`
- Training curve: `—`
- Validation examples: 0

### NAFNet-CA

- Output: `—`
- Epoch log: `—`
- Best checkpoint: `—`
- Latest checkpoint: `—`
- Training curve: `—`
- Validation examples: 0

### NAFNet-SCA

- Output: `—`
- Epoch log: `—`
- Best checkpoint: `—`
- Latest checkpoint: `—`
- Training curve: `—`
- Validation examples: 0


## Hardware monitoring

```json
{
  "utilization_percent": {
    "min": 95.0,
    "max": 95.0,
    "mean": 95.0
  },
  "memory_used_mib": {
    "min": 5639.0,
    "max": 5639.0,
    "mean": 5639.0
  },
  "temperature_c": {
    "min": 61.0,
    "max": 61.0,
    "mean": 61.0
  },
  "power_w": {
    "min": 39.68,
    "max": 39.68,
    "mean": 39.68
  }
}
```

## Errors / interruptions

- {"model": "NAFNet", "type": "TypeError", "message": "TypeError('RNG state must be a torch.ByteTensor')", "traceback": "Traceback (most recent call last):\n  File \"C:\\Users\\Lenovo\\Desktop\\Image project\\scripts\\train_stage7c.py\", line 194, in main\n    train_configured_model(runtime_cfg,train_loader,val_loader,\n    ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n        resume_from=latest if completed else None,extend_schedule=False,device=device)\n        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\Lenovo\\Desktop\\Image project\\src\\training\\engine.py\", line 50, in train_configured_model\n    state=load_checkpoint(resume_from,model,optimizer,scheduler,device=device,\n        loader_generator=getattr(train_loader,\"generator\",None),expected_total_steps=config.total_steps,\n        allow_schedule_extension=extend_schedule)\n  File \"C:\\Users\\Lenovo\\Desktop\\Image project\\src\\training\\checkpoint.py\", line 49, in load_checkpoint\n    restore_rng_state(payload[\"rng_state\"],loader_generator)\n    ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\Lenovo\\Desktop\\Image project\\src\\training\\checkpoint.py\", line 20, in restore_rng_state\n    random.setstate(state[\"python\"]); np.random.set_state(state[\"numpy\"]); torch.set_rng_state(state[\"torch_cpu\"])\n                                                                           ~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\Lenovo\\Desktop\\Image project\\.venv\\Lib\\site-packages\\torch\\random.py\", line 36, in set_rng_state\n    default_generator.set_state(new_state)\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^\nTypeError: RNG state must be a torch.ByteTensor\n", "resume_checkpoint": "C:\\Users\\Lenovo\\Desktop\\Image project\\results\\training\\nafnet\\latest.pt"}

## Quality review and training extension

Incomplete four-model results; compare only after all initial runs complete.

No extension recommendation until all four initial runs finish and validation curves are reviewed.

Test split status: **untouched; final test-set evaluation has not been performed.**
