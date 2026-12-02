# Stage 7A GPU Training Benchmark

Generated UTC: 2026-11-19T18:36:09.091714+00:00
Status: **PASS**

## Environment

- **python:** `3.13.17 (tags/v3.13.17:64e080d, Oct 21 2026, 14:08:53) [MSC v.1944 64 bit (AMD64)]`
- **pytorch:** `2.14.1+cu126`
- **torchvision:** `0.29.1+cu126`
- **cuda_runtime:** `12.6`
- **cuda_available:** `True`
- **cpu_memory_start:** `{'total_bytes': 16873545728, 'available_bytes': 4094124032, 'used_bytes': 12779421696, 'load_percent': 75}`
- **gpu_start:** `{'name': 'NVIDIA GeForce RTX 4050 Laptop GPU', 'memory_total_mib': 6141.0, 'memory_used_mib': 0.0, 'utilization_percent': 0.0, 'temperature_c': 49.0, 'power_w': 1.29}`
- **gpu_name:** `NVIDIA GeForce RTX 4050 Laptop GPU`
- **gpu_vram_bytes:** `6438780928`
- **gpu_vram_mib:** `6140.5`
- **device_capability:** `(8, 9)`
- **torch_cuda_supported:** `True`
- **gpu_telemetry_during_synthetic_matrix:** `{'utilization_percent': {'min': 0.0, 'max': 80.0, 'mean': 31.88888888888889}, 'memory_used_mib': {'min': 0.0, 'max': 4823.0, 'mean': 1503.6944444444443}, 'temperature_c': {'min': 50.0, 'max': 61.0, 'mean': 57.69444444444444}, 'power_w': {'min': 1.5, 'max': 60.22, 'mean': 28.102777777777778}}`
- **cpu_memory_end:** `{'total_bytes': 16873545728, 'available_bytes': 1765244928, 'used_bytes': 15108300800, 'load_percent': 89}`
- **gpu_end:** `{'name': 'NVIDIA GeForce RTX 4050 Laptop GPU', 'memory_total_mib': 6141.0, 'memory_used_mib': 175.0, 'utilization_percent': 3.0, 'temperature_c': 62.0, 'power_w': 17.74}`

## Pipeline and split inspection

- Dataset class: `src.data.GoProDeblurDataset + PairedImageTransform + torch DataLoader`
- Training split: 18 sequences / 1725 paired samples.
- Validation: 4 sequences / 378 pairs; not used for tuning.
- Official test data accessed: **No**.
- All architectures use the same paired loader, crop transform, temporary L1 loss, and no optimizer step.
- Requirements file: `requirements.txt`; all four corresponding model configs and implementations were inspected. Existing split, requirements, and model architecture files were not changed.

## FP32 batch and patch matrix (synthetic CUDA tensors)

| Model | Batch | Patch | Status | Forward ms | Backward ms | Peak allocated | Peak reserved | Detail |
|---|---:|---:|---|---:|---:|---:|---:|---|
| NAFNet | 1 | 256 | PASS | 38.472000014735386 | 61.259099980816245 | 1034051584 | 1111490560 |  |
| NAFNet | 2 | 256 | PASS | 45.87780000292696 | 78.29490001313388 | 1999636480 | 2229272576 |  |
| NAFNet | 4 | 256 | PASS | 74.45200000074692 | 154.71179998712614 | 3931856896 | 4225761280 |  |
| NAFNet | 1 | 384 | PASS | 41.896300012012944 | 79.27459999336861 | 2250322944 | 2510290944 |  |
| NAFNet | 2 | 384 | PASS | 83.88049999484792 | 179.4860000081826 | 4415269888 | 4951375872 |  |
| NAFNet | 4 | 384 | SKIPPED | — | — | — | — | conservative linear activation estimate 8421 MiB exceeds 72% VRAM safety budget |
| NAFNet-SA | 1 | 256 | PASS | 37.77769999578595 | 62.263700005132705 | 1093144064 | 1174405120 |  |
| NAFNet-SA | 2 | 256 | PASS | 46.00929998559877 | 97.98479999881238 | 2116767744 | 2315255808 |  |
| NAFNet-SA | 4 | 256 | PASS | 80.22050000727177 | 177.65100000542589 | 4166076416 | 4471128064 |  |
| NAFNet-SA | 1 | 384 | PASS | 48.91919999499805 | 98.25310000451282 | 2383663616 | 2650800128 |  |
| NAFNet-SA | 2 | 384 | SKIPPED | — | — | — | — | conservative linear activation estimate 4546 MiB exceeds 72% VRAM safety budget |
| NAFNet-SA | 4 | 384 | SKIPPED | — | — | — | — | conservative linear activation estimate 9093 MiB exceeds 72% VRAM safety budget |
| NAFNet-CA | 1 | 256 | PASS | 37.321299983887 | 61.85889997868799 | 1108160000 | 1180696576 |  |
| NAFNet-CA | 2 | 256 | PASS | 42.86560000036843 | 85.20950001548044 | 2125209088 | 2348810240 |  |
| NAFNet-CA | 4 | 256 | PASS | 76.68910000938922 | 164.82999999425374 | 4162027008 | 4424990720 |  |
| NAFNet-CA | 1 | 384 | PASS | 49.41839998355135 | 89.29619999253191 | 2388741632 | 2636120064 |  |
| NAFNet-CA | 2 | 384 | SKIPPED | — | — | — | — | conservative linear activation estimate 4556 MiB exceeds 72% VRAM safety budget |
| NAFNet-CA | 4 | 384 | SKIPPED | — | — | — | — | conservative linear activation estimate 9112 MiB exceeds 72% VRAM safety budget |
| NAFNet-SCA | 1 | 256 | PASS | 40.26400001021102 | 72.54039999679662 | 1171721728 | 1247805440 |  |
| NAFNet-SCA | 2 | 256 | PASS | 47.766300005605444 | 110.51580001367256 | 2251771392 | 2436890624 |  |
| NAFNet-SCA | 4 | 256 | PASS | 95.40879999985918 | 184.8339999851305 | 4416163328 | 4703911936 |  |
| NAFNet-SCA | 1 | 384 | PASS | 51.16579998866655 | 119.3005999957677 | 2533610496 | 2797600768 |  |
| NAFNet-SCA | 2 | 384 | SKIPPED | — | — | — | — | conservative linear activation estimate 4832 MiB exceeds 72% VRAM safety budget |
| NAFNet-SCA | 4 | 384 | SKIPPED | — | — | — | — | conservative linear activation estimate 9665 MiB exceeds 72% VRAM safety budget |
| NAFNet | 1 | 512 | SKIPPED | — | — | — | — | predicted peak exceeds 60% VRAM safety threshold; larger patch optional |
| NAFNet-SA | 1 | 512 | SKIPPED | — | — | — | — | predicted peak exceeds 60% VRAM safety threshold; larger patch optional |
| NAFNet-CA | 1 | 512 | SKIPPED | — | — | — | — | predicted peak exceeds 60% VRAM safety threshold; larger patch optional |
| NAFNet-SCA | 1 | 512 | SKIPPED | — | — | — | — | predicted peak exceeds 60% VRAM safety threshold; larger patch optional |

## Precision and layout

| Model | Precision | Step ms | Peak allocated | Finite |
|---|---|---:|---:|---|
| NAFNet | FP32 | 83.99089999147691 | 1051090944 | True |
| NAFNet | FP16 autocast + GradScaler | 136.65970001602545 | 697614848 | True |
| NAFNet-SA | FP32 | 100.77720001572743 | 1110183424 | True |
| NAFNet-SA | FP16 autocast + GradScaler | 117.00150000979193 | 750956544 | True |
| NAFNet-CA | FP32 | 94.60979999857955 | 1108160000 | True |
| NAFNet-CA | FP16 autocast + GradScaler | 117.2153000079561 | 751319552 | True |
| NAFNet-SCA | FP32 | 110.12460000347346 | 1171721728 | True |
| NAFNet-SCA | FP16 autocast + GradScaler | 147.63009999296628 | 806112256 | True |
| NAFNet | Channels-last FP32 | 144.76500000455417 | 1057367040 | True |
| NAFNet-SA | Channels-last FP32 | 102.37559999222867 | 1120928768 | True |
| NAFNet-CA | Channels-last FP32 | 113.896199996816 | 1118905344 | True |
| NAFNet-SCA | Channels-last FP32 | 125.9493000106886 | 1182467072 | True |

## Real GoPro training-batch probes

| Model | Batch | Precision | Status | Step ms | Forward ms | Backward ms | Peak allocated | Peak reserved | Source |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| NAFNet | 1 | FP32 | PASS | 79.05460000620224 | 30.790199991315603 | 48.26440001488663 | 1051877376 | 1130364928 | GOPR0372_07_00/000047 |
| NAFNet | 1 | FP16 autocast + GradScaler | PASS | 95.62710000318475 | 41.32350001600571 | 55.187699996167794 | 698401280 | 1161822208 |  |
| NAFNet-SA | 1 | FP32 | PASS | 94.09529998083599 | 34.85749999526888 | 59.23779998556711 | 1110969856 | 1195376640 | GOPR0372_07_00/000047 |
| NAFNet-SA | 1 | FP16 autocast + GradScaler | PASS | 114.46730000898242 | 44.981000013649464 | 70.30719998874702 | 751742976 | 1224736768 |  |
| NAFNet-CA | 1 | FP32 | PASS | 98.23360000154935 | 37.25799999665469 | 61.115499993320554 | 1108946432 | 1180696576 | GOPR0372_07_00/000047 |
| NAFNet-CA | 1 | FP16 autocast + GradScaler | PASS | 118.0533999868203 | 48.00660000182688 | 70.04679998499341 | 752105984 | 1212153856 |  |
| NAFNet-SCA | 1 | FP32 | PASS | 109.44810000364669 | 40.09059999953024 | 69.35750000411645 | 1172508160 | 1247805440 | GOPR0372_07_00/000047 |
| NAFNet-SCA | 1 | FP16 autocast + GradScaler | PASS | 141.50729999528266 | 54.864600009750575 | 86.64269998553209 | 806898688 | 1279262720 |  |
| NAFNet | 4 | FP32 | PASS | 228.5498999990523 | 73.22369999019429 | 155.4020999756176 | 3949552640 | 4246732800 | GOPR0372_07_00/000047, GOPR0372_07_00/000048, GOPR0372_07_00/000049, GOPR0372_07_00/000050 |
| NAFNet-SA | 4 | FP32 | PASS | 253.12759997905232 | 78.3614999963902 | 174.76609998266213 | 4183903232 | 4492099584 | GOPR0372_07_00/000047, GOPR0372_07_00/000048, GOPR0372_07_00/000049, GOPR0372_07_00/000050 |
| NAFNet-CA | 4 | FP32 | PASS | 242.6604999927804 | 77.54389999900013 | 165.17029999522492 | 4162945536 | 4424990720 | GOPR0372_07_00/000047, GOPR0372_07_00/000048, GOPR0372_07_00/000049, GOPR0372_07_00/000050 |
| NAFNet-SCA | 4 | FP32 | PASS | 269.48279998032376 | 85.10239998577163 | 184.4586000079289 | 4417081856 | 4703911936 | GOPR0372_07_00/000047, GOPR0372_07_00/000048, GOPR0372_07_00/000049, GOPR0372_07_00/000050 |

## DataLoader throughput

| Workers | Pin memory | Samples | Samples/s | Seconds |
|---:|---|---:|---:|---:|
| 0 | False | 32 | 27.36317812382375 | 1.1694547999941278 |
| 0 | True | 32 | 27.584898991505362 | 1.160055000014836 |
| 2 | False | 32 | 5.922369762226213 | 5.403242500004126 |
| 2 | True | 32 | 5.777197851417134 | 5.539017500006594 |

## Epoch duration estimates

Estimates only, using the measured train-pair count, actual batch-4 FP32 training-crop step at 256×256, and measured input throughput. No full epoch was run; optimizer, validation, and checkpoint overhead are excluded.

| Model | min/epoch est. | 20 epochs | 30 epochs | 50 epochs |
|---|---:|---:|---:|---:|
| NAFNet | 2.69 | 0.90 h | 1.34 h | 2.24 h |
| NAFNet-SA | 2.86 | 0.95 h | 1.43 h | 2.39 h |
| NAFNet-CA | 2.79 | 0.93 h | 1.39 h | 2.32 h |
| NAFNet-SCA | 2.98 | 0.99 h | 1.49 h | 2.49 h |

## Optimization probes

```json
{
  "channels_last": [
    {
      "model": "NAFNet",
      "forward_ms": 46.11310001928359,
      "backward_ms": 98.65189998527057,
      "step_ms": 144.76500000455417,
      "peak_allocated_bytes": 1057367040,
      "peak_reserved_bytes": 1128267776,
      "finite": true,
      "loss": 0.41369566321372986,
      "timing_method": "1 warm-up + median of 2 forward/backward measurements"
    },
    {
      "model": "NAFNet-SA",
      "forward_ms": 37.91859999182634,
      "backward_ms": 65.62099998700432,
      "step_ms": 102.37559999222867,
      "peak_allocated_bytes": 1120928768,
      "peak_reserved_bytes": 1191182336,
      "finite": true,
      "loss": 0.35164546966552734,
      "timing_method": "1 warm-up + median of 2 forward/backward measurements"
    },
    {
      "model": "NAFNet-CA",
      "forward_ms": 42.542200011666864,
      "backward_ms": 71.35399998514913,
      "step_ms": 113.896199996816,
      "peak_allocated_bytes": 1118905344,
      "peak_reserved_bytes": 1184890880,
      "finite": true,
      "loss": 0.33774685859680176,
      "timing_method": "1 warm-up + median of 2 forward/backward measurements"
    },
    {
      "model": "NAFNet-SCA",
      "forward_ms": 44.795599998906255,
      "backward_ms": 81.15370001178235,
      "step_ms": 125.9493000106886,
      "peak_allocated_bytes": 1182467072,
      "peak_reserved_bytes": 1245708288,
      "finite": true,
      "loss": 0.33386170864105225,
      "timing_method": "1 warm-up + median of 2 forward/backward measurements"
    }
  ],
  "gradient_accumulation": {
    "method": "two real batch-1 microsteps, loss divided by 2; no optimizer update",
    "effective_batch": 2,
    "two_microsteps_ms": 224.69920001458377,
    "finite_gradients": true
  },
  "gradient_checkpointing": {
    "status": "NOT_TESTED",
    "reason": "No configuration required checkpointing under measured stable configurations; avoid invasive model changes."
  }
}
```

## OOM and skipped configurations

- CUDA OOMs observed: **0**.
- Configurations skipped before execution: **11**, where conservative estimated memory exceeded the VRAM safety threshold; details are in the batch/patch matrix.

## Recommendation for Stage 7B

- Patch size: 256×256.
- Batch size: 4 as the conservative shared starting point.
- Precision: FP32 shared conservative default; AMP did not show a consistent speed advantage across all four models.
- DataLoader: {'workers': 0, 'pin_memory': True, 'basis': 'highest measured throughput over first 32 actual training-set crops; small benchmark, validate sustained run stability'}.
- No configuration is endorsed as quality-optimal; this stage measures systems behavior only.

## Limitations and safety

- No full epochs, optimizer steps, or model checkpoint files were created.
- DataLoader throughput is a short sample; actual epoch time varies with augmentation, thermals, GPU clocks, and validation/checkpoint overhead.
- GPU utilization/temperature/power are sampled snapshots; unavailable values appear as null.
- Gradient checkpointing was not added or tested because the wrapper architectures must remain unchanged and tested settings had sufficient measured headroom.
- Synthetic patch/batch matrix is a throughput/memory probe, not a restoration-quality comparison.

