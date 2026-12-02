# Stage 2 Data Pipeline Verification

Generated: 2026-11-19T17:49:05.836176+00:00

Scope: dataset path configuration, sequence-level split, paired dataset, transforms, DataLoaders, full-resolution evaluation loading, and CUDA batch transfer. No model was implemented or trained.

## Split counts

| Split | Sequences | Paired images |
|---|---:|---:|
| Train | 18 | 1725 |
| Validation | 4 | 378 |
| Test | 11 | 1111 |

Dataset root: `C:\Users\Lenovo\Desktop\Image project\GOPRO_Large`
Patch size: `256×256`; batch size: `4`; workers: `0`.

## Verification results

| Check | Result | Details |
|---|---|---|
| Deterministic 80:20 sequence split | **PASS** | seed=42; 18 train and 4 validation sequences |
| No sequence leakage | **PASS** | train, validation, and official test sequence sets are disjoint |
| Official test preserved | **PASS** | all 11 official test sequences are retained |
| PyTorch Dataset loads | **PASS** | train=1725, validation=378, test=1111 pairs |
| Filename pair correspondence | **PASS** | every indexed blur/target pair matches by stem within its sequence |
| Counts match Stage 1 | **PASS** | train=1725, validation=378, test=1111; original train+val=2103, test=1111 |
| Training patch and paired tensor shapes | **PASS** | input=(4, 3, 256, 256), target=(4, 3, 256, 256) |
| Tensor values are finite in [0,1] | **PASS** | input range=[0.0000,0.9765], target range=[0.0000,1.0000] |
| Tensor dtype is float32 | **PASS** | input=torch.float32, target=torch.float32 |
| Paired crop and augmentation correspondence | **PASS** | identical probe images remain identical after shared crop, flips, and 90-degree rotation |
| Validation full-resolution loading | **PASS** | batch tensor shape=(4, 3, 720, 1280) |
| Test full-resolution loading | **PASS** | batch tensor shape=(4, 3, 720, 1280) |
| Validation/test transforms deterministic | **PASS** | repeated reads return identical full-resolution tensors |
| DataLoader policies | **PASS** | train shuffled only; validation/test sequential; pin_memory follows CUDA; workers=0; persistent_workers=False |
| PyTorch CUDA available | **PASS** | PyTorch CUDA runtime=12.6 |
| GPU batch transfer | **PASS** | NVIDIA GeForce RTX 4050 Laptop GPU; input and target transferred with shape (4, 3, 256, 256) |
| Sample visualizations saved | **PASS** | 5 plots in C:\Users\Lenovo\Desktop\Image project\results\stage2\visualizations |
| Split manifests saved | **PASS** | C:\Users\Lenovo\Desktop\Image project\data\splits\sequence_splits.json and C:\Users\Lenovo\Desktop\Image project\data\splits\sequence_splits.csv |

Training batch shapes: input `[4, 3, 256, 256]`, target `[4, 3, 256, 256]`.
Validation batch shapes: input `[4, 3, 720, 1280]`.
Test batch shapes: input `[4, 3, 720, 1280]`.

PyTorch CUDA: `True`; CUDA runtime: `12.6`; GPU: `NVIDIA GeForce RTX 4050 Laptop GPU`; VRAM bytes: `6438780928`.

## Overall status: PASS

## Limitations

Full-resolution validation and test batches were loaded on CPU; the tested training patch batch was transferred to CUDA. Model inference, tiled inference, and training were not part of Stage 2.

Stage 3 and model training remain out of scope.
