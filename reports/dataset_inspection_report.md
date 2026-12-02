# GoPro Dataset Inspection Report

## Project overview

Stage 1 inspection for NAFNet-SCA. Images were read only.

- Project: `C:\Users\Lenovo\Desktop\Image project`
- Dataset: `C:\Users\Lenovo\Desktop\Image project\GOPRO_Large`
- Primary pairs: `blur/` input to `sharp/` target, matched by filename stem.
- `blur_gamma/` is inspected separately and excluded from primary pairs.

## Dataset structure

Detected root structure: `GOPRO_Large/{train,test}/<sequence>/{blur,blur_gamma,sharp}/`.

## Split statistics

| Split | Sequences | Blur | Sharp | Gamma | Valid pairs | Missing pairs | Duplicate files | Corrupt images | Valid pair rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 22 | 2103 | 2103 | 2103 | 2103 | 0 | 0 | 0 | 100% |
| test | 11 | 1111 | 1111 | 1111 | 1111 | 0 | 0 | 0 | 100% |
| All | 33 | 3214 | 3214 | 3214 | 3214 | 0 | 0 | 0 | 100% |

Total images across three modalities: **9642**.

## Pairing and image properties

Matching is by case-insensitive filename stem within a sequence. Pairs require one unique file on each side, readable images, and matching dimensions. No sorted-position pairing is used.

Resolution distribution: `{"1280x720":9642}`

Format distribution: `{"png":9642}`

Channel distribution: `{"Format24bppRgb (3 channels)":9642}`

## Data quality issues

No pairing, readability, format, or dimension issues were found.
## Final dataset readiness assessment

**READY**

READY means all discovered images are readable and pairing/dimensions are consistent. Warnings indicate non-blocking data issues. NOT READY indicates a missing/empty split or no valid pairs.

## Environment

- Python: not installed in the current environment
- PyTorch: unavailable for inspection
- PyTorch CUDA availability: not verified (requires Python/PyTorch)
- NVIDIA GPU: NVIDIA GeForce RTX 4050 Laptop GPU
- NVIDIA memory: 6,141 MiB
- Image decoding: Windows GDI+ (`System.Drawing.Image`)

## Generated files

- `reports/dataset_statistics.csv`
- `reports/train_sequences.csv`
- `reports/test_sequences.csv`
- `reports/dataset_inspection.json`



