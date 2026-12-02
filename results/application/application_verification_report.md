# Application Verification Report — Completed NAFNet-SCA

Snapshot: 2026-11-20 06:12 Asia/Calcutta

## Backend and inference: COMPLETED AND TESTED

- `GET /` returned HTTP 200; the expected title and NAFNet-SCA subtitle were present.
- `GET /health` returned `status: ok` and `model_available: true`.
- `GET /model-status` selected the trained NAFNet-SCA `best_psnr.pth` checkpoint at epoch 30.
- `POST /api/v1/predict/image` accepted a genuine GoPro validation blur image and returned HTTP 200.
- Actual inference used the NVIDIA GeForce RTX 4050 Laptop GPU in full-resolution mode. Processing took 1.1275 seconds for the 1280×720 validation image.
- Response headers identified NAFNet-SCA, CUDA device, PNG disposition, and 1280×720 input/output dimensions.
- Saved output `nafnet_sca_validation_sample_restored_epoch30.png` opened as PNG, preserved 1280×720 dimensions, and differed from the blurred input.
- The response/download content was captured as a standalone PNG file.
- No official test image was used.

## Frontend browser acceptance: NOT TESTED

The browser UI contains the upload, drag/drop, original/restored previews, dimensions, processing status, before/after view, reset, and download control. JavaScript syntax passed `node --check`. Visible browser interaction was not executed because both computer-use runtimes failed initialization with `failed to write kernel assets: The system cannot find the path specified (os error 3)`. The upload-to-download flow is verified through the HTTP API, not through browser clicks.

## Remaining untested paths

- Visible browser interaction and browser download click.
- Tiled inference and CUDA OOM fallback.
- Images larger or with blur types outside the GoPro training distribution.

## Run the demonstration

From the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8017
```

Open `http://127.0.0.1:8017`. The verified server is currently left running on port 8017. Do not stop the unrelated service on port 8000.
