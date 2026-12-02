# Application Verification Report

Status date: 2026-11-20 (Asia/Calcutta)

## Completed and tested

- The FastAPI app served `/` with HTTP 200 and the expected application title.
- `GET /health` returned HTTP 200 and `model_available: true`.
- `GET /model-status` strictly selected the current epoch-1 NAFNet-SCA checkpoint: `results/training/experiments/nafnet_sca_final_20261120_run02/checkpoints/latest.pth`.
- `POST /api/v1/predict/image` accepted a blurred validation image at `GOPRO_Large/train/GOPR0374_11_00/blur/000001.png` and returned HTTP 200 with PNG output.
- The response reported `NVIDIA GeForce RTX 4050 Laptop GPU`, `full-resolution` inference, 1.3531 seconds, input 1280×720, and output 1280×720. The saved result is `results/application/nafnet_sca_validation_sample_restored.png` (917,683 bytes); Pillow verified PNG format, preserved dimensions, and pixel changes from the blurred input.
- `app/static/app.js` passed `node --check`; the backend and inference Python modules passed `py_compile`.
- The validation image was not from the official test split. No test data was accessed.

## Implemented but not tested

- Browser interaction with the visible upload area, browse button, drag/drop, side-by-side preview, reset, and download link was not tested in a browser. The computer-use runtime could not initialize (`failed to write kernel assets: The system cannot find the path specified`), so no browser acceptance test is claimed.
- Tiled inference and CUDA OOM fallback were not exercised; this sample used full-resolution inference without OOM.

## Runtime notes

- Port 8000 was already owned by a separate Automata Uvicorn service. This app was tested on `http://127.0.0.1:8017`; do not stop or modify the other service.
- The local server was started for the API inference check. Stop it before resuming training because it retains the SCA model on GPU.
- The epoch-1 result has received very little SCA-specific training; it changed the image but the visual difference from the blurred input remains subtle. No quality claim is made from this one example or quick validation subset.
