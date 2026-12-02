# AI Image Deblurring System

GoPro motion deblurring with four verified NAFNet-family architectures. The final application uses **NAFNet-SCA (Model 4)** and refuses inference until it finds a completed, compatible NAFNet-SCA training checkpoint. Baseline NAFNet or random weights are never presented as an SCA result.

## Project status

- Stages 1–6: dataset, environment, and four architectures completed in the preserved reports.
- Stage 7A/7B: benchmark and configuration reports preserved under `results/stage7/`.
- Earlier Stage 7C scratch attempt: **3 complete epochs** are recorded in its metrics log, and epoch-3 latest/best checkpoints are preserved at `results/training/experiments/nafnet_sca_scratch_30ep_20261120_run01/`. A process check found the obsolete scratch trainer still running, so it was stopped after verifying the epoch-3 latest checkpoint. Uncheckpointed epoch-4 work was discarded; saved files remain intact.
- Final NAFNet-SCA run: **COMPLETED, 30/30 epochs** in `results/training/experiments/nafnet_sca_final_20261120_run02/`. Each epoch processed 1,725 training pairs / 432 batches; global step 12,960. The official test split was not used during training.
- Latest and best checkpoints are both epoch 30 / step 12,960. Best full-validation metrics (all 378 images): PSNR **26.2289 dB**, SSIM **0.789816**, loss **−26.225735**. Quick-validation metrics remain separately labelled and did not select the best checkpoint.
- Recorded epoch durations sum to **11,025.6 seconds (3 h 3 min 45.6 sec)**. The final resumed process reported 8,992.8 seconds; epoch 1 had completed before that resume. See the training report for per-epoch durations and monitoring.
- The Stage 7 generated reports and plots were refreshed after preserving their previous versions in `results/stage7/archive/pre_final_refresh_20261120/`.
- Official GoPro test split: not used for training or checkpoint selection. After training finished, the separate final evaluator was run once on all 1,111 pairs.

## Environment

The existing Windows `.venv` is used. The verified core environment is Python 3.13.17, PyTorch 2.14.1+cu126, torchvision 0.29.1+cu126, and the NVIDIA RTX 4050 Laptop GPU. FastAPI, Uvicorn, and multipart upload support are listed in `requirements.txt`.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Training Model 4

The final run loads the trained Original NAFNet backbone from `results/training/nafnet/best_psnr.pt` using a strict key match. Its 36 SCA attention gates receive deterministic fresh initialization. Baseline optimizer and scheduler states are not reused; the SCA run has a fresh AdamW optimizer and 30-epoch cosine schedule.

The target configuration is batch 4, 256×256 paired crops, FP32, AdamW (LR 0.001, weight decay 0.001, betas 0.9/0.9), PSNRLoss, 432 batches per epoch, and 12,960 total optimizer steps. Every complete epoch includes all 1,725 training pairs.

The first 16 validation examples are a fixed, reproducible quick-monitoring subset (four from each validation sequence), still at native resolution. Quick metrics are labeled separately. Full validation uses all 378 native-resolution pairs at epochs 5, 10, 15, 20, 25, and 30; only full-validation PSNR selects `best_psnr.pth`. The official 1,111-image test split was excluded from training and model selection, then used once for the final held-out evaluation after training completed.

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/train_final_sca.py --prepare-only
python scripts/train_final_sca.py --optimized-metrics --workers 0
```

Training is complete. The command below is provided only for reference; do not launch it to repeat training. If a future continuation is needed, first inspect the completion report and explicitly create a new experiment configuration. The launcher refuses CPU fallback, a different experiment checkpoint, an unverified GPU-metric parity report, or insufficient free CUDA memory. Training logs and resource samples are stored in the experiment's `logs/` directory.

### Validation metrics

PSNR and RGB SSIM use data range 1.0, clipped prediction/target values, and the existing full-image metric conventions. GPU metric parity was checked against the project's scikit-image implementation on three 1280×720 validation pairs with maximum absolute differences below 1×10⁻⁴. Details and the loader benchmark are in `results/stage7/stage7c_validation_optimization_report.md` and `.json`.

## Run the application

After a completed SCA checkpoint exists, start the backend from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8017
```

Open [http://127.0.0.1:8017](http://127.0.0.1:8017). Port 8000 was already used by another local service during verification. Choose a JPG/JPEG/PNG (up to 30 MB), select **Deblur image**, compare the side-by-side result, and choose **Download restored PNG**. The upload is held in memory and is not written into the dataset or project.

API routes:

- `GET /` — browser application.
- `GET /health` — service health.
- `GET /model-status` — trained SCA checkpoint status.
- `POST /api/v1/predict/image` — restore an uploaded image and return PNG bytes.

The inference service loads a strict NAFNet-SCA state dict only. It tries full-resolution inference for GoPro-sized frames and falls back to overlapping blended tiles on CUDA OOM or for larger images. Output dimensions are checked before returning. Tiling changes the spatial context seen by attention gates; the response identifies the inference mode. No PSNR/SSIM is reported for user photographs without a corresponding sharp reference.

The final model is trained and the application server is currently running at [http://127.0.0.1:8017](http://127.0.0.1:8017). A genuine GoPro validation image passed through the epoch-30 best checkpoint and CUDA inference; the API returned a dimension-preserving 1280×720 PNG in 1.1275 seconds. The browser click-through itself remains unverified because the Windows computer-use runtime failed to initialize. See `results/application/application_verification_report.md` for the exact test and limitation. The application returns HTTP 503 instead of producing a placeholder if no compatible trained SCA checkpoint is available.

## Final held-out evaluation

The official test evaluation ran after training completion on all 1,111 native-resolution pairs using the epoch-30 best-validation checkpoint. Results are **26.8884 dB PSNR**, **0.822841 SSIM**, loss **−26.881156**, and mean model inference **0.354 seconds/image** on the RTX 4050. Full details are in `results/final_evaluation/nafnet_sca_official_test.md` and `.json`. The `lpips` package is installed, but its required AlexNet/VGG backbone weights are not cached locally; LPIPS was not run to avoid downloading weights. The evaluator at `scripts/evaluate_nafnet_sca_test.py` guards against test access until the 30-epoch report is complete.

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/evaluate_nafnet_sca_test.py
```

## Data and model files

- Dataset root: `GOPRO_Large/` (read-only for this project workflow).
- Sequence manifest: `data/splits/sequence_splits.json`.
- Architecture configs: `configs/nafnet_gopro_width32*.json`.
- Model implementations: `src/models/`.
- Strict SCA inference and tiled blending: `src/inference/nafnet_sca.py`.
- API and frontend: `app/main.py`, `app/index.html`, and `app/static/`.
- Training code: `src/training/` and `scripts/train_final_sca.py`.

## Known limits and honest status

The GoPro training set primarily represents motion blur. Results on defocus, shake, compression, or other camera blur can differ. Full-resolution attention can require most of the RTX 4050's 6 GB VRAM. The reported PSNR, SSIM, and loss are averages for this held-out GoPro test set; they do not guarantee restoration quality for every image or other blur types. Training progress, quick-subset validation, full-validation metrics, and test metrics remain distinct.
