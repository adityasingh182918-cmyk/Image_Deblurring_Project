"""FastAPI web application for genuine, trained NAFNet-SCA image restoration."""
from __future__ import annotations

import io
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.inference.nafnet_sca import (CheckpointIncompatible, CheckpointUnavailable,
                                      SCAInferenceService)

ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG"}
service = SCAInferenceService()
app = FastAPI(title="AI Image Deblurring System", version="1.0.0")
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "app" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "service": "nafnet-sca-image-deblurring", "model_available": service.status()["available"]}


@app.get("/model-status")
def model_status():
    return service.status()


@app.post("/api/v1/predict/image")
def predict_image(file: UploadFile = File(...)):
    name = Path(file.filename or "upload").name
    try:
        content = file.file.read(MAX_UPLOAD_BYTES + 1)
        if not content:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds the 30 MB upload limit.")
        try:
            with Image.open(io.BytesIO(content)) as im:
                if im.format not in ALLOWED_FORMATS:
                    raise HTTPException(status_code=415, detail="Upload a JPG, JPEG, or PNG image.")
                im.load()
                image = im.convert("RGB")
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid supported image.") from exc
        original_size = image.size
        try:
            result = service.restore(image)
        except CheckpointUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except CheckpointIncompatible as exc:
            raise HTTPException(status_code=503, detail=f"The available checkpoint is incompatible: {exc}") from exc
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise HTTPException(status_code=507, detail="GPU memory was insufficient; retry with a smaller image.") from exc
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
        if result.image.size != original_size:
            raise HTTPException(status_code=500, detail="Inference changed the image dimensions; output was rejected.")
        output = io.BytesIO()
        result.image.save(output, format="PNG")
        safe_stem = Path(name).stem[:80] or "image"
        headers = {
            "Content-Disposition": f'attachment; filename="{safe_stem}_deblurred.png"',
            "X-Processing-Time-Seconds": f"{result.processing_seconds:.4f}",
            "X-Model-Name": "NAFNet-SCA",
            "X-Device-Used": result.device,
            "X-Inference-Mode": result.inference_mode,
            "X-Input-Width": str(original_size[0]), "X-Input-Height": str(original_size[1]),
            "X-Output-Width": str(result.image.width), "X-Output-Height": str(result.image.height),
        }
        return Response(output.getvalue(), media_type="image/png", headers=headers)
    finally:
        file.file.close()
