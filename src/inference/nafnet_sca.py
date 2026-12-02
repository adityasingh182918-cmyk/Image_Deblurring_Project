"""Strict checkpoint loading and memory-aware full-image NAFNet-SCA inference."""
from __future__ import annotations

import io
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.models.nafnet_sca import NAFNetSCA, load_nafnet_sca_config

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINTS = (
    ROOT / "results/training/experiments/nafnet_sca_final_20261120_run02/checkpoints/best_psnr.pth",
    ROOT / "results/training/experiments/nafnet_sca_final_20261120_run02/checkpoints/latest.pth",
)


class CheckpointUnavailable(RuntimeError):
    pass


class CheckpointIncompatible(RuntimeError):
    pass


@dataclass
class InferenceResult:
    image: Image.Image
    processing_seconds: float
    device: str
    inference_mode: str
    checkpoint: str


def _payload_model(payload: object) -> tuple[dict, dict]:
    if not isinstance(payload, dict):
        raise CheckpointIncompatible("Checkpoint root must be a mapping")
    config = payload.get("config", {})
    state = payload.get("model")
    if state is None:
        state = payload.get("state_dict")
    if not isinstance(config, dict) or config.get("model_name") != "NAFNet-SCA":
        raise CheckpointIncompatible("Checkpoint metadata does not identify a trained NAFNet-SCA model")
    if not isinstance(state, dict) or int(payload.get("epoch", 0)) < 1:
        raise CheckpointIncompatible("Checkpoint has no trained model state or completed epoch")
    return state, config


def find_trained_checkpoint(paths=DEFAULT_CHECKPOINTS) -> Path | None:
    for path in paths:
        if path.is_file():
            try:
                payload = torch.load(path, map_location="cpu", weights_only=False)
                _payload_model(payload)
                return path
            except Exception:
                continue
    return None


class SCAInferenceService:
    def __init__(self, checkpoints=DEFAULT_CHECKPOINTS, tile_size: int = 320, tile_overlap: int = 64):
        if tile_size < 64 or tile_overlap < 0 or tile_overlap >= tile_size // 2:
            raise ValueError("Invalid tiled-inference dimensions")
        self.checkpoints = tuple(Path(p) for p in checkpoints)
        self.tile_size = int(tile_size)
        self.tile_overlap = int(tile_overlap)
        self._model = None
        self._device = None
        self._checkpoint = None
        self._lock = threading.RLock()

    def status(self) -> dict:
        path = find_trained_checkpoint(self.checkpoints)
        return {"model": "NAFNet-SCA", "available": path is not None,
                "checkpoint": str(path) if path else None,
                "message": "Trained SCA checkpoint ready" if path else
                "No completed trained NAFNet-SCA checkpoint is available; random or baseline-only weights are disabled."}

    def _select(self):
        for path in self.checkpoints:
            if path.is_file():
                payload = torch.load(path, map_location="cpu", weights_only=False)
                state, config = _payload_model(payload)
                return path, state, config, int(payload["epoch"])
        raise CheckpointUnavailable("No completed trained NAFNet-SCA checkpoint is available")

    def _load(self):
        path, state, _config, epoch = self._select()
        if self._model is not None and self._checkpoint == (path, path.stat().st_mtime_ns, epoch):
            return
        model = NAFNetSCA(load_nafnet_sca_config())
        result = model.load_state_dict(state, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise CheckpointIncompatible(f"strict checkpoint load mismatch: {result}")
        device = torch.device("cpu")
        if torch.cuda.is_available():
            try:
                free_bytes, _ = torch.cuda.mem_get_info()
                if free_bytes >= 1_500_000_000:
                    device = torch.device("cuda")
            except Exception:
                device = torch.device("cpu")
        model.to(device).eval()
        self._model = model
        self._device = device
        self._checkpoint = (path, path.stat().st_mtime_ns, epoch)

    @staticmethod
    def _positions(length: int, tile: int, overlap: int) -> list[int]:
        if length <= tile:
            return [0]
        step = tile - overlap
        values = list(range(0, max(1, length - tile + 1), step))
        edge = length - tile
        if values[-1] != edge:
            values.append(edge)
        return values

    @staticmethod
    def _axis_weight(size: int, taper_left: int, taper_right: int, device) -> torch.Tensor:
        weight = torch.ones(size, dtype=torch.float32, device=device)
        if taper_left > 0:
            t = torch.arange(1, taper_left + 1, dtype=torch.float32, device=device)
            weight[:taper_left] *= torch.sin(0.5 * math.pi * t / (taper_left + 1)).square()
        if taper_right > 0:
            t = torch.arange(taper_right, 0, -1, dtype=torch.float32, device=device)
            weight[-taper_right:] *= torch.sin(0.5 * math.pi * t / (taper_right + 1)).square()
        return weight.clamp_min_(1e-4)

    def _tiled(self, tensor: torch.Tensor) -> torch.Tensor:
        _, _, h, w = tensor.shape
        ys = self._positions(h, self.tile_size, self.tile_overlap)
        xs = self._positions(w, self.tile_size, self.tile_overlap)
        accum = torch.zeros_like(tensor, dtype=torch.float32)
        weights = torch.zeros((1, 1, h, w), device=tensor.device, dtype=torch.float32)
        for yi, y in enumerate(ys):
            y2 = min(y + self.tile_size, h)
            top = max(0, ys[yi - 1] + self.tile_size - y) if yi else 0
            bottom = max(0, y + self.tile_size - ys[yi + 1]) if yi + 1 < len(ys) else 0
            wy = self._axis_weight(y2-y, top, bottom, tensor.device)
            for xi, x in enumerate(xs):
                x2 = min(x + self.tile_size, w)
                left = max(0, xs[xi - 1] + self.tile_size - x) if xi else 0
                right = max(0, x + self.tile_size - xs[xi + 1]) if xi + 1 < len(xs) else 0
                wx = self._axis_weight(x2-x, left, right, tensor.device)
                tile = tensor[:, :, y:y2, x:x2]
                restored = self._model(tile).float()
                window = (wy[:, None] * wx[None, :])[None, None]
                accum[:, :, y:y2, x:x2].add_(restored * window)
                weights[:, :, y:y2, x:x2].add_(window)
        return accum / weights.clamp_min_(1e-8)

    def restore(self, image: Image.Image) -> InferenceResult:
        rgb = image.convert("RGB")
        array = np.asarray(rgb, dtype=np.uint8).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(torch.float32).div_(255.0)
        started = time.perf_counter()
        with self._lock:
            self._load()
            tensor = tensor.to(self._device)
            h, w = tensor.shape[-2:]
            mode = "full-resolution"
            with torch.inference_mode():
                # Try the original full frame for common GoPro-sized photos.
                try_full = h * w <= 1280 * 720
                if try_full:
                    try:
                        output = self._model(tensor).float()
                    except torch.cuda.OutOfMemoryError:
                        if self._device.type != "cuda":
                            raise
                        torch.cuda.empty_cache()
                        output = self._tiled(tensor)
                        mode = "overlapping-tiled-after-full-frame-OOM"
                else:
                    output = self._tiled(tensor)
                    mode = f"overlapping-tiled-{self.tile_size}-overlap-{self.tile_overlap}"
                output.clamp_(0.0, 1.0)
                output = output.squeeze(0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy()
                if self._device.type == "cuda":
                    torch.cuda.synchronize(self._device)
            restored = Image.fromarray(output, mode="RGB")
            checkpoint_path = str(self._checkpoint[0])
            device_name = torch.cuda.get_device_name(0) if self._device.type == "cuda" else "CPU"
        return InferenceResult(restored, time.perf_counter() - started, device_name, mode, checkpoint_path)
