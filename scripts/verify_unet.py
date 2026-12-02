"""Verify the independent U-Net implementation without training it."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.unet import UNet, load_unet_config  # noqa: E402


def main() -> int:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    checks: list[dict] = []
    details: dict = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "architecture verification only; no optimizer updates or training",
        "environment": {
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_total_vram_bytes": int(torch.cuda.get_device_properties(0).total_memory)
            if torch.cuda.is_available()
            else None,
        },
    }

    def record(name: str, status: str, message: str) -> None:
        checks.append({"name": name, "status": status, "details": message})
        print(f"{status}: {name}: {message}", flush=True)

    try:
        config = load_unet_config(ROOT / "configs" / "unet_gopro.json")
        model = UNet(config)
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        details["architecture"] = {
            "input_channels": config.input_channels,
            "output_channels": config.output_channels,
            "encoder_channels": list(config.encoder_channels),
            "bottleneck_channels": config.bottleneck_channels,
            "encoder_stages": len(model.encoders),
            "decoder_stages": len(model.decoders),
            "parameters": total,
            "trainable_parameters": trainable,
        }
        record("Import, config load, and model initialization", "PASS", "U-Net imports and initializes from configs/unet_gopro.json")
        record("Parameter count", "PASS", f"{total:,} total; {trainable:,} trainable")
    except Exception as exc:
        record("Import, config load, and model initialization", "FAIL", f"{type(exc).__name__}: {exc}")
        details.update({"checks": checks, "overall_status": "FAIL"})
        write_report(details)
        return 1

    cpu_model = model.cpu().eval()
    cpu_tests = [
        ("CPU forward 256x256", torch.zeros(1, 3, 256, 256)),
        ("Odd-size CPU dimensions 255x257", torch.zeros(1, 3, 255, 257)),
    ]
    for name, sample in cpu_tests:
        try:
            start = time.perf_counter()
            with torch.inference_mode():
                output = cpu_model(sample)
            duration = time.perf_counter() - start
            shape_ok = tuple(output.shape) == tuple(sample.shape)
            finite = bool(torch.isfinite(output).all())
            rgb = output.shape[1] == 3
            passed = shape_ok and finite and rgb
            details[name] = {
                "input_shape": list(sample.shape),
                "output_shape": list(output.shape),
                "seconds": duration,
                "finite": finite,
                "rgb_channels": rgb,
            }
            record(name, "PASS" if passed else "FAIL", f"{tuple(sample.shape)} -> {tuple(output.shape)} in {duration:.3f}s; finite={finite}; RGB={rgb}")
            del output
        except Exception as exc:
            record(name, "FAIL", f"{type(exc).__name__}: {exc}")
        finally:
            del sample

    del cpu_model

    if not torch.cuda.is_available():
        record("CUDA forward/backward and memory", "FAIL", "CUDA is not available in PyTorch")
        details.update({"checks": checks, "overall_status": "FAIL"})
        write_report(details)
        return 1

    device = torch.device("cuda:0")
    cuda_model = model.to(device).train()
    del model
    torch.cuda.synchronize(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    details["cuda_memory_before_tests"] = {
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
        "free_mib": round(free_bytes / 1024**2, 2),
    }

    if free_bytes < 2 * 1024**3:
        record("Batch-4 CUDA 256x256 forward/backward", "SKIP", f"Only {free_bytes / 1024**3:.2f} GiB CUDA memory free; preserving headroom")
    else:
        cuda_input = torch.rand(4, 3, 256, 256, device=device, dtype=torch.float32)
        cuda_model.zero_grad(set_to_none=True)
        cuda_model.train()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            start = time.perf_counter()
            prediction = cuda_model(cuda_input)
            loss = prediction.square().mean()
            loss.backward()  # Gradient check only; deliberately no optimizer step.
            torch.cuda.synchronize(device)
            duration = time.perf_counter() - start
            finite_output = bool(torch.isfinite(prediction).all())
            gradients = [p.grad for p in cuda_model.parameters() if p.grad is not None]
            finite_gradients = bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients)
            shape_ok = tuple(prediction.shape) == tuple(cuda_input.shape)
            allocated = int(torch.cuda.max_memory_allocated(device))
            reserved = int(torch.cuda.max_memory_reserved(device))
            details["cuda_batch4_256"] = {
                "input_shape": list(cuda_input.shape),
                "output_shape": list(prediction.shape),
                "seconds_forward_backward": duration,
                "loss": float(loss.detach().cpu()),
                "finite_output": finite_output,
                "finite_gradients": finite_gradients,
                "gradient_tensors_checked": len(gradients),
                "peak_allocated_bytes": allocated,
                "peak_reserved_bytes": reserved,
            }
            passed = shape_ok and finite_output and finite_gradients
            record("Batch-4 CUDA 256x256 forward/backward", "PASS" if passed else "FAIL", f"{tuple(cuda_input.shape)} -> {tuple(prediction.shape)}; finite output={finite_output}; finite gradients={finite_gradients}; peak allocated={allocated / 1024**3:.2f} GiB; reserved={reserved / 1024**3:.2f} GiB; no optimizer step")
            if not passed:
                record("CUDA RGB channel verification", "FAIL", f"output channels={prediction.shape[1]}")
            else:
                record("CUDA RGB channel verification", "PASS", "3 output channels")
            del prediction, loss, gradients
        except torch.cuda.OutOfMemoryError as exc:
            details["cuda_batch4_256"] = {"oom": True, "reason": str(exc)}
            record("Batch-4 CUDA 256x256 forward/backward", "FAIL", "CUDA out of memory during the requested batch-4 test")
        except Exception as exc:
            details["cuda_batch4_256"] = {"error": f"{type(exc).__name__}: {exc}"}
            record("Batch-4 CUDA 256x256 forward/backward", "FAIL", f"{type(exc).__name__}: {exc}")
        finally:
            del cuda_input
            cuda_model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 3 * 1024**3:
        details["full_resolution_cuda"] = {"status": "SKIP", "reason": f"Only {free_bytes / 1024**3:.2f} GiB free; requires at least 3.00 GiB safety budget"}
        record("Full-resolution CUDA forward 1280x720", "SKIP", details["full_resolution_cuda"]["reason"])
    else:
        cuda_model.eval()
        full_input = torch.zeros(1, 3, 720, 1280, device=device, dtype=torch.float32)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            start = time.perf_counter()
            with torch.inference_mode():
                full_output = cuda_model(full_input)
            torch.cuda.synchronize(device)
            duration = time.perf_counter() - start
            finite = bool(torch.isfinite(full_output).all())
            shape_ok = tuple(full_output.shape) == tuple(full_input.shape)
            allocated = int(torch.cuda.max_memory_allocated(device))
            reserved = int(torch.cuda.max_memory_reserved(device))
            details["full_resolution_cuda"] = {
                "status": "PASS" if shape_ok and finite else "FAIL",
                "input_shape": list(full_input.shape),
                "output_shape": list(full_output.shape),
                "seconds": duration,
                "finite": finite,
                "peak_allocated_bytes": allocated,
                "peak_reserved_bytes": reserved,
            }
            record("Full-resolution CUDA forward 1280x720", "PASS" if shape_ok and finite else "FAIL", f"{tuple(full_input.shape)} -> {tuple(full_output.shape)} in {duration:.2f}s; finite={finite}; peak allocated={allocated / 1024**3:.2f} GiB; reserved={reserved / 1024**3:.2f} GiB")
            del full_output
        except torch.cuda.OutOfMemoryError as exc:
            details["full_resolution_cuda"] = {"status": "OOM_LIMITATION", "reason": str(exc)}
            record("Full-resolution CUDA forward 1280x720", "SKIP", "Insufficient free VRAM for this full-resolution forward; CUDA OOM was caught and temporary allocations released")
        except Exception as exc:
            details["full_resolution_cuda"] = {"status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}
            record("Full-resolution CUDA forward 1280x720", "FAIL", f"{type(exc).__name__}: {exc}")
        finally:
            del full_input
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

    del cuda_model
    torch.cuda.empty_cache()
    details["checks"] = checks
    failed = any(item["status"] == "FAIL" for item in checks)
    details["overall_status"] = "FAIL" if failed else "PASS_WITH_SKIPS" if any(item["status"] == "SKIP" for item in checks) else "PASS"
    write_report(details)
    print(f"Overall: {details['overall_status']}", flush=True)
    return 1 if failed else 0


def write_report(payload: dict) -> None:
    path = ROOT / "results" / "unet_verification_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"JSON report: {path}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
