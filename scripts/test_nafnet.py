"""Architecture-only tests for the original width-32 GoPro NAFNet."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import NAFNet, load_model_config

EXPECTED = {
    "input_channels": 3,
    "output_channels": 3,
    "width": 32,
    "encoder_blocks": (1, 1, 1, 28),
    "middle_blocks": 1,
    "decoder_blocks": (1, 1, 1, 1),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-full-resolution-cpu", action="store_true", help="Skip the synthetic 1280x720 CPU forward")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(2026)
    checks: list[dict] = []
    details: dict = {
        "environment": {
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_vram_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        }
    }

    def record(name: str, passed: bool, message: str) -> None:
        entry = {"name": name, "passed": bool(passed), "details": message}
        checks.append(entry)
        print(f"{'PASS' if passed else 'FAIL'}: {name}: {message}", flush=True)

    config = load_model_config()
    config_match = all(getattr(config, key) == value for key, value in EXPECTED.items())
    record("Official GoPro width-32 architecture settings", config_match, str(config))
    details["architecture"] = {
        "input_channels": config.input_channels,
        "output_channels": config.output_channels,
        "width": config.width,
        "encoder_blocks": list(config.encoder_blocks),
        "middle_blocks": config.middle_blocks,
        "decoder_blocks": list(config.decoder_blocks),
        "dw_expand": config.dw_expand,
        "ffn_expand": config.ffn_expand,
        "dropout_rate": config.dropout_rate,
        "padding_factor": config.padding_factor,
    }

    cpu_model = None
    parameter_count = trainable_count = None
    try:
        cpu_model = NAFNet(config).cpu().eval()
        parameter_count = sum(p.numel() for p in cpu_model.parameters())
        trainable_count = sum(p.numel() for p in cpu_model.parameters() if p.requires_grad)
        record("CPU model initialization", True, f"{parameter_count:,} total parameters; {trainable_count:,} trainable")
    except Exception as exc:
        record("CPU model initialization", False, f"{type(exc).__name__}: {exc}")
    details["parameter_count"] = parameter_count
    details["trainable_parameter_count"] = trainable_count

    if cpu_model is not None:
        try:
            cpu_input = torch.randn(1, 3, 256, 256)
            start = time.perf_counter()
            with torch.inference_mode():
                cpu_output = cpu_model(cpu_input)
            details["cpu_forward_seconds_256"] = time.perf_counter() - start
            cpu_ok = tuple(cpu_output.shape) == tuple(cpu_input.shape) and bool(torch.isfinite(cpu_output).all())
            record("CPU forward on GoPro patch", cpu_ok, f"input={tuple(cpu_input.shape)}, output={tuple(cpu_output.shape)}, {details['cpu_forward_seconds_256']:.3f}s")
        except Exception as exc:
            record("CPU forward on GoPro patch", False, f"{type(exc).__name__}: {exc}")
        try:
            odd_input = torch.randn(1, 3, 255, 257)
            with torch.inference_mode():
                odd_output = cpu_model(odd_input)
            odd_ok = tuple(odd_output.shape) == tuple(odd_input.shape) and bool(torch.isfinite(odd_output).all())
            record("Padding and original-size restoration", odd_ok, f"input={tuple(odd_input.shape)}, output={tuple(odd_output.shape)}, factor={config.padding_factor}")
        except Exception as exc:
            record("Padding and original-size restoration", False, f"{type(exc).__name__}: {exc}")

        if args.skip_full_resolution_cpu:
            record("Full-resolution CPU forward", False, "Skipped by --skip-full-resolution-cpu")
        else:
            try:
                full_input = torch.zeros(1, 3, 720, 1280, dtype=torch.float32)
                start = time.perf_counter()
                with torch.inference_mode():
                    full_output = cpu_model(full_input)
                duration = time.perf_counter() - start
                details["full_resolution_cpu_seconds"] = duration
                details["full_resolution_shape"] = list(full_output.shape)
                full_ok = tuple(full_output.shape) == tuple(full_input.shape) and bool(torch.isfinite(full_output).all())
                record("Full-resolution CPU forward", full_ok, f"synthetic 720x1280 input -> {tuple(full_output.shape)} in {duration:.2f}s; no resize")
                del full_input, full_output
            except Exception as exc:
                record("Full-resolution CPU forward", False, f"{type(exc).__name__}: {exc}")

        forbidden = {"SpatialAttention", "ChannelAttention", "CBAM", "SEBlock", "ECABlock"}
        present = sorted({module.__class__.__name__ for module in cpu_model.modules()} & forbidden)
        record("No proposed attention modules", not present, f"forbidden module classes found: {present or 'none'}; original NAFBlock SCA remains")
    else:
        record("CPU forward on GoPro patch", False, "Skipped: CPU model initialization failed")
        record("Padding and original-size restoration", False, "Skipped: CPU model initialization failed")
        record("Full-resolution CPU forward", False, "Skipped: CPU model initialization failed")
        record("No proposed attention modules", False, "Skipped: CPU model initialization failed")

    cuda_model = None
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            cuda_model = NAFNet(config).to("cuda:0")
            record("CUDA model initialization", True, f"{torch.cuda.get_device_name(0)}; {sum(p.numel() for p in cuda_model.parameters()):,} parameters")
        except Exception as exc:
            record("CUDA model initialization", False, f"{type(exc).__name__}: {exc}")
    else:
        record("CUDA model initialization", False, "torch.cuda.is_available() is false")

    if cuda_model is not None:
        cuda_input = torch.randn(1, 3, 256, 256, device="cuda:0")
        cuda_target = torch.randn_like(cuda_input)
        cuda_model.train()
        try:
            cuda_output = cuda_model(cuda_input)
            torch.cuda.synchronize()
            forward_ok = tuple(cuda_output.shape) == tuple(cuda_input.shape) and bool(torch.isfinite(cuda_output).all())
            record("CUDA forward on batch-1 GoPro patch", forward_ok, f"input={tuple(cuda_input.shape)}, output={tuple(cuda_output.shape)}")
        except Exception as exc:
            cuda_output = None
            record("CUDA forward on batch-1 GoPro patch", False, f"{type(exc).__name__}: {exc}")

        if cuda_output is not None:
            try:
                synthetic_loss = F.l1_loss(cuda_output, cuda_target)
                synthetic_loss.backward()
                torch.cuda.synchronize()
                gradients = [p.grad for p in cuda_model.parameters() if p.grad is not None]
                finite_grads = bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients)
                record("CUDA backward with synthetic loss", torch.isfinite(synthetic_loss).item(), f"L1 loss={synthetic_loss.item():.6f}; backward completed")
                record("Finite CUDA gradients", finite_grads, f"{len(gradients)} parameter tensors have finite gradients")
            except Exception as exc:
                record("CUDA backward with synthetic loss", False, f"{type(exc).__name__}: {exc}")
                record("Finite CUDA gradients", False, "Gradient verification could not complete")
        else:
            record("CUDA backward with synthetic loss", False, "Skipped: CUDA forward failed")
            record("Finite CUDA gradients", False, "Skipped: CUDA forward failed")
        details["peak_gpu_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
        details["peak_gpu_memory_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
        details["cuda_test_patch_shape"] = [1, 3, 256, 256]
        del cuda_input, cuda_target, cuda_model
        torch.cuda.empty_cache()
    else:
        record("CUDA forward on batch-1 GoPro patch", False, "Skipped: CUDA model unavailable")
        record("CUDA backward with synthetic loss", False, "Skipped: CUDA model unavailable")
        record("Finite CUDA gradients", False, "Skipped: CUDA model unavailable")

    all_passed = bool(checks) and all(item["passed"] for item in checks)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "overall_pass": all_passed,
        "checks": checks,
        "details": details,
        "limitations": [
            "Synthetic inputs only; no GoPro images or pretrained weights were loaded.",
            "No optimizer, training loop, or model training was started.",
            "This is the original NAFNet baseline; Spatial Attention and proposed external Channel Attention are not implemented.",
        ],
    }
    output_dir = PROJECT_ROOT / "results" / "stage3"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "stage3_model_test_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = [
        "# Stage 3 Original NAFNet Verification",
        "",
        f"Generated: {report['created_utc']}",
        "",
        f"Overall status: **{'PASS' if all_passed else 'FAIL'}**",
        "",
        "## Architecture configuration",
        "",
        f"`{json.dumps(details.get('architecture', {}), sort_keys=True)}`",
        "",
        f"Total parameters: **{parameter_count:,}**" if parameter_count is not None else "Total parameters: unavailable",
        f"Trainable parameters: **{trainable_count:,}**" if trainable_count is not None else "Trainable parameters: unavailable",
        "",
        "## Verification checks",
        "",
        "| Check | Result | Details |",
        "|---|---|---|",
    ]
    for item in checks:
        markdown.append(f"| {item['name']} | **{'PASS' if item['passed'] else 'FAIL'}** | {item['details'].replace('|', '\\|')} |")
    markdown += [
        "",
        f"Peak GPU memory allocated: `{details.get('peak_gpu_memory_allocated_bytes', 'not available')}` bytes.",
        f"Peak GPU memory reserved: `{details.get('peak_gpu_memory_reserved_bytes', 'not available')}` bytes.",
        "",
        "## Limitations and scope",
        "",
        *[f"- {note}" for note in report["limitations"]],
        "",
        "Architecture notes and official references: [`docs/nafnet_original_architecture.md`](../../docs/nafnet_original_architecture.md).",
        "",
    ]
    (output_dir / "stage3_model_test_report.md").write_text("\n".join(markdown), encoding="utf-8")
    print(f"\nStage 3 model verification: {'PASS' if all_passed else 'FAIL'}")
    print(f"Parameters: {parameter_count}; trainable: {trainable_count}")
    print(f"Peak GPU memory allocated: {details.get('peak_gpu_memory_allocated_bytes', 'n/a')} bytes")
    print(f"Report: {output_dir / 'stage3_model_test_report.md'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
