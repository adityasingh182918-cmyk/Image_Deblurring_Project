"""Verify NAFNet-SA and compare its 256-pixel CUDA forward with baseline NAFNet."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / "stage4" / ".mplconfig"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src.models.model_config import load_model_config
from src.models.nafnet import NAFNet
from src.models.nafnet_sa import NAFNetSA, load_nafnet_sa_config
from src.models.spatial_attention import SpatialAttention


def _parameter_count(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def _measure_cuda_forward(model: torch.nn.Module, sample: torch.Tensor, repeats: int = 3) -> tuple[torch.Tensor, float, int, int]:
    model.eval()
    with torch.inference_mode():
        for _ in range(2):
            output = model(sample)
        torch.cuda.synchronize()
        del output
        torch.cuda.reset_peak_memory_stats(0)
        start = time.perf_counter()
        for _ in range(repeats):
            output = model(sample)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / repeats
    return output, elapsed, torch.cuda.max_memory_allocated(0), torch.cuda.max_memory_reserved(0)


def save_attention_visualization(path: Path) -> None:
    torch.manual_seed(404)
    features = torch.randn(1, 32, 64, 64)
    module = SpatialAttention(kernel_size=7).eval()
    with torch.inference_mode():
        attention_map = module.compute_attention_map(features)
        refined = module(features)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    panels = (
        (features[0, 0].numpy(), "Synthetic internal feature map (channel 0)", "coolwarm"),
        (attention_map[0, 0].numpy(), "Spatial attention weights [0, 1]", "viridis"),
        (refined[0, 0].numpy(), "Feature after spatial gating (channel 0)", "coolwarm"),
    )
    for axis, (image, title, color_map) in zip(axes, panels):
        axis.imshow(image, cmap=color_map)
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle("NAFNet-SA spatial gate — synthetic internal features only")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(404)
    checks: list[dict] = []
    details: dict = {}

    def record(name: str, passed: bool, description: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "details": description})
        print(f"{'PASS' if passed else 'FAIL'}: {name}: {description}", flush=True)

    baseline_config = load_model_config()
    sa_config = load_nafnet_sa_config()
    config_ok = (
        sa_config.backbone == baseline_config
        and sa_config.spatial_attention_enabled
        and sa_config.spatial_attention_kernel == 7
        and sa_config.attention_placement == "after_each_nafblock"
    )
    record("Separate NAFNet-SA configuration", config_ok, str(sa_config))

    try:
        baseline_cpu = NAFNet(baseline_config).cpu().eval()
        baseline_total, baseline_trainable = _parameter_count(baseline_cpu)
        record("Original baseline initializes on CPU", True, f"{baseline_total:,} total; {baseline_trainable:,} trainable")
    except Exception as exc:
        baseline_cpu = None
        baseline_total = baseline_trainable = 0
        record("Original baseline initializes on CPU", False, f"{type(exc).__name__}: {exc}")
    try:
        sa_cpu = NAFNetSA(sa_config).cpu().eval()
        sa_total, sa_trainable = _parameter_count(sa_cpu)
        record("NAFNet-SA initializes on CPU", True, f"{sa_total:,} total; {sa_trainable:,} trainable")
    except Exception as exc:
        sa_cpu = None
        sa_total = sa_trainable = 0
        record("NAFNet-SA initializes on CPU", False, f"{type(exc).__name__}: {exc}")

    expected_attention_modules = sum(baseline_config.encoder_blocks) + baseline_config.middle_blocks + sum(baseline_config.decoder_blocks)
    attention_count = 0 if sa_cpu is None else sum(1 for module in sa_cpu.modules() if isinstance(module, SpatialAttention))
    extra_parameters = sa_total - baseline_total
    param_ok = (
        baseline_total == 17_111_907
        and sa_trainable == sa_total
        and attention_count == expected_attention_modules == 36
        and extra_parameters == attention_count * (2 * 1 * 7 * 7 + 1)
    )
    record("Parameter counts and one spatial gate per NAFBlock", param_ok,
           f"baseline={baseline_total:,}; NAFNet-SA={sa_total:,}; additional={extra_parameters:,}; gates={attention_count}")
    details.update({
        "baseline_parameters": baseline_total,
        "baseline_trainable_parameters": baseline_trainable,
        "nafnet_sa_parameters": sa_total,
        "nafnet_sa_trainable_parameters": sa_trainable,
        "additional_parameters": extra_parameters,
        "spatial_attention_modules": attention_count,
    })

    if baseline_cpu is not None and sa_cpu is not None:
        try:
            initial_attention = {key: value.detach().clone() for key, value in sa_cpu.state_dict().items() if "attention" in key}
            load_result = sa_cpu.load_backbone_state_dict(baseline_cpu.state_dict(), strict=True)
            backbone_equal = all(torch.equal(value, sa_cpu.backbone.state_dict()[key]) for key, value in baseline_cpu.state_dict().items())
            attention_preserved = all(torch.equal(value, sa_cpu.state_dict()[key]) for key, value in initial_attention.items())
            record("Baseline state-dictionary compatibility", not load_result.missing_keys and not load_result.unexpected_keys and backbone_equal and attention_preserved,
                   "all matching NAFNet backbone tensors loaded; new spatial gates retained their initialization")
        except Exception as exc:
            record("Baseline state-dictionary compatibility", False, f"{type(exc).__name__}: {exc}")

        try:
            sample_cpu = torch.randn(1, 3, 256, 256)
            with torch.inference_mode():
                output_cpu = sa_cpu(sample_cpu)
            cpu_ok = tuple(output_cpu.shape) == tuple(sample_cpu.shape) and bool(torch.isfinite(output_cpu).all())
            record("CPU forward and RGB shape", cpu_ok, f"input={tuple(sample_cpu.shape)}, output={tuple(output_cpu.shape)}")
        except Exception as exc:
            record("CPU forward and RGB shape", False, f"{type(exc).__name__}: {exc}")

        try:
            odd_input = torch.randn(1, 3, 255, 257)
            with torch.inference_mode():
                odd_output = sa_cpu(odd_input)
            odd_ok = tuple(odd_output.shape) == tuple(odd_input.shape) and bool(torch.isfinite(odd_output).all())
            record("Odd-size padding and output restoration", odd_ok, f"input={tuple(odd_input.shape)}, output={tuple(odd_output.shape)}, pad factor={sa_cpu.backbone.padder_size}")
        except Exception as exc:
            record("Odd-size padding and output restoration", False, f"{type(exc).__name__}: {exc}")
    else:
        for name in ("Baseline state-dictionary compatibility", "CPU forward and RGB shape", "Odd-size padding and output restoration"):
            record(name, False, "Skipped because CPU model initialization failed")

    # Include the independent spatial module unit results in the Stage 4 report.
    unit_report_path = PROJECT_ROOT / "results" / "stage4" / "spatial_attention_tests.json"
    try:
        unit_report = json.loads(unit_report_path.read_text(encoding="utf-8"))
        unit_ok = bool(unit_report.get("overall_pass"))
        record("Standalone Spatial Attention unit suite", unit_ok, f"{sum(test['passed'] for test in unit_report['checks'])}/{len(unit_report['checks'])} unit checks passed")
        checks.extend({"name": f"Spatial module: {item['name']}", "passed": item["passed"], "details": item["details"]} for item in unit_report["checks"])
    except Exception as exc:
        record("Standalone Spatial Attention unit suite", False, f"Unit report missing or unreadable: {exc}")

    baseline_gpu = sa_gpu = None
    baseline_forward = sa_forward = None
    if torch.cuda.is_available() and baseline_cpu is not None and sa_cpu is not None:
        device = torch.device("cuda:0")
        sample_gpu = torch.randn(1, 3, 256, 256, device=device)
        try:
            torch.cuda.empty_cache()
            baseline_gpu = baseline_cpu.to(device).eval()
            record("Baseline initializes on CUDA", True, torch.cuda.get_device_name(0))
            baseline_forward, baseline_time, baseline_peak, baseline_reserved = _measure_cuda_forward(baseline_gpu, sample_gpu)
            baseline_ok = tuple(baseline_forward.shape) == tuple(sample_gpu.shape) and bool(torch.isfinite(baseline_forward).all())
            record("Baseline CUDA comparison forward", baseline_ok, f"shape={tuple(baseline_forward.shape)}, {baseline_time*1000:.2f} ms avg")
            details.update({"baseline_cuda_forward_ms": baseline_time * 1000, "baseline_cuda_peak_allocated_bytes": baseline_peak, "baseline_cuda_peak_reserved_bytes": baseline_reserved})
        except Exception as exc:
            baseline_time = baseline_peak = baseline_reserved = None
            record("Baseline initializes on CUDA", False, f"{type(exc).__name__}: {exc}")
            record("Baseline CUDA comparison forward", False, f"{type(exc).__name__}: {exc}")
        del baseline_gpu, baseline_forward
        baseline_gpu = baseline_forward = None
        torch.cuda.empty_cache()

        try:
            torch.cuda.reset_peak_memory_stats(0)
            sa_gpu = sa_cpu.to(device).eval()
            record("NAFNet-SA initializes on CUDA", True, f"{torch.cuda.get_device_name(0)}; batch=1; patch=256x256")
            sa_forward, sa_time, sa_peak, sa_reserved = _measure_cuda_forward(sa_gpu, sample_gpu)
            sa_ok = tuple(sa_forward.shape) == tuple(sample_gpu.shape) and bool(torch.isfinite(sa_forward).all())
            record("NAFNet-SA CUDA forward", sa_ok, f"shape={tuple(sa_forward.shape)}, {sa_time*1000:.2f} ms avg")
            details.update({"nafnet_sa_cuda_forward_ms": sa_time * 1000, "nafnet_sa_cuda_peak_allocated_bytes": sa_peak, "nafnet_sa_cuda_peak_reserved_bytes": sa_reserved})
        except Exception as exc:
            sa_time = sa_peak = sa_reserved = None
            record("NAFNet-SA initializes on CUDA", False, f"{type(exc).__name__}: {exc}")
            record("NAFNet-SA CUDA forward", False, f"{type(exc).__name__}: {exc}")

        if sa_gpu is not None:
            try:
                del sa_forward
                sa_forward = None
                sa_gpu.train()
                torch.cuda.reset_peak_memory_stats(0)
                train_sample = torch.randn(1, 3, 256, 256, device=device)
                target = torch.randn_like(train_sample)
                prediction = sa_gpu(train_sample)
                synthetic_loss = F.l1_loss(prediction, target)
                synthetic_loss.backward()
                torch.cuda.synchronize()
                grads = [parameter.grad for parameter in sa_gpu.parameters() if parameter.grad is not None]
                finite_grads = bool(grads) and all(bool(torch.isfinite(grad).all()) for grad in grads)
                backward_ok = torch.isfinite(synthetic_loss).item() and finite_grads and tuple(prediction.shape) == tuple(target.shape)
                record("NAFNet-SA CUDA backward and finite gradients", backward_ok, f"synthetic L1={synthetic_loss.item():.6f}; finite gradient tensors={len(grads)}")
                details["nafnet_sa_cuda_forward_backward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
                details["nafnet_sa_cuda_forward_backward_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
            except Exception as exc:
                record("NAFNet-SA CUDA backward and finite gradients", False, f"{type(exc).__name__}: {exc}")
        else:
            record("NAFNet-SA CUDA backward and finite gradients", False, "Skipped because CUDA initialization failed")
        details.update({
            "cuda_available": True,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch_cuda_runtime": torch.version.cuda,
            "comparison_input_shape": [1, 3, 256, 256],
            "comparison_repeats": 3,
        })
        del sample_gpu, sa_gpu
        sa_gpu = None
        torch.cuda.empty_cache()
    else:
        record("Baseline initializes on CUDA", False, "CUDA unavailable or CPU model setup failed")
        record("Baseline CUDA comparison forward", False, "CUDA unavailable or CPU model setup failed")
        record("NAFNet-SA initializes on CUDA", False, "CUDA unavailable or CPU model setup failed")
        record("NAFNet-SA CUDA forward", False, "CUDA unavailable or CPU model setup failed")
        record("NAFNet-SA CUDA backward and finite gradients", False, "CUDA unavailable or CPU model setup failed")
        details["cuda_available"] = False

    visualization_path = PROJECT_ROOT / "results" / "stage4" / "visualizations" / "spatial_attention_internal_features.png"
    try:
        save_attention_visualization(visualization_path)
        record("Internal attention visualization", visualization_path.is_file(), f"synthetic feature maps saved to {visualization_path}; not a restored image or quality result")
    except Exception as exc:
        record("Internal attention visualization", False, f"{type(exc).__name__}: {exc}")

    all_passed = bool(checks) and all(item["passed"] for item in checks)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "overall_pass": all_passed,
        "checks": checks,
        "configuration": {
            "input_channels": sa_config.backbone.input_channels,
            "output_channels": sa_config.backbone.output_channels,
            "width": sa_config.backbone.width,
            "encoder_blocks": list(sa_config.backbone.encoder_blocks),
            "middle_blocks": sa_config.backbone.middle_blocks,
            "decoder_blocks": list(sa_config.backbone.decoder_blocks),
            "spatial_attention_enabled": sa_config.spatial_attention_enabled,
            "spatial_attention_kernel": sa_config.spatial_attention_kernel,
            "attention_placement": sa_config.attention_placement,
        },
        "details": details,
        "limitations": [
            "All architecture and attention tests use synthetic tensors; no GoPro test images were used.",
            "No training, optimizer, image-quality evaluation, or pretrained weight download was performed.",
            "CUDA comparison is batch 1 at 256x256; no full-resolution GPU forward was run.",
            "The spatial maps are internal feature visualizations, not restored images or evidence of quality improvement.",
            "NAFNet-SA state dict stores the original backbone under the `backbone.` prefix; use load_backbone_state_dict for original NAFNet checkpoints.",
        ],
    }
    output_dir = PROJECT_ROOT / "results" / "stage4"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage4_completion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    allocated_base = details.get("baseline_cuda_peak_allocated_bytes")
    allocated_sa = details.get("nafnet_sa_cuda_peak_allocated_bytes")
    extra = details.get("additional_parameters")
    lines = [
        "# Stage 4 NAFNet-SA Verification",
        "",
        f"Generated: {report['created_utc']}",
        "",
        f"Overall status: **{'PASS' if all_passed else 'FAIL'}**",
        "",
        "## Architecture configuration",
        "",
        f"`{json.dumps(report['configuration'], sort_keys=True)}`",
        "",
        f"Original NAFNet: **{baseline_total:,}** parameters ({baseline_trainable:,} trainable).",
        f"NAFNet-SA: **{sa_total:,}** parameters ({sa_trainable:,} trainable); **{extra:,} additional** parameters across {attention_count} spatial gates.",
        "",
        "## Baseline comparison (batch 1, 256×256 CUDA forward)",
        "",
        "| Model | Parameters | Peak allocated GPU memory | Peak reserved GPU memory | Average forward time | Output shape |",
        "|---|---:|---:|---:|---:|---|",
        f"| Original NAFNet | {baseline_total:,} | {allocated_base if allocated_base is not None else 'n/a'} bytes | {details.get('baseline_cuda_peak_reserved_bytes', 'n/a')} bytes | {details.get('baseline_cuda_forward_ms', 'n/a')} ms | `[1, 3, 256, 256]` |",
        f"| NAFNet-SA | {sa_total:,} | {allocated_sa if allocated_sa is not None else 'n/a'} bytes | {details.get('nafnet_sa_cuda_peak_reserved_bytes', 'n/a')} bytes | {details.get('nafnet_sa_cuda_forward_ms', 'n/a')} ms | `[1, 3, 256, 256]` |",
        "",
        "Timing is a short synthetic forward measurement after two warm-up passes, averaged over three forwards. It is an architecture smoke-test comparison, not a benchmark or quality result.",
        "",
        "## Verification checks",
        "",
        "| Check | Result | Details |",
        "|---|---|---|",
    ]
    for item in checks:
        lines.append(f"| {item['name']} | **{'PASS' if item['passed'] else 'FAIL'}** | {item['details'].replace('|', '\\|')} |")
    lines += ["", "## Limitations", "", *[f"- {note}" for note in report["limitations"]], ""]
    (output_dir / "stage4_completion_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nStage 4 verification: {'PASS' if all_passed else 'FAIL'} ({len(checks)} checks)")
    print(f"Report: {output_dir / 'stage4_completion_report.md'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
