"""Verify NAFNet-CA and compare NAFNet, NAFNet-SA, and NAFNet-CA on CUDA."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / "stage5" / ".mplconfig"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from src.models import ChannelAttention, NAFNet, NAFNetCA, load_model_config, load_nafnet_ca_config
from src.models.naf_block import NAFBlock
from src.models.nafnet_sa import NAFNetSA, load_nafnet_sa_config
from src.models.spatial_attention import SpatialAttention


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def measure_cuda_forward(model: nn.Module, sample: torch.Tensor, repeats: int = 3) -> tuple[torch.Tensor, float, int, int]:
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


def save_channel_visualization(path: Path) -> None:
    torch.manual_seed(505)
    features = torch.randn(1, 32, 32, 32)
    module = ChannelAttention(channels=32, reduction_ratio=16).eval()
    with torch.inference_mode():
        weights = module.compute_attention_weights(features).flatten()
        refined = module(features)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].imshow(features[0, 0].numpy(), cmap="coolwarm")
    axes[0].set_title("Synthetic internal feature (channel 0)")
    axes[1].bar(range(weights.numel()), weights.numpy(), width=0.85)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_xlabel("Channel")
    axes[1].set_ylabel("Weight")
    axes[1].set_title("SE-style channel weights [0, 1]")
    axes[2].imshow(refined[0, 0].numpy(), cmap="coolwarm")
    axes[2].set_title("Channel-refined feature (channel 0)")
    for axis in (axes[0], axes[2]):
        axis.axis("off")
    fig.suptitle("NAFNet-CA — synthetic internal feature visualization only")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(505)
    checks: list[dict] = []
    details: dict = {}

    def record(name: str, passed: bool, description: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "details": description})
        print(f"{'PASS' if passed else 'FAIL'}: {name}: {description}", flush=True)

    baseline_config = load_model_config()
    ca_config = load_nafnet_ca_config()
    sa_config = load_nafnet_sa_config()
    config_ok = (
        ca_config.backbone == baseline_config
        and ca_config.channel_attention_enabled
        and ca_config.attention_type.lower() == "se"
        and ca_config.reduction_ratio == 16
        and ca_config.attention_placement == "after_each_nafblock"
        and not any((getattr(ca_config, "spatial_attention_enabled", False),))
    )
    record("Separate NAFNet-CA configuration", config_ok, str(ca_config))

    baseline_cpu = NAFNet(baseline_config).cpu().eval()
    sa_cpu = NAFNetSA(sa_config).cpu().eval()
    ca_cpu = NAFNetCA(ca_config).cpu().eval()
    baseline_total, baseline_trainable = parameter_counts(baseline_cpu)
    sa_total, sa_trainable = parameter_counts(sa_cpu)
    ca_total, ca_trainable = parameter_counts(ca_cpu)

    ca_modules = [module for module in ca_cpu.modules() if isinstance(module, ChannelAttention)]
    naf_blocks = [module for module in ca_cpu.backbone.modules() if isinstance(module, NAFBlock)]
    additional = ca_total - baseline_total
    expected_ca_params = sum(
        2 * module.channels * module.hidden_channels + module.hidden_channels + module.channels
        for module in ca_modules
    )
    counts_ok = (
        baseline_total == 17_111_907
        and sa_total == 17_115_471
        and ca_trainable == ca_total
        and additional == expected_ca_params
        and len(ca_modules) == len(naf_blocks) == 36
        and all(hasattr(block, "sca") for block in naf_blocks)
    )
    record("CPU model initialization and parameters", counts_ok,
           f"NAFNet={baseline_total:,}; NAFNet-SA={sa_total:,}; NAFNet-CA={ca_total:,}; CA addition={additional:,}; gates={len(ca_modules)}")
    details.update({
        "baseline_parameters": baseline_total,
        "baseline_trainable_parameters": baseline_trainable,
        "nafnet_sa_parameters": sa_total,
        "nafnet_sa_trainable_parameters": sa_trainable,
        "nafnet_ca_parameters": ca_total,
        "nafnet_ca_trainable_parameters": ca_trainable,
        "additional_ca_parameters": additional,
        "channel_attention_modules": len(ca_modules),
        "naf_block_count": len(naf_blocks),
    })

    try:
        initial_gates = {key: value.detach().clone() for key, value in ca_cpu.state_dict().items() if "attentions" in key}
        loaded = ca_cpu.load_backbone_state_dict({"state_dict": {f"module.{key}": value for key, value in baseline_cpu.state_dict().items()}}, strict=True)
        backbone_unchanged = all(torch.equal(value, ca_cpu.backbone.state_dict()[key]) for key, value in baseline_cpu.state_dict().items())
        gates_unchanged = all(torch.equal(value, ca_cpu.state_dict()[key]) for key, value in initial_gates.items())
        record("Original NAFNet checkpoint compatibility", not loaded.missing_keys and not loaded.unexpected_keys and backbone_unchanged and gates_unchanged,
               "wrapped/prefixed original state dict loads into backbone; new CA weights remain initialized")
    except Exception as exc:
        record("Original NAFNet checkpoint compatibility", False, f"{type(exc).__name__}: {exc}")

    ca_spatial_modules = [module for module in ca_cpu.modules() if isinstance(module, SpatialAttention)]
    record("No Spatial Attention in NAFNet-CA", not ca_spatial_modules, f"SpatialAttention module count={len(ca_spatial_modules)}")
    record("Original internal NAFBlock SCA preserved", len(naf_blocks) == 36 and all(hasattr(block, "sca") for block in naf_blocks),
           f"{len([block.sca for block in naf_blocks])} original SCA modules remain in the backbone")

    try:
        cpu_input = torch.randn(1, 3, 256, 256)
        with torch.inference_mode():
            cpu_output = ca_cpu(cpu_input)
        cpu_ok = tuple(cpu_output.shape) == tuple(cpu_input.shape) and bool(torch.isfinite(cpu_output).all())
        record("CPU forward and finite output", cpu_ok, f"input={tuple(cpu_input.shape)}, output={tuple(cpu_output.shape)}")
    except Exception as exc:
        record("CPU forward and finite output", False, f"{type(exc).__name__}: {exc}")
    try:
        odd_input = torch.randn(1, 3, 255, 257)
        with torch.inference_mode():
            odd_output = ca_cpu(odd_input)
        odd_ok = tuple(odd_output.shape) == tuple(odd_input.shape) and bool(torch.isfinite(odd_output).all())
        record("Odd-size padding and output restoration", odd_ok, f"input={tuple(odd_input.shape)}, output={tuple(odd_output.shape)}, factor={ca_cpu.backbone.padder_size}")
    except Exception as exc:
        record("Odd-size padding and output restoration", False, f"{type(exc).__name__}: {exc}")

    unit_path = PROJECT_ROOT / "results" / "stage5" / "channel_attention_tests.json"
    try:
        unit_report = json.loads(unit_path.read_text(encoding="utf-8"))
        unit_ok = bool(unit_report.get("overall_pass"))
        record("Standalone Channel Attention test suite", unit_ok, f"{sum(test['passed'] for test in unit_report['checks'])}/{len(unit_report['checks'])} checks passed")
        checks.extend({"name": f"Channel module: {item['name']}", "passed": item["passed"], "details": item["details"]} for item in unit_report["checks"])
    except Exception as exc:
        record("Standalone Channel Attention test suite", False, f"Test report missing or unreadable: {exc}")

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        sample = torch.randn(1, 3, 256, 256, device=device)
        comparison_shapes_ok = True
        for name in ("baseline", "nafnet_sa", "nafnet_ca"):
            model_cpu = {"baseline": baseline_cpu, "nafnet_sa": sa_cpu, "nafnet_ca": ca_cpu}[name]
            try:
                torch.cuda.empty_cache()
                model_gpu = model_cpu.to(device).eval()
                if name == "nafnet_ca":
                    record("NAFNet-CA initializes on CUDA", True, torch.cuda.get_device_name(0))
                output, forward_seconds, peak_allocated, peak_reserved = measure_cuda_forward(model_gpu, sample)
                output_ok = tuple(output.shape) == tuple(sample.shape) and bool(torch.isfinite(output).all())
                comparison_shapes_ok = comparison_shapes_ok and output_ok
                record(f"{name} CUDA comparison forward", output_ok, f"shape={tuple(output.shape)}, {forward_seconds*1000:.2f} ms avg")
                details.update({
                    f"{name}_cuda_forward_ms": forward_seconds * 1000,
                    f"{name}_cuda_peak_allocated_bytes": peak_allocated,
                    f"{name}_cuda_peak_reserved_bytes": peak_reserved,
                })
                del output, model_gpu
                model_cpu = None
                if name == "baseline":
                    baseline_cpu = None
                elif name == "nafnet_sa":
                    sa_cpu = None
                else:
                    ca_cpu = None
                torch.cuda.empty_cache()
            except Exception as exc:
                record(f"{name} CUDA comparison forward", False, f"{type(exc).__name__}: {exc}")
                if name == "nafnet_ca":
                    record("NAFNet-CA initializes on CUDA", False, f"{type(exc).__name__}: {exc}")

        # Recreate CA from the same config for the synthetic backward check.
        try:
            torch.cuda.empty_cache()
            ca_gpu = NAFNetCA(ca_config).to(device).train()
            train_input = torch.randn(1, 3, 256, 256, device=device)
            target = torch.randn_like(train_input)
            torch.cuda.reset_peak_memory_stats(0)
            prediction = ca_gpu(train_input)
            loss = F.l1_loss(prediction, target)
            loss.backward()
            torch.cuda.synchronize()
            gradients = [parameter.grad for parameter in ca_gpu.parameters() if parameter.grad is not None]
            finite_gradients = bool(gradients) and all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
            backward_ok = tuple(prediction.shape) == tuple(target.shape) and bool(torch.isfinite(prediction).all()) and torch.isfinite(loss).item() and finite_gradients
            record("NAFNet-CA CUDA backward and finite gradients", backward_ok, f"shape={tuple(prediction.shape)}; synthetic L1={loss.item():.6f}; finite gradient tensors={len(gradients)}")
            details["nafnet_ca_forward_backward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
            details["nafnet_ca_forward_backward_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
            del ca_gpu, train_input, target, prediction, loss
            torch.cuda.empty_cache()
        except Exception as exc:
            record("NAFNet-CA CUDA backward and finite gradients", False, f"{type(exc).__name__}: {exc}")

        details.update({
            "cuda_available": True,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch_cuda_runtime": torch.version.cuda,
            "comparison_input_shape": [1, 3, 256, 256],
            "warmup_forwards": 2,
            "measured_forwards": 3,
        })
        record("CUDA output shapes across all three models", comparison_shapes_ok, "all comparison outputs preserve the 1x3x256x256 input shape")
    else:
        details["cuda_available"] = False
        for name in ("baseline", "nafnet_sa", "nafnet_ca"):
            record(f"{name} CUDA comparison forward", False, "CUDA is unavailable")
        record("NAFNet-CA initializes on CUDA", False, "CUDA is unavailable")
        record("NAFNet-CA CUDA backward and finite gradients", False, "CUDA is unavailable")
        record("CUDA output shapes across all three models", False, "CUDA is unavailable")

    visualization = PROJECT_ROOT / "results" / "stage5" / "visualizations" / "channel_attention_internal_features.png"
    try:
        save_channel_visualization(visualization)
        record("Synthetic Channel Attention visualization", visualization.is_file(), f"saved {visualization}; internal features only, not restored imagery")
    except Exception as exc:
        record("Synthetic Channel Attention visualization", False, f"{type(exc).__name__}: {exc}")

    all_passed = bool(checks) and all(item["passed"] for item in checks)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "overall_pass": all_passed,
        "checks": checks,
        "configuration": {
            "input_channels": ca_config.backbone.input_channels,
            "output_channels": ca_config.backbone.output_channels,
            "width": ca_config.backbone.width,
            "encoder_blocks": list(ca_config.backbone.encoder_blocks),
            "middle_blocks": ca_config.backbone.middle_blocks,
            "decoder_blocks": list(ca_config.backbone.decoder_blocks),
            "channel_attention_enabled": ca_config.channel_attention_enabled,
            "attention_type": ca_config.attention_type,
            "reduction_ratio": ca_config.reduction_ratio,
            "attention_placement": ca_config.attention_placement,
        },
        "details": details,
        "limitations": [
            "All tests used synthetic features/images; no GoPro test images were used.",
            "No training, optimizer, PSNR/SSIM evaluation, or pretrained-weight download was performed.",
            "CUDA comparison used batch size 1 and 256x256 inputs; full-resolution GPU inference was not tested.",
            "Visualization shows synthetic internal feature maps and channel weights, not restored imagery or proof of quality improvement.",
            "NAFNet-CA checkpoints store original backbone weights under `backbone.`; load original weights with load_backbone_state_dict.",
        ],
    }
    output_dir = PROJECT_ROOT / "results" / "stage5"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage5_completion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    comparison_lines = [
        "| Model | Total parameters | Trainable parameters | Additional vs NAFNet | CUDA forward | Peak allocated | Peak reserved | Output |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, label, total, trainable in (
        ("baseline", "Original NAFNet", baseline_total, baseline_trainable),
        ("nafnet_sa", "NAFNet-SA", sa_total, sa_trainable),
        ("nafnet_ca", "NAFNet-CA", ca_total, ca_trainable),
    ):
        comparison_lines.append(
            f"| {label} | {total:,} | {trainable:,} | {total-baseline_total:,} | "
            f"{details.get(name + '_cuda_forward_ms', 'n/a')} ms | "
            f"{details.get(name + '_cuda_peak_allocated_bytes', 'n/a')} bytes | "
            f"{details.get(name + '_cuda_peak_reserved_bytes', 'n/a')} bytes | `[1, 3, 256, 256]` |"
        )
    lines = [
        "# Stage 5 NAFNet-CA Verification",
        "",
        f"Generated: {report['created_utc']}",
        "",
        f"Overall status: **{'PASS' if all_passed else 'FAIL'}**",
        "",
        "## NAFNet-CA configuration",
        "",
        f"`{json.dumps(report['configuration'], sort_keys=True)}`",
        "",
        "## Three-model comparison (same batch-1 256×256 CUDA methodology)",
        "",
        *comparison_lines,
        "",
        "CUDA forward measurements use two warm-up passes and three timed forwards averaged on the RTX 4050. Memory numbers include model parameters and forward working memory. These are synthetic smoke-test comparisons, not training or image-quality results.",
        "",
        f"NAFNet-CA forward/backward synthetic peak: `{details.get('nafnet_ca_forward_backward_peak_allocated_bytes', 'n/a')}` allocated bytes, `{details.get('nafnet_ca_forward_backward_peak_reserved_bytes', 'n/a')}` reserved bytes.",
        "",
        "## Verification checks",
        "",
        "| Check | Result | Details |",
        "|---|---|---|",
    ]
    for item in checks:
        lines.append(f"| {item['name']} | **{'PASS' if item['passed'] else 'FAIL'}** | {item['details'].replace('|', '\\|')} |")
    lines += ["", "## Limitations", "", *[f"- {note}" for note in report["limitations"]], ""]
    (output_dir / "stage5_completion_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nStage 5 verification: {'PASS' if all_passed else 'FAIL'} ({len(checks)} checks)")
    print(f"Report: {output_dir / 'stage5_completion_report.md'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
