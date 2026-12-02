"""Unit checks for the standalone NAFNet-SA spatial attention module."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.spatial_attention import SpatialAttention


def main() -> int:
    torch.manual_seed(404)
    cases = [(1, 1, 8, 8), (4, 8, 31, 19), (1, 32, 64, 40), (4, 3, 1, 5)]
    checks: list[dict] = []

    def record(name: str, passed: bool, details: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "details": details})
        print(f"{'PASS' if passed else 'FAIL'}: {name}: {details}", flush=True)

    for index, shape in enumerate(cases, start=1):
        module = SpatialAttention(kernel_size=7)
        features = torch.randn(*shape, requires_grad=True)
        output = module(features)
        attention_map = module.compute_attention_map(features)
        shape_ok = tuple(output.shape) == shape and tuple(attention_map.shape) == (shape[0], 1, shape[2], shape[3])
        record(f"Case {index}: shape preservation", shape_ok, f"input={shape}, output={tuple(output.shape)}, map={tuple(attention_map.shape)}")
        finite = bool(torch.isfinite(output).all() and torch.isfinite(attention_map).all())
        record(f"Case {index}: finite outputs", finite, "features and map are finite")
        bounded = bool(attention_map.min() >= 0.0 and attention_map.max() <= 1.0)
        record(f"Case {index}: sigmoid map bounds", bounded, f"range=[{attention_map.min().item():.6f},{attention_map.max().item():.6f}]")
        (output.square().mean()).backward()
        gradients = features.grad is not None and module.conv.weight.grad is not None and module.conv.bias.grad is not None
        if gradients:
            gradients = bool(torch.isfinite(features.grad).all() and torch.isfinite(module.conv.weight.grad).all() and torch.isfinite(module.conv.bias.grad).all())
        record(f"Case {index}: backward gradients", bool(gradients), "input and spatial convolution gradients are finite")

    all_passed = bool(checks) and all(item["passed"] for item in checks)
    output_dir = PROJECT_ROOT / "results" / "stage4"
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "overall_pass": all_passed, "cases": cases, "checks": checks}
    (output_dir / "spatial_attention_tests.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Spatial Attention tests: {'PASS' if all_passed else 'FAIL'} ({len(checks)} checks)")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
