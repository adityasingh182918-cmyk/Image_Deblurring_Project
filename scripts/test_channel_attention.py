"""Unit checks for SE-style Channel Attention."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.channel_attention import ChannelAttention


def main() -> int:
    torch.manual_seed(505)
    cases = [(1, 1, 8, 8), (4, 8, 31, 19), (1, 32, 64, 40), (4, 3, 1, 5)]
    checks: list[dict] = []

    def record(name: str, passed: bool, details: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "details": details})
        print(f"{'PASS' if passed else 'FAIL'}: {name}: {details}", flush=True)

    for index, shape in enumerate(cases, start=1):
        module = ChannelAttention(channels=shape[1], reduction_ratio=16)
        features = torch.randn(*shape, requires_grad=True)
        weights = module.compute_attention_weights(features)
        output = module(features)
        expected_hidden = max(1, shape[1] // 16)
        shape_ok = tuple(output.shape) == shape and tuple(weights.shape) == (shape[0], shape[1], 1, 1)
        record(f"Case {index}: shape preservation", shape_ok, f"input={shape}, output={tuple(output.shape)}, weights={tuple(weights.shape)}")
        record(f"Case {index}: hidden dimension floor", module.hidden_channels == expected_hidden, f"hidden_channels={module.hidden_channels}")
        finite = bool(torch.isfinite(output).all() and torch.isfinite(weights).all())
        record(f"Case {index}: finite outputs", finite, "refined features and channel weights are finite")
        bounded = bool(weights.min() >= 0.0 and weights.max() <= 1.0)
        record(f"Case {index}: sigmoid weight bounds", bounded, f"range=[{weights.min().item():.6f},{weights.max().item():.6f}]")
        output.square().mean().backward()
        grads_ok = features.grad is not None and module.fc1.weight.grad is not None and module.fc2.weight.grad is not None
        if grads_ok:
            grads_ok = bool(torch.isfinite(features.grad).all() and torch.isfinite(module.fc1.weight.grad).all() and torch.isfinite(module.fc2.weight.grad).all())
        record(f"Case {index}: backward gradients", bool(grads_ok), "input and both fully connected layers have finite gradients")

    all_passed = bool(checks) and all(item["passed"] for item in checks)
    output_dir = PROJECT_ROOT / "results" / "stage5"
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "overall_pass": all_passed, "cases": cases, "checks": checks}
    (output_dir / "channel_attention_tests.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Channel Attention tests: {'PASS' if all_passed else 'FAIL'} ({len(checks)} checks)")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
