#!/usr/bin/env python3
"""Save deterministic blur/gamma/sharp comparisons for valid GoPro pairs."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
except ImportError as exc:
    raise SystemExit("Pillow and Matplotlib are required. Install with: python -m pip install -r requirements.txt") from exc

from inspect_dataset import discover_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset", type=Path, help="Optional dataset root; auto-discovered if omitted")
    parser.add_argument("--count", type=int, default=5, help="Number of valid pairs to visualize (default: 5)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be at least 1")
    project_root = args.project_root.resolve()
    try:
        dataset = discover_dataset(project_root, args.dataset)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    json_path = project_root / "reports" / "dataset_inspection.json"
    if not json_path.is_file():
        print("Inspection report is missing. Run scripts/inspect_dataset.py first.", file=sys.stderr)
        return 2
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    candidates = []
    for split in ("train", "test"):
        for sequence in payload["sequences"][split]:
            blur = {Path(rec["name"]).stem.casefold(): rec for rec in sequence["images"]["blur"] if rec["ok"]}
            sharp = {Path(rec["name"]).stem.casefold(): rec for rec in sequence["images"]["sharp"] if rec["ok"]}
            gamma = {Path(rec["name"]).stem.casefold(): rec for rec in sequence["images"]["blur_gamma"] if rec["ok"]}
            seq_dir = dataset / split / sequence["sequence"]
            for stem in sorted(blur.keys() & sharp.keys()):
                if blur[stem]["dimensions"] == sharp[stem]["dimensions"]:
                    candidates.append((split, sequence["sequence"], stem, blur[stem]["name"], sharp[stem]["name"], gamma.get(stem, {}).get("name")))
    if not candidates:
        print("No valid readable blur/sharp pairs are available in the inspection report.", file=sys.stderr)
        return 1
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    selected = candidates[:min(args.count, len(candidates))]
    out_dir = project_root / "results" / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, (split, sequence, stem, blur_name, sharp_name, gamma_name) in enumerate(selected, 1):
        seq_dir = dataset / split / sequence
        columns = [("Blur input", seq_dir / "blur" / blur_name)]
        if gamma_name:
            columns.append(("Gamma blur", seq_dir / "blur_gamma" / gamma_name))
        columns.append(("Sharp target", seq_dir / "sharp" / sharp_name))
        fig, axes = plt.subplots(1, len(columns), figsize=(6 * len(columns), 5), squeeze=False)
        for ax, (title, path) in zip(axes[0], columns):
            with Image.open(path) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"{split}/{sequence} — {stem}")
        fig.tight_layout()
        fig.savefig(out_dir / f"{index:02d}_{split}_{sequence}_{stem}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved {len(selected)} comparison image(s) to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
