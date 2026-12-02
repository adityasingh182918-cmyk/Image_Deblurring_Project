"""Create deterministic sequence-level train/validation/test manifests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.config import DataConfig
from src.data.splits import create_sequence_splits, save_sequence_splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=None, help="Override GOPRO_Large location")
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = DataConfig(dataset_root=args.dataset_root, validation_fraction=args.validation_fraction, seed=args.seed)
    split_info = create_sequence_splits(config.dataset_root, args.validation_fraction, args.seed)
    save_sequence_splits(split_info, config.split_json, config.split_csv)
    print(f"Saved sequence split JSON: {config.split_json}")
    print(f"Saved sequence split CSV:  {config.split_csv}")
    for name in ("train", "validation", "test"):
        print(f"{name}: {split_info['sequence_counts'][name]} sequences, {split_info['pair_totals'][name]} pairs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
