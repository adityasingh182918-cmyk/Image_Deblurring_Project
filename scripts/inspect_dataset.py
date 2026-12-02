#!/usr/bin/env python3
"""Inspect a GoPro deblurring dataset without modifying source data."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from PIL import Image, UnidentifiedImageError
except ImportError as exc:
    raise SystemExit("Pillow is required. Install project requirements with: python -m pip install -r requirements.txt") from exc

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif", ".ppm", ".pgm"}
MODALITIES = ("blur", "blur_gamma", "sharp")


def discover_dataset(project_root: Path, explicit: Path | None = None) -> Path:
    if explicit:
        candidate = explicit if explicit.is_absolute() else project_root / explicit
        if not (candidate / "train").is_dir() or not (candidate / "test").is_dir():
            raise FileNotFoundError(f"Dataset must contain train/ and test/: {candidate}")
        return candidate.resolve()
    candidates = [project_root / "GOPRO_Large", project_root / "dataset" / "GOPRO_Large"]
    candidates.extend(p for p in project_root.glob("**/GOPRO_Large") if p not in candidates and ".git" not in p.parts)
    valid = [p for p in candidates if (p / "train").is_dir() and (p / "test").is_dir()]
    if not valid:
        raise FileNotFoundError(f"Could not find GOPRO_Large with train/ and test/ beneath {project_root}")
    return max(valid, key=lambda p: sum(1 for _ in p.iterdir())).resolve()


def image_files(folder: Path) -> tuple[list[Path], list[str]]:
    if not folder.is_dir():
        return [], []
    paths = sorted(p for p in folder.iterdir() if p.is_file())
    return [p for p in paths if p.suffix.lower() in IMAGE_EXTENSIONS], [p.name for p in paths if p.suffix.lower() not in IMAGE_EXTENSIONS]


def inspect_image(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"name": path.name, "format": path.suffix.lower().lstrip("."), "ok": False}
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            result.update(ok=True, width=im.width, height=im.height, dimensions=f"{im.width}x{im.height}", mode=im.mode,
                          channels=len(im.getbands()), pil_format=im.format)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def scan_sequence(split: str, sequence_dir: Path) -> dict[str, Any]:
    files: dict[str, list[Path]] = {}
    records: dict[str, dict[str, dict[str, Any]]] = {}
    non_images: dict[str, list[str]] = {}
    duplicates: list[str] = []
    for modality in MODALITIES:
        folder = sequence_dir / modality
        files[modality], non_images[modality] = image_files(folder)
        grouped: dict[str, list[Path]] = defaultdict(list)
        for path in files[modality]:
            grouped[path.stem.casefold()].append(path)
        records[modality] = {}
        for stem, paths in grouped.items():
            if len(paths) > 1:
                duplicates.extend(f"{modality}/{p.name}" for p in paths)
            # A stem is the pairing key; preserve all same-stem files so duplicates
            # cannot silently overwrite one another.
            records[modality][stem] = [inspect_image(path) for path in paths]

    blur_names, sharp_names = set(records["blur"]), set(records["sharp"])
    missing_sharp = sorted(blur_names - sharp_names)
    missing_blur = sorted(sharp_names - blur_names)
    pair_details: list[dict[str, Any]] = []
    mismatches: list[str] = []
    for filename in sorted(blur_names & sharp_names):
        blur_entries, sharp_entries = records["blur"][filename], records["sharp"][filename]
        b, s = blur_entries[0], sharp_entries[0]
        is_valid = len(blur_entries) == len(sharp_entries) == 1 and b["ok"] and s["ok"] and b.get("dimensions") == s.get("dimensions")
        if b["ok"] and s["ok"] and b.get("dimensions") != s.get("dimensions"):
            mismatches.append(f"{filename}: blur={b['dimensions']}, sharp={s['dimensions']}")
        pair_details.append({"filename": filename, "blur_filename": b["name"], "sharp_filename": s["name"], "valid": is_valid})

    all_records = [(m, r) for m in MODALITIES for group in records[m].values() for r in group]
    corrupt = [f"{m}/{r['name']} ({r.get('error', 'unreadable')})" for m, r in all_records if not r["ok"]]
    dims = sorted({r["dimensions"] for _, r in all_records if r["ok"]})
    formats = sorted({r["format"] for _, r in all_records})
    issues = []
    if any(not (sequence_dir / m).is_dir() for m in MODALITIES):
        issues.extend(f"missing folder {m}/" for m in MODALITIES if not (sequence_dir / m).is_dir())
    if missing_blur or missing_sharp:
        issues.append(f"unpaired blur/sharp files ({len(missing_blur) + len(missing_sharp)} filename(s))")
    if corrupt:
        issues.append(f"{len(corrupt)} unreadable image(s)")
    if mismatches:
        issues.append(f"{len(mismatches)} blur/sharp dimension mismatch(es)")
    if duplicates:
        issues.append(f"{len(duplicates)} duplicate stem file(s)")
    return {
        "split": split, "sequence": sequence_dir.name,
        "counts": {m: len(files[m]) for m in MODALITIES},
        "valid_pairs": sum(p["valid"] for p in pair_details),
        "missing_sharp": missing_sharp, "missing_blur": missing_blur,
        "duplicates": sorted(duplicates), "unsupported_files": {m: non_images[m] for m in MODALITIES if non_images[m]},
        "corrupted": corrupt, "dimension_mismatches": mismatches,
        "dimensions": dims, "formats": formats, "issues": issues,
        "images": {m: [r for group in records[m].values() for r in group] for m in MODALITIES},
    }


def summarize(sequences: list[dict[str, Any]]) -> dict[str, Any]:
    resolutions, formats, channels = Counter(), Counter(), Counter()
    result: dict[str, Any] = {
        "sequences": len(sequences), "blur_images": 0, "sharp_images": 0, "gamma_images": 0,
        "valid_pairs": 0, "missing_pairs": 0, "duplicate_files": 0, "corrupted_images": 0,
        "sequences_with_missing_files": 0, "sequences_with_inconsistent_dimensions": 0,
        "resolution_distribution": {}, "format_distribution": {}, "channel_distribution": {},
    }
    for seq in sequences:
        result["blur_images"] += seq["counts"]["blur"]
        result["sharp_images"] += seq["counts"]["sharp"]
        result["gamma_images"] += seq["counts"]["blur_gamma"]
        result["valid_pairs"] += seq["valid_pairs"]
        result["missing_pairs"] += len(seq["missing_blur"]) + len(seq["missing_sharp"])
        result["duplicate_files"] += len(seq["duplicates"])
        result["corrupted_images"] += len(seq["corrupted"])
        result["sequences_with_missing_files"] += bool(seq["missing_blur"] or seq["missing_sharp"] or any("missing folder" in x for x in seq["issues"]))
        result["sequences_with_inconsistent_dimensions"] += bool(seq["dimension_mismatches"])
        for modality in MODALITIES:
            for rec in seq["images"][modality]:
                if rec["ok"]:
                    resolutions[rec["dimensions"]] += 1
                    channels[f"{rec['mode']} ({rec['channels']} channels)"] += 1
                formats[rec["format"] or "unknown"] += 1
    result["resolution_distribution"] = dict(sorted(resolutions.items()))
    result["format_distribution"] = dict(sorted(formats.items()))
    result["channel_distribution"] = dict(sorted(channels.items()))
    total = result["blur_images"] + result["sharp_images"] + result["gamma_images"]
    result["total_images"] = total
    possible = min(result["blur_images"], result["sharp_images"])
    result["valid_pair_percentage"] = round(100 * result["valid_pairs"] / possible, 4) if possible else 0.0
    return result


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def environment() -> dict[str, Any]:
    info: dict[str, Any] = {"python_version": platform.python_version(), "platform": platform.platform(), "pytorch_version": None,
                            "cuda_available": False, "gpu_name": None, "gpu_memory_bytes": None, "note": None}
    try:
        import torch
        info["pytorch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    except ImportError:
        info["note"] = "PyTorch is not installed; CUDA diagnostics unavailable. No packages were installed or changed."
    except Exception as exc:
        info["note"] = f"PyTorch/CUDA diagnostic failed: {type(exc).__name__}: {exc}"
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset", type=Path, help="Optional dataset root; auto-discovered if omitted")
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    try:
        dataset_root = discover_dataset(project_root, args.dataset)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    sequences = {split: [scan_sequence(split, d) for d in sorted((dataset_root / split).iterdir()) if d.is_dir()] for split in ("train", "test")}
    summaries = {split: summarize(items) for split, items in sequences.items()}
    all_sequences = sequences["train"] + sequences["test"]
    overall = summarize(all_sequences)
    reports = project_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        rows = []
        for s in sequences[split]:
            rows.append({"sequence": s["sequence"], **s["counts"], "valid_pairs": s["valid_pairs"],
                         "missing_blur": len(s["missing_blur"]), "missing_sharp": len(s["missing_sharp"]),
                         "duplicates": len(s["duplicates"]), "corrupted": len(s["corrupted"]), "dimension_mismatches": len(s["dimension_mismatches"]),
                         "dimensions": "; ".join(s["dimensions"]), "issues": "; ".join(s["issues"])})
        write_csv(reports / f"{split}_sequences.csv", rows,
                  ["sequence", "blur", "blur_gamma", "sharp", "valid_pairs", "missing_blur", "missing_sharp", "duplicates", "corrupted", "dimension_mismatches", "dimensions", "issues"])
    stats_rows = [{"split": split, "metric": key, "value": json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value}
                  for split, summary in [("train", summaries["train"]), ("test", summaries["test"]), ("all", overall)] for key, value in summary.items()]
    write_csv(reports / "dataset_statistics.csv", stats_rows, ["split", "metric", "value"])
    payload = {"project_root": str(project_root), "dataset_root": str(dataset_root), "train": summaries["train"], "test": summaries["test"],
               "overall": overall, "environment": environment(), "sequences": sequences}
    (reports / "dataset_inspection.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    has_issues = any(s["issues"] or any(s["unsupported_files"].values()) for s in all_sequences)
    missing_structure = any(not (dataset_root / split).is_dir() or summaries[split]["sequences"] == 0 for split in ("train", "test"))
    readiness = "NOT READY" if missing_structure or overall["valid_pairs"] == 0 else "READY WITH WARNINGS" if has_issues else "READY"
    lines = ["# GoPro Dataset Inspection Report", "", "## Project overview", "", "Stage 1 inspection for the NAFNet-SCA image deblurring project. Source images were read only.",
             "", f"- Project: `{project_root}`", f"- Dataset: `{dataset_root}`", "- Primary pairs: `blur/` input to `sharp/` target by matching filename", "- `blur_gamma/` is inventoried separately and excluded from primary pairs.", "",
             "## Dataset structure", "", "```text", f"{dataset_root.name}/", "├── train/ (sequence folders)", "└── test/ (sequence folders)", "```", "",
             "## Split statistics", "", "| Split | Sequences | Blur | Sharp | Gamma | Valid pairs | Missing pairs | Duplicate files | Corrupt images | Valid pair rate |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for split in ("train", "test"):
        x = summaries[split]
        lines.append(f"| {split} | {x['sequences']} | {x['blur_images']} | {x['sharp_images']} | {x['gamma_images']} | {x['valid_pairs']} | {x['missing_pairs']} | {x['duplicate_files']} | {x['corrupted_images']} | {x['valid_pair_percentage']}% |")
    lines += [f"| **All** | {overall['sequences']} | {overall['blur_images']} | {overall['sharp_images']} | {overall['gamma_images']} | {overall['valid_pairs']} | {overall['missing_pairs']} | {overall['duplicate_files']} | {overall['corrupted_images']} | {overall['valid_pair_percentage']}% |", "",
              f"Total images across blur, blur_gamma, and sharp: **{overall['total_images']}**.", "", "## Image pairing validation", "",
              "Pairs require a unique filename match within a sequence, readable images on both sides, and identical dimensions. No sorted-position pairing is used.", "",
              "## Image dimensions and formats", "", f"Resolution distribution (all readable modalities): `{json.dumps(overall['resolution_distribution'])}`", "",
              f"Format distribution: `{json.dumps(overall['format_distribution'])}`", "", f"Channel/mode distribution: `{json.dumps(overall['channel_distribution'])}`", "",
              "## Data quality issues", ""]
    issue_sequences = [s for s in all_sequences if s["issues"] or s["corrupted"] or any(s["unsupported_files"].values())]
    if issue_sequences:
        for s in issue_sequences:
            lines.append(f"### {s['split']}/{s['sequence']}")
            lines.extend(f"- {issue}" for issue in s["issues"])
            for category, vals in (("Missing sharp filenames", s["missing_sharp"]), ("Missing blur filenames", s["missing_blur"]),
                                   ("Dimension mismatches", s["dimension_mismatches"]), ("Duplicate stems", s["duplicates"]), ("Corrupted images", s["corrupted"])):
                if vals:
                    lines.append(f"- {category}: " + ", ".join(vals))
            for modality, vals in s["unsupported_files"].items():
                if vals:
                    lines.append(f"- Non-image/unsupported files in {modality}/ (metadata retained, not counted as images): " + ", ".join(vals))
            lines.append("")
    else:
        lines.append("No pairing, readability, format, or dimension issues were found.\n")
    lines += ["## Final dataset readiness assessment", "", f"**{readiness}**", "", "Readiness is `READY` when all discovered images are readable and pairing/dimensions are consistent; `READY WITH WARNINGS` when non-blocking quality issues are present; `NOT READY` when a split is missing/empty or no valid pairs exist.", "",
              "## Environment", "", f"- Python: {payload['environment']['python_version']}", f"- PyTorch: {payload['environment']['pytorch_version'] or 'not installed'}",
              f"- CUDA available: {payload['environment']['cuda_available']}", f"- GPU: {payload['environment']['gpu_name'] or 'unavailable'}",
              f"- GPU memory: {payload['environment']['gpu_memory_bytes'] or 'unavailable'} bytes", f"- Note: {payload['environment']['note'] or 'none'}", "",
              "## Generated files", "", "- `reports/dataset_statistics.csv`", "- `reports/train_sequences.csv`", "- `reports/test_sequences.csv`", "- `reports/dataset_inspection.json`", ""]
    (reports / "dataset_inspection_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"dataset_root": str(dataset_root), "train": summaries["train"], "test": summaries["test"], "readiness": readiness}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
