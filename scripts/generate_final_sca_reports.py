"""Generate charts and Stage 7C reports from saved NAFNet-SCA run artifacts."""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results/training/experiments/nafnet_sca_final_20261120_run02"
STAGE7 = ROOT / "results/stage7"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def save_curve(path: Path, title: str, ylabel: str, series: list[tuple[str, list[int], list[float]]]) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for label, epochs, values in series:
        if epochs:
            ax.plot(epochs, values, marker="o", linewidth=1.8, markersize=4, label=label)
    ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
    ax.grid(True, alpha=0.25)
    if len(series) > 1:
        ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    metrics = read_jsonl(EXP / "logs/metrics.jsonl")
    if not metrics:
        raise RuntimeError("No completed epoch metrics are available")
    report_path = EXP / "training_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    resources = read_jsonl(EXP / "logs/resource_monitor.jsonl")
    plot_dir = EXP / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    epoch_ids = [int(row["epoch"]) for row in metrics]
    training = [float(row["training_loss"]) for row in metrics]
    quick_metrics = [(int(r["epoch"]), r["quick_validation"])
                     for r in metrics if r.get("quick_validation")]
    quick = [(epoch, float(values["validation_loss"])) for epoch, values in quick_metrics]
    full_metrics = [(int(r["epoch"]), r["full_validation"])
                    for r in metrics if r.get("full_validation")]
    full_loss = [(epoch, float(values["validation_loss"])) for epoch, values in full_metrics]
    qpsnr = [(int(r["epoch"]), float(r["quick_validation"]["psnr"]))
             for r in metrics if r.get("quick_validation")]
    fpsnr = [(int(r["epoch"]), float(r["full_validation"]["psnr"]))
             for r in metrics if r.get("full_validation")]
    qssim = [(int(r["epoch"]), float(r["quick_validation"]["ssim"]))
             for r in metrics if r.get("quick_validation")]
    fssim = [(int(r["epoch"]), float(r["full_validation"]["ssim"]))
             for r in metrics if r.get("full_validation")]
    save_curve(plot_dir / "training_loss.png", "NAFNet-SCA Training Loss", "PSNRLoss",
               [("Training", epoch_ids, training)])
    save_curve(plot_dir / "validation_loss.png", "Validation Loss (quick subset vs full split)", "PSNRLoss",
             [("Quick subset (16)", [e for e, _ in quick], [v for _, v in quick]),
                ("Full validation (378)", [e for e, _ in full_loss], [v for _, v in full_loss])])
    save_curve(plot_dir / "validation_psnr.png", "Validation PSNR", "PSNR (dB)",
             [("Quick subset (16)", [e for e, _ in qpsnr], [v for _, v in qpsnr]),
                ("Full validation (378)", [e for e, _ in fpsnr], [v for _, v in fpsnr])])
    save_curve(plot_dir / "validation_ssim.png", "Validation SSIM", "SSIM",
               [("Quick subset (16)", [e for e, _ in qssim], [v for _, v in qssim]),
                ("Full validation (378)", [e for e, _ in fssim], [v for _, v in fssim])])

    best_full = max((r for r in metrics if r.get("full_validation")),
                    key=lambda r: r["full_validation"]["psnr"], default=None)
    durations = [float(r.get("epoch_duration_seconds", 0)) for r in metrics]
    gpu = [r.get("gpu", {}) for r in resources if isinstance(r.get("gpu"), dict)]
    ram = [r.get("ram", {}) for r in resources if isinstance(r.get("ram"), dict)]
    util = [x["utilization_percent"] for x in gpu if isinstance(x.get("utilization_percent"), (int, float))]
    vram = [x["memory_used_mib"] for x in gpu if isinstance(x.get("memory_used_mib"), (int, float))]
    temps = [x["temperature_c"] for x in gpu if isinstance(x.get("temperature_c"), (int, float))]
    powers = [x["power_w"] for x in gpu if isinstance(x.get("power_w"), (int, float))]
    available = [x["available_bytes"] / 2**30 for x in ram if isinstance(x.get("available_bytes"), (int, float))]
    memory_summary = {
        "samples": len(resources), "gpu_utilization_mean_percent": statistics.mean(util) if util else None,
        "gpu_utilization_peak_percent": max(util) if util else None,
        "vram_mean_mib": statistics.mean(vram) if vram else None,
        "vram_peak_mib": max(vram) if vram else None,
        "gpu_temperature_peak_c": max(temps) if temps else None,
        "gpu_power_mean_w": statistics.mean(powers) if powers else None,
        "available_ram_min_gib": min(available) if available else None,
        "available_ram_mean_gib": statistics.mean(available) if available else None,
        "raw_samples": str((EXP / "logs/resource_monitor.jsonl").relative_to(ROOT)),
    }
    gpu_report = {
        "samples": len(resources), "utilization_mean_percent": memory_summary["gpu_utilization_mean_percent"],
        "utilization_peak_percent": memory_summary["gpu_utilization_peak_percent"],
        "temperature_peak_c": memory_summary["gpu_temperature_peak_c"],
        "power_mean_w": memory_summary["gpu_power_mean_w"],
        "raw_samples": memory_summary["raw_samples"],
    }
    ram_report = {
        "samples": len(resources), "available_min_gib": memory_summary["available_ram_min_gib"],
        "available_mean_gib": memory_summary["available_ram_mean_gib"],
        "vram_mean_mib": memory_summary["vram_mean_mib"],
        "vram_peak_mib": memory_summary["vram_peak_mib"],
        "raw_samples": memory_summary["raw_samples"],
    }
    (STAGE7 / "final_gpu_utilization_report.json").write_text(json.dumps(gpu_report, indent=2), encoding="utf-8")
    (STAGE7 / "final_memory_utilization_report.json").write_text(json.dumps(ram_report, indent=2), encoding="utf-8")
    (STAGE7 / "final_gpu_utilization_report.md").write_text(
        "# GPU Utilization Report\n\n"
        f"Samples: {gpu_report['samples']}\n\n"
        f"Mean utilization: {gpu_report['utilization_mean_percent']}%\n\n"
        f"Peak utilization: {gpu_report['utilization_peak_percent']}%\n\n"
        f"Peak temperature: {gpu_report['temperature_peak_c']} °C\n\n"
        f"Mean power draw: {gpu_report['power_mean_w']} W\n\n"
        f"Raw samples: `{gpu_report['raw_samples']}`\n", encoding="utf-8")
    (STAGE7 / "final_memory_utilization_report.md").write_text(
        "# Memory Utilization Report\n\n"
        f"Samples: {ram_report['samples']}\n\n"
        f"Minimum available RAM: {ram_report['available_min_gib']} GiB\n\n"
        f"Mean available RAM: {ram_report['available_mean_gib']} GiB\n\n"
        f"Mean GPU VRAM use: {ram_report['vram_mean_mib']} MiB\n\n"
        f"Peak GPU VRAM use: {ram_report['vram_peak_mib']} MiB\n\n"
        f"Raw samples: `{ram_report['raw_samples']}`\n", encoding="utf-8")
    (STAGE7 / "final_gpu_memory_report.json").write_text(json.dumps(memory_summary, indent=2), encoding="utf-8")
    gpu_memory_md = ["# GPU and Memory Utilization Summary", "",
                     f"Samples: {memory_summary['samples']}",
                     f"Mean GPU utilization: {memory_summary['gpu_utilization_mean_percent']}",
                     f"Peak GPU utilization: {memory_summary['gpu_utilization_peak_percent']}",
                     f"Mean VRAM used (MiB): {memory_summary['vram_mean_mib']}",
                     f"Peak VRAM used (MiB): {memory_summary['vram_peak_mib']}",
                     f"Peak GPU temperature (°C): {memory_summary['gpu_temperature_peak_c']}",
                     f"Mean GPU power (W): {memory_summary['gpu_power_mean_w']}",
                     f"Minimum available RAM (GiB): {memory_summary['available_ram_min_gib']}",
                     f"Mean available RAM (GiB): {memory_summary['available_ram_mean_gib']}",
                     f"Raw samples: `{memory_summary['raw_samples']}`", ""]
    (STAGE7 / "final_gpu_memory_report.md").write_text("\n".join(gpu_memory_md), encoding="utf-8")
    telemetry = [r for r in resources if r.get("gpu") and r.get("ram") and r.get("utc")]
    if telemetry:
        times = [datetime.fromisoformat(r["utc"]) for r in telemetry]
        fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
        ax.plot(times, [r["gpu"].get("utilization_percent", float("nan")) for r in telemetry], color="tab:blue", linewidth=1)
        ax.set(title="GPU Utilization During Training", ylabel="GPU utilization (%)", xlabel="Time", ylim=(0, 105))
        ax.grid(True, alpha=0.25)
        fig.savefig(plot_dir / "gpu_utilization.png", dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
        ram_gib = [r["ram"].get("available_bytes", 0) / 2**30 for r in telemetry]
        vram_gib = [r["gpu"].get("memory_used_mib", 0) / 1024 for r in telemetry]
        ax.plot(times, ram_gib, color="tab:green", linewidth=1, label="Available system RAM")
        ax.set(title="System RAM and GPU VRAM During Training", ylabel="Available RAM (GiB)", xlabel="Time")
        ax2 = ax.twinx()
        ax2.plot(times, vram_gib, color="tab:red", linewidth=1, label="GPU VRAM used")
        ax2.set_ylabel("GPU VRAM used (GiB)")
        ax.grid(True, alpha=0.25)
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles1 + handles2, labels1 + labels2, loc="best")
        fig.savefig(plot_dir / "memory_utilization.png", dpi=160)
        plt.close(fig)

    training_report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": report.get("experiment_id", EXP.name),
        "status": report.get("status", "UNKNOWN"),
        "epochs_target": report.get("epochs_target", 30),
        "epochs_completed": len(metrics),
        "training_pairs_per_epoch": 1725,
        "validation_pairs": 378,
        "official_test_used": False,
        "training_seconds_sum_completed_epochs": sum(durations),
        "training_configuration": {k: report.get(k) for k in ("batch_size", "patch_size", "precision", "device")},
        "epochs": metrics,
        "best_full_validation": None if best_full is None else {
            "epoch": best_full["epoch"], **best_full["full_validation"]},
        "quick_validation_is_not_full_validation": True,
        "plots": {p.stem: str(p.relative_to(ROOT)) for p in plot_dir.glob("*.png")},
        "gpu_memory_summary": memory_summary,
    }
    out_json = STAGE7 / "final_nafnet_sca_training_report.json"
    out_json.write_text(json.dumps(training_report, indent=2), encoding="utf-8")
    lines = ["# Final NAFNet-SCA Training Report", "",
             f"Status: **{training_report['status']}**",
             f"Completed epochs: **{len(metrics)}/{training_report['epochs_target']}**",
             f"Training seconds across completed epochs: **{sum(durations):.1f}**",
             "Official test split used: **No**", "",
             "Quick validation covers 16 deterministic images; full validation covers all 378 images at scheduled milestone epochs. Quick results do not choose the best full-validation checkpoint.", "",
             "| Epoch | Train loss | Quick PSNR | Quick SSIM | Full PSNR | Full SSIM | Minutes |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in metrics:
        q, f = row.get("quick_validation") or {}, row.get("full_validation") or {}
        lines.append(f"| {row['epoch']} | {row['training_loss']:.6f} | {q.get('psnr', float('nan')):.4f} | {q.get('ssim', float('nan')):.6f} | "
                     f"{f.get('psnr', float('nan')):.4f} | {f.get('ssim', float('nan')):.6f} | {row.get('epoch_duration_seconds', 0)/60:.2f} |")
    if best_full:
        m = best_full["full_validation"]
        lines += ["", f"Best full-validation checkpoint epoch: **{best_full['epoch']}**",
                  f"PSNR: **{m['psnr']:.4f} dB** · SSIM: **{m['ssim']:.6f}** · loss: **{m['validation_loss']:.6f}**"]
    else:
        lines += ["", "No full-validation metrics have been recorded yet; only quick-subset monitoring is available."]
    lines += ["", "## Artifacts", ""]
    lines.extend(f"- `{path.relative_to(ROOT)}`" for path in sorted(plot_dir.glob("*.png")))
    lines += [f"- `{(STAGE7 / 'final_gpu_memory_report.md').relative_to(ROOT)}`", ""]
    (STAGE7 / "final_nafnet_sca_training_report.md").write_text("\n".join(lines), encoding="utf-8")

    validation_report = {"experiment_id": EXP.name, "official_test_used": False,
                         "validation_pairs": 378,
                         "quick_metrics": [{"epoch": e, **values} for e, values in quick_metrics],
                         "full_metrics": [{"epoch": e, **values} for e, values in full_metrics],
                         "best_full_validation_epoch": None if best_full is None else best_full["epoch"],
                         "best_full_validation_psnr": None if best_full is None else best_full["full_validation"]["psnr"],
                         "plots": ["validation_loss.png", "validation_psnr.png", "validation_ssim.png"]}
    (STAGE7 / "final_nafnet_sca_validation_report.json").write_text(json.dumps(validation_report, indent=2), encoding="utf-8")
    (STAGE7 / "final_nafnet_sca_validation_report.md").write_text(
        "# Final NAFNet-SCA Validation Report\n\n"
        "Quick-subset metrics (16 fixed validation images) are monitoring-only. Full validation reports use all 378 images at scheduled epochs. The official test split was not used.\n\n"
        + "## Full validation\n\n| Epoch | Loss | PSNR (dB) | SSIM | Images |\n|---:|---:|---:|---:|---:|\n"
        + "\n".join(f"| {e} | {v['validation_loss']:.6f} | {v['psnr']:.4f} | {v['ssim']:.6f} | {v['images']} |" for e, v in full_metrics)
        + "\n\n## Quick validation (16 images; not full split)\n\n| Epoch | Loss | PSNR (dB) | SSIM | Images |\n|---:|---:|---:|---:|---:|\n"
        + "\n".join(f"| {e} | {v['validation_loss']:.6f} | {v['psnr']:.4f} | {v['ssim']:.6f} | {v['images']} |" for e, v in quick_metrics)
        + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
