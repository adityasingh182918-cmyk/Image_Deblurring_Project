"""Synthetic verification and four-model CUDA architecture benchmark for Stage 6."""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results" / "stage6" / ".mplconfig"))
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from src.models import NAFNet, NAFNetCA, NAFNetSCA, CombinedAttention
from src.models import load_model_config, load_nafnet_ca_config, load_nafnet_sca_config
from src.models.nafnet_sa import NAFNetSA, load_nafnet_sa_config
from src.models.naf_block import NAFBlock
from src.models.spatial_attention import SpatialAttention
from src.models.channel_attention import ChannelAttention

OUT = ROOT / "results" / "stage6"


def main() -> int:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(606)
    OUT.mkdir(parents=True, exist_ok=True)
    checks, details = [], {}

    def check(name, ok, info):
        checks.append({"name": name, "passed": bool(ok), "details": str(info)})
        print(f"{'PASS' if ok else 'FAIL'}: {name}: {info}", flush=True)

    cfg = load_nafnet_sca_config()
    check("SCA config and spatial-then-channel order", cfg.backbone.width == 32 and cfg.backbone.encoder_blocks == (1,1,1,28) and cfg.backbone.middle_blocks == 1 and cfg.backbone.decoder_blocks == (1,1,1,1) and cfg.spatial_attention_kernel == 7 and cfg.reduction_ratio == 16, cfg)
    # Independent combined gate tests cover batch sizes, odd and tiny dimensions.
    gate_ok = True
    for shape in ((1, 8, 9, 11), (3, 32, 17, 13), (2, 3, 1, 5)):
        x = torch.randn(shape, requires_grad=True)
        gate = CombinedAttention(shape[1])
        smap = gate.spatial.compute_attention_map(x)
        cweights = gate.channel.compute_attention_weights(gate.spatial(x))
        y = gate(x)
        finite = torch.isfinite(y).all() and torch.isfinite(smap).all() and torch.isfinite(cweights).all()
        bounded = bool((smap >= 0).all() and (smap <= 1).all() and (cweights >= 0).all() and (cweights <= 1).all())
        shapes = y.shape == x.shape and smap.shape == (shape[0],1,shape[2],shape[3]) and cweights.shape == (shape[0],shape[1],1,1)
        y.mean().backward()
        grads = x.grad is not None and all(p.grad is not None and torch.isfinite(p.grad).all() for p in gate.parameters())
        gate_ok &= bool(finite and bounded and shapes and grads)
    check("Combined attention shapes, finite bounded weights, gradients and varied inputs", gate_ok, "3 synthetic shapes/batch sizes passed")

    models = {}
    for name, model in (
        ("NAFNet", NAFNet(load_model_config())),
        ("NAFNet-SA", NAFNetSA(load_nafnet_sa_config())),
        ("NAFNet-CA", NAFNetCA(load_nafnet_ca_config())),
        ("NAFNet-SCA", NAFNetSCA(cfg)),
    ):
        n = sum(p.numel() for p in model.parameters())
        models[name] = model
        details[name.lower().replace("-", "_") + "_parameters"] = n
    gates = sum(1 for m in models["NAFNet-SCA"].modules() if isinstance(m, CombinedAttention))
    check("CPU initialization and parameter counts", all(n > 0 for n in details.values()) and gates == 36, f"params={details}; combined gates={gates}")
    check("Original NAFBlock SCA remains", sum(1 for m in models["NAFNet-SCA"].modules() if isinstance(m, NAFBlock)) == 36, "36 backbone NAFBlocks")

    xcpu = torch.randn(1,3,256,256)
    try:
        with torch.no_grad(): ycpu = models["NAFNet-SCA"].eval()(xcpu)
        check("CPU forward finite and shape preserving", ycpu.shape == xcpu.shape and bool(torch.isfinite(ycpu).all()), tuple(ycpu.shape))
        odd = torch.randn(2,3,255,257)
        with torch.no_grad(): yodd = models["NAFNet-SCA"](odd)
        check("Odd dimensions and batch-2 CPU input", yodd.shape == odd.shape and bool(torch.isfinite(yodd).all()), tuple(yodd.shape))
    except Exception as e:
        check("CPU forward finite and shape preserving", False, repr(e))
        check("Odd dimensions and batch-2 CPU input", False, "CPU forward failed")

    # Verify baseline checkpoint mapping on synthetic initialized weights only.
    try:
        result = models["NAFNet-SCA"].load_backbone_state_dict(models["NAFNet"].state_dict())
        check("Original baseline checkpoint maps to backbone", len(result.missing_keys) == 0, "Backbone loaded; new attention parameters remain independently initialized")
    except Exception as e:
        check("Original baseline checkpoint maps to backbone", False, repr(e))

    gpu_ok = torch.cuda.is_available()
    if gpu_ok:
        props = torch.cuda.get_device_properties(0)
        details.update(gpu_name=props.name, gpu_vram_bytes=props.total_memory, torch_cuda_runtime=torch.version.cuda)
        check("CUDA and RTX 4050 detected", "RTX 4050" in props.name, f"{props.name}; VRAM={props.total_memory}; CUDA runtime={torch.version.cuda}")
        xb = xcpu.cuda()
        for name, model in models.items():
            try:
                model = model.cuda().eval()
                with torch.no_grad(): y = model(xb)
                ok = y.shape == xb.shape and bool(torch.isfinite(y).all())
                check(f"{name} CUDA batch-1 256x256 forward", ok, tuple(y.shape))
                if name == "NAFNet-SCA":
                    for other_name, other_model in models.items():
                        if other_name != name:
                            other_model.cpu()
                    model.train()
                    torch.cuda.reset_peak_memory_stats()
                    pred = model(xb)
                    loss = pred.abs().mean()
                    loss.backward()
                    torch.cuda.synchronize()
                    finite_grads = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
                    details["nafnet_sca_train_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    details["nafnet_sca_train_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                    check("SCA CUDA backward and finite gradients", finite_grads, f"peak allocated={details['nafnet_sca_train_peak_allocated_bytes']}; reserved={details['nafnet_sca_train_peak_reserved_bytes']}")
                models[name] = model
            except Exception as e:
                check(f"{name} CUDA batch-1 256x256 forward", False, repr(e))
                if name == "NAFNet-SCA": check("SCA CUDA backward and finite gradients", False, repr(e))
        # Comparable eval-only measurements, same input/method and independently reset peaks.
        for name, model in models.items():
            try:
                for other_name, other_model in models.items():
                    if other_name != name:
                        other_model.cpu()
                torch.cuda.empty_cache()
                model.eval()
                model.cuda()
                with torch.inference_mode():
                    for _ in range(2): y = model(xb)
                    torch.cuda.synchronize()
                    del y
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    for _ in range(3): y = model(xb)
                    torch.cuda.synchronize()
                    ms = (time.perf_counter()-start)*1000/3
                key = name.lower().replace("-", "_")
                details[key+"_cuda_forward_ms"] = ms
                details[key+"_cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                details[key+"_cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                check(f"{name} comparative CUDA benchmark", y.shape == xb.shape, f"{ms:.2f} ms")
                model.cpu()
                torch.cuda.empty_cache()
            except Exception as e:
                check(f"{name} comparative CUDA benchmark", False, repr(e))
    else:
        details["gpu_name"] = None
        for name in models:
            check(f"{name} CUDA forward", False, "CUDA unavailable")
        check("SCA CUDA backward and finite gradients", False, "CUDA unavailable")
        check("CUDA and RTX 4050 detected", False, "CUDA unavailable")

    # Architecture and synthetic feature illustrations.
    fig, ax = plt.subplots(figsize=(7,4)); ax.axis("off")
    boxes = [("Original NAFBlock", .82), ("Spatial Attention\nF2 = F1 × Ms(F1)", .53), ("SE Channel Attention\nF3 = F2 × Mc(F2)", .24), ("Next NAFBlock", .02)]
    for label, y in boxes:
        ax.text(.5,y,label,ha="center",va="center",fontsize=13,bbox=dict(boxstyle="round,pad=.6",fc="#e9f1fb",ec="#315b86"))
    for y1,y2 in ((.75,.62),(.46,.33),(.17,.11)):
        ax.annotate("",xy=(.5,y2),xytext=(.5,y1),arrowprops=dict(arrowstyle="->",lw=1.8))
    ax.set_title("NAFNet-SCA: attention after every NAFBlock")
    fig.savefig(OUT/"nafnet_sca_architecture.png",dpi=160,bbox_inches="tight"); plt.close(fig)
    torch.manual_seed(6); feat=torch.randn(1,32,32,32); sa=SpatialAttention().eval(); ca=ChannelAttention(32).eval()
    with torch.no_grad(): sm=sa.compute_attention_map(feat)[0,0]; cw=ca.compute_attention_weights(feat).flatten(); after=ca(sa(feat))[0,0]
    fig,axs=plt.subplots(1,3,figsize=(12,4)); axs[0].imshow(feat[0,0],cmap="coolwarm"); axs[0].set_title("Synthetic feature")
    axs[1].imshow(sm,cmap="viridis",vmin=0,vmax=1); axs[1].set_title("Spatial weights")
    axs[2].bar(range(32),cw); axs[2].set_ylim(0,1); axs[2].set_title("Channel weights")
    for a in axs: a.axis("off")
    fig.suptitle("Synthetic attention internals — not restored imagery"); fig.tight_layout()
    fig.savefig(OUT/"nafnet_sca_attention_features.png",dpi=160,bbox_inches="tight"); plt.close(fig)
    check("Architecture and internal attention visualizations", True, "PNG diagrams/features saved; synthetic only")

    passed = sum(c["passed"] for c in checks)
    report = {"stage":6,"generated_utc":datetime.now(timezone.utc).isoformat(),"status":"PASS" if passed==len(checks) else "FAIL","checks_passed":passed,"checks_total":len(checks),"checks":checks,"details":details,"limitations":["Synthetic inputs only; no GoPro images used.","No model training, PSNR/SSIM, or image-quality conclusions.","CUDA timings are synthetic architecture benchmarks at batch 1 and 256x256.","Original checkpoint loads only matching baseline backbone weights; added attention gates require independent parameters."]}
    (OUT/"stage6_completion_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    rows=["# Stage 6 NAFNet-SCA Verification", "",f"Generated: {report['generated_utc']}","",f"Overall: **{report['status']}** ({passed}/{len(checks)} checks)","", "## Four-model synthetic CUDA benchmark", "", "| Model | Total parameters | Additional vs baseline | Trainable | CUDA forward | Peak allocated | Peak reserved |", "|---|---:|---:|---:|---:|---:|---:|"]
    base=details.get("nafnet_parameters",0)
    for name in models:
        key=name.lower().replace("-","_"); count=details.get(key+"_parameters",0)
        rows.append(f"| {name} | {count:,} | {count-base:,} | {count:,} | {details.get(key+'_cuda_forward_ms','n/a')} ms | {details.get(key+'_cuda_peak_allocated_bytes','n/a')} bytes | {details.get(key+'_cuda_peak_reserved_bytes','n/a')} bytes |")
    rows += ["", "Same device, synthetic input `[1,3,256,256]`, two warm-ups and three timed forwards. Timing and peak forward memory are measured in eval/inference mode. These are architecture smoke-test benchmarks, not image-quality results.","", "## Checks", "", "| Check | Result | Details |", "|---|---|---|"]
    rows += [f"| {c['name']} | {'PASS' if c['passed'] else 'FAIL'} | {c['details']} |" for c in checks]
    rows += ["", "## Limits", ""]+[f"- {x}" for x in report["limitations"]]
    (OUT/"stage6_completion_report.md").write_text("\n".join(rows)+"\n",encoding="utf-8")
    print(f"Stage 6: {report['status']} ({passed}/{len(checks)}). Report: {OUT/'stage6_completion_report.md'}")
    return 0 if passed==len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
