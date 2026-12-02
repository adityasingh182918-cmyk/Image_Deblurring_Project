"""Sequential Stage 7C training entrypoint (only run after explicit Stage 7C approval)."""
from __future__ import annotations

import ctypes
import gc
import json
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import replace
from datetime import datetime,timezone
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"results"/"stage7"; OUT.mkdir(parents=True,exist_ok=True)
TRAIN_ROOT=ROOT/"results"/"training"
from src.training.config import MODEL_CONFIGS,load_training_config
from src.training.data import build_train_validation_loaders
from src.training.engine import train_configured_model
from src.training.models import build_model
from src.training.metrics import batch_psnr,batch_ssim


def ram_status():
    class Mem(ctypes.Structure):
        _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong),("ullTotalPhys",ctypes.c_ulonglong),
                  ("ullAvailPhys",ctypes.c_ulonglong),("ullTotalPageFile",ctypes.c_ulonglong),
                  ("ullAvailPageFile",ctypes.c_ulonglong),("ullTotalVirtual",ctypes.c_ulonglong),
                  ("ullAvailVirtual",ctypes.c_ulonglong),("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
    try:
        x=Mem();x.dwLength=ctypes.sizeof(Mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)):
            return {"total_bytes":x.ullTotalPhys,"available_bytes":x.ullAvailPhys,"load_percent":x.dwMemoryLoad}
    except Exception: pass
    return None


def gpu_sample():
    try:
        query="name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw"
        line=subprocess.check_output(["nvidia-smi",f"--query-gpu={query}","--format=csv,noheader,nounits"],
                text=True,timeout=3,stderr=subprocess.DEVNULL).strip().splitlines()[0]
        c=[v.strip() for v in line.split(",")]
        return {"name":c[0],"memory_total_mib":float(c[1]),"memory_used_mib":float(c[2]),
                "utilization_percent":float(c[3]),"temperature_c":float(c[4]),
                "power_w":None if c[5].lower() in ("n/a","[not supported]") else float(c[5])}
    except Exception: return None


class GPUMonitor:
    def __init__(self): self.samples=[]; self.stop_event=threading.Event(); self.thread=None
    def start(self):
        def poll():
            while not self.stop_event.is_set():
                s=gpu_sample()
                if s: self.samples.append({"timestamp_utc":datetime.now(timezone.utc).isoformat(),**s})
                self.stop_event.wait(5.0)
        self.thread=threading.Thread(target=poll,daemon=True); self.thread.start()
    def stop(self):
        self.stop_event.set()
        if self.thread: self.thread.join(timeout=6)
    def summary(self):
        out={}
        for key in ("utilization_percent","memory_used_mib","temperature_c","power_w"):
            values=[x[key] for x in self.samples if x.get(key) is not None]
            if values: out[key]={"min":min(values),"max":max(values),"mean":sum(values)/len(values)}
        return {"sample_count":len(self.samples),"summary":out,"samples":self.samples}


def checkpoint_epoch(path: Path):
    try:
        state=torch.load(path,map_location="cpu",weights_only=False)
        return int(state.get("epoch",0))
    except FileNotFoundError: return 0


def rows_from_log(path: Path):
    if not path.exists(): return []
    out=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip(): out.append(json.loads(line))
    return out


def save_examples(model_name: str, output_dir: Path, val_loader, device):
    from PIL import Image,ImageDraw
    model=build_model(model_name).to(device)
    best=torch.load(output_dir/"best_psnr.pt",map_location="cpu",weights_only=False)
    model.load_state_dict(best["model"],strict=True); model.eval();
    target_dir=output_dir/"validation_examples";target_dir.mkdir(parents=True,exist_ok=True)
    saved=[]
    with torch.inference_mode():
        for index,(blur,sharp) in enumerate(val_loader):
            if index>=8: break
            blur_gpu=blur.to(device,non_blocking=True)
            pred=model(blur_gpu).clamp(0,1).cpu()
            b=blur[0].clamp(0,1); p=pred[0]; s=sharp[0].clamp(0,1)
            arrays=[]
            for tensor in (b,p,s):
                arrays.append((tensor.permute(1,2,0).numpy()*255.0).round().astype("uint8"))
            images=[Image.fromarray(a,"RGB") for a in arrays]
            canvas=Image.new("RGB",(images[0].width*3,images[0].height+28),"white")
            draw=ImageDraw.Draw(canvas)
            for j,(im,label) in enumerate(zip(images,("Blurred input","Best model output","Sharp target"))):
                canvas.paste(im,(j*im.width,28));draw.text((j*im.width+8,6),label,fill="black")
            ds=val_loader.dataset; pair=ds.pairs[index]
            filename=f"{pair.sequence}_{pair.stem}_comparison.png"
            path=target_dir/filename;canvas.save(path);saved.append(str(path))
    del model,best
    return saved


def make_curve(model_name: str, output_dir: Path):
    rows=rows_from_log(output_dir/"metrics.jsonl")
    if not rows:return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs=[r["epoch"] for r in rows]
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    axes[0].plot(epochs,[r["training_loss"] for r in rows],label="train")
    axes[0].plot(epochs,[r["validation_loss"] for r in rows],label="validation");axes[0].set_title("PSNRLoss");axes[0].legend()
    axes[1].plot(epochs,[r["psnr"] for r in rows]);axes[1].set_title("Validation PSNR (dB)")
    axes[2].plot(epochs,[r["ssim"] for r in rows]);axes[2].set_title("Validation SSIM")
    for ax in axes: ax.set_xlabel("Epoch");ax.grid(alpha=.25)
    fig.suptitle(model_name);fig.tight_layout()
    path=output_dir/"training_curves.png";fig.savefig(path,dpi=140,bbox_inches="tight");plt.close(fig)
    return str(path)


def write_report(report):
    (OUT/"stage7c_training_report.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    lines=["# Stage 7C Actual Training Report","",f"Status: **{report['status']}**",f"Started UTC: {report.get('started_utc')}",f"Finished UTC: {report.get('finished_utc','in progress')}","",
        "## Run summary","",f"- Models requested: {', '.join(report['model_order'])}",f"- Official test data used: **No**",f"- CUDA: `{report['environment'].get('gpu_name')}`; runtime `{report['environment'].get('cuda_runtime')}`",f"- Total elapsed: {report.get('total_duration_seconds',0)/3600:.2f} hours", "",
        "## Results","", "| Model | Status | Epochs completed | Best epoch | Best val PSNR | Best val SSIM | Best val loss | Total hours | Peak allocated | Peak reserved |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in report["model_order"]:
        r=report["models"].get(name,{})
        lines.append(f"| {name} | {r.get('status','NOT_STARTED')} | {r.get('epochs_completed',0)} | {r.get('best_epoch','—')} | {r.get('best_validation_psnr','—')} | {r.get('best_validation_ssim','—')} | {r.get('best_validation_loss','—')} | {r.get('duration_seconds',0)/3600:.2f} | {r.get('peak_allocated_gpu_bytes','—')} | {r.get('peak_reserved_gpu_bytes','—')} |")
    lines += ["","## Epoch metrics and artifacts",""]
    for name in report["model_order"]:
        r=report["models"].get(name,{})
        lines += [f"### {name}","",f"- Output: `{r.get('output_dir','—')}`",f"- Epoch log: `{r.get('epoch_log','—')}`",f"- Best checkpoint: `{r.get('best_checkpoint','—')}`",f"- Latest checkpoint: `{r.get('latest_checkpoint','—')}`",f"- Training curve: `{r.get('training_curve','—')}`",f"- Validation examples: {len(r.get('validation_examples',[]))}",""]
        for ep in r.get("epoch_metrics",[]):
            lines.append(f"  - Epoch {ep['epoch']}: train loss {ep['training_loss']:.6f}, val loss {ep['validation_loss']:.6f}, PSNR {ep['psnr']:.4f} dB, SSIM {ep['ssim']:.6f}, LR {ep['learning_rate']:.3g}, {ep['epoch_duration_seconds']/60:.2f} min.")
    lines += ["","## Hardware monitoring","", "```json",json.dumps(report.get("gpu_monitoring",{}).get("summary",{}),indent=2),"```", "", "## Errors / interruptions", ""]
    errors=report.get("errors",[])
    lines += ["None recorded." if not errors else "- "+json.dumps(e,default=str) for e in errors]
    lines += ["","## Quality review and training extension","",report.get("quality_review","Pending: no complete four-model comparison exists."),"",report.get("extension_recommendation","No extension decision was made."),"", "Test split status: **untouched; final test-set evaluation has not been performed.**", ""]
    (OUT/"stage7c_training_report.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; training cancelled")
    model_order=["NAFNet","NAFNet-SA","NAFNet-CA","NAFNet-SCA"]
    device=torch.device("cuda:0")
    report={"stage":"7C","status":"RUNNING","started_utc":datetime.now(timezone.utc).isoformat(),
        "model_order":model_order,"models":{},"errors":[],"environment":{"python":sys.version,
        "pytorch":torch.__version__,"cuda_runtime":torch.version.cuda,"gpu_name":torch.cuda.get_device_name(0),
        "gpu_vram_bytes":torch.cuda.get_device_properties(0).total_memory,"cpu_ram_start":ram_status(),
        "initial_gpu_state":gpu_sample()},"official_test_used":False,"training_updates_are_real":True}
    start_all=time.perf_counter();monitor=GPUMonitor();monitor.start();write_report(report)
    TRAIN_ROOT.mkdir(parents=True,exist_ok=True)
    should_stop=False
    try:
        for name in model_order:
            cfg=load_training_config(name)
            output=TRAIN_ROOT/{"NAFNet":"nafnet","NAFNet-SA":"nafnet_sa","NAFNet-CA":"nafnet_ca","NAFNet-SCA":"nafnet_sca"}[name]
            output.mkdir(parents=True,exist_ok=True)
            values=dict(cfg.values);values["output_root"]="results/training"
            runtime_cfg=replace(cfg,output_dir=output,values=values)
            snapshot={**values,"model_name":name,"model_config_path":str(cfg.model_config_path),"runtime_output_dir":str(output)}
            (output/"training_config_snapshot.json").write_text(json.dumps(snapshot,indent=2,default=str),encoding="utf-8")
            latest=output/"latest.pt"; completed=checkpoint_epoch(latest)
            existing=rows_from_log(output/"metrics.jsonl")
            if completed>=int(values["epochs"]):
                rows=existing
                report["models"][name]={"status":"COMPLETED_ALREADY","epochs_completed":completed,"epoch_metrics":rows,
                    "output_dir":str(output),"epoch_log":str(output/"metrics.jsonl"),"latest_checkpoint":str(latest),
                    "best_checkpoint":str(output/"best_psnr.pt"),"duration_seconds":sum(x.get("epoch_duration_seconds",0) for x in rows)}
                write_report(report);continue
            train_loader,val_loader,generator=build_train_validation_loaders(runtime_cfg)
            report["models"][name]={"status":"RUNNING","epochs_completed":completed,"output_dir":str(output),
                "epoch_log":str(output/"metrics.jsonl"),"latest_checkpoint":str(latest),
                "best_checkpoint":str(output/"best_psnr.pt"),"resume_from":str(latest) if completed else None,
                "duration_seconds":0,"epoch_metrics":existing}
            write_report(report)
            model_started=time.perf_counter()
            try:
                train_configured_model(runtime_cfg,train_loader,val_loader,
                    resume_from=latest if completed else None,extend_schedule=False,device=device)
                all_rows=rows_from_log(output/"metrics.jsonl")
                best=max(all_rows,key=lambda x:x["psnr"])
                curve=make_curve(name,output)
                # Use best validation PSNR checkpoint for visual inspection on held-out validation only.
                visual_model=build_model(name).to(device)
                best_state=torch.load(output/"best_psnr.pt",map_location="cpu",weights_only=False)
                visual_model.load_state_dict(best_state["model"]);visual_model.eval()
                example_dir=output/"validation_examples";example_dir.mkdir(parents=True,exist_ok=True)
                from PIL import Image,ImageDraw
                examples=[]
                with torch.inference_mode():
                    for index,(blur,sharp) in enumerate(val_loader):
                        if index>=8:break
                        pred=visual_model(blur.to(device,non_blocking=True)).clamp(0,1).cpu()[0]
                        ims=[]
                        for tensor in (blur[0].clamp(0,1),pred,sharp[0].clamp(0,1)):
                            arr=(tensor.permute(1,2,0).numpy()*255).round().astype("uint8");ims.append(Image.fromarray(arr,"RGB"))
                        canvas=Image.new("RGB",(ims[0].width*3,ims[0].height+28),"white");draw=ImageDraw.Draw(canvas)
                        for j,(im,label) in enumerate(zip(ims,("Blurred input","Best output","Sharp target"))):
                            canvas.paste(im,(j*im.width,28));draw.text((j*im.width+8,6),label,fill="black")
                        pair=val_loader.dataset.pairs[index];path=example_dir/f"{pair.sequence}_{pair.stem}_comparison.png";canvas.save(path);examples.append(str(path))
                del visual_model,best_state;torch.cuda.empty_cache()
                row={"status":"COMPLETED","epochs_completed":len(all_rows),"best_epoch":best["epoch"],
                    "best_validation_psnr":best["psnr"],"best_validation_ssim":best["ssim"],
                    "best_validation_loss":best["validation_loss"],"best_training_loss":best["training_loss"],
                    "duration_seconds":time.perf_counter()-model_started,"epoch_metrics":all_rows,
                    "peak_allocated_gpu_bytes":max(x.get("peak_allocated_gpu_bytes",0) for x in all_rows),
                    "peak_reserved_gpu_bytes":max(x.get("peak_reserved_gpu_bytes",0) for x in all_rows),
                    "output_dir":str(output),"epoch_log":str(output/"metrics.jsonl"),
                    "learning_rate_history":str(output/"learning_rate_history.json"),
                    "best_checkpoint":str(output/"best_psnr.pt"),"latest_checkpoint":str(latest),
                    "training_curve":curve,"validation_examples":examples}
                report["models"][name]=row
                del train_loader,val_loader,generator
                gc.collect();torch.cuda.empty_cache()
                print(f"Completed {name}: best epoch {best['epoch']}, PSNR {best['psnr']:.4f}, SSIM {best['ssim']:.5f}",flush=True)
                write_report(report)
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                report["models"][name].update({"status":"OOM_STOPPED","epochs_completed":checkpoint_epoch(latest),"duration_seconds":time.perf_counter()-model_started})
                report["errors"].append({"model":name,"type":"CUDA OOM","message":str(e),"resume_checkpoint":str(latest) if latest.exists() else None,
                    "action":"Stopped sequential run; configuration was not changed. Resume only after reviewing the OOM."})
                should_stop=True;write_report(report);break
            except KeyboardInterrupt:
                report["models"][name].update({"status":"INTERRUPTED","epochs_completed":checkpoint_epoch(latest),"duration_seconds":time.perf_counter()-model_started})
                report["errors"].append({"model":name,"type":"KeyboardInterrupt","resume_checkpoint":str(latest) if latest.exists() else None})
                should_stop=True;write_report(report);break
            except Exception as e:
                report["models"][name].update({"status":"FAILED","epochs_completed":checkpoint_epoch(latest),"duration_seconds":time.perf_counter()-model_started})
                report["errors"].append({"model":name,"type":type(e).__name__,"message":repr(e),"traceback":traceback.format_exc(),
                    "resume_checkpoint":str(latest) if latest.exists() else None})
                should_stop=True;write_report(report);break
            finally:
                try: del train_loader,val_loader,generator
                except UnboundLocalError: pass
                gc.collect();torch.cuda.empty_cache()
    finally:
        monitor.stop()
        report["finished_utc"]=datetime.now(timezone.utc).isoformat()
        report["total_duration_seconds"]=time.perf_counter()-start_all
        report["cpu_ram_end"]=ram_status()
        report["gpu_monitoring"]=monitor.summary()
        report["final_gpu_state"]=gpu_sample()
        statuses=[report["models"].get(n,{}).get("status","NOT_STARTED") for n in model_order]
        report["status"]="COMPLETED" if all(s in ("COMPLETED","COMPLETED_ALREADY") for s in statuses) else ("STOPPED" if should_stop else "PARTIAL")
        completed=[(n,r) for n,r in report["models"].items() if r.get("status") in ("COMPLETED","COMPLETED_ALREADY") and "best_validation_psnr" in r]
        if len(completed)==4:
            winner=max(completed,key=lambda x:x[1]["best_validation_psnr"])
            report["quality_review"]="Four-model validation comparison is available. Highest single best validation PSNR was "+winner[0]+f" ({winner[1]['best_validation_psnr']:.4f} dB, SSIM {winner[1]['best_validation_ssim']:.6f}); this is a validation-only observation, not final test-set performance. Review the saved curves and comparison images for overfitting/artifacts."
            report["extension_recommendation"]="Do not extend automatically. Review all validation curves and decide whether an equal extension for all models is warranted; if approved, resume from latest checkpoints with explicit scheduler extension."
        else:
            report["quality_review"]="Incomplete four-model results; compare only after all initial runs complete."
            report["extension_recommendation"]="No extension recommendation until all four initial runs finish and validation curves are reviewed."
        write_report(report)
    return 0 if report["status"]=="COMPLETED" else 1


if __name__=="__main__":
    raise SystemExit(main())
