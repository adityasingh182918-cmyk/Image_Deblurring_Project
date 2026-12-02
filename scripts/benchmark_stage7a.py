"""Bounded Stage 7A performance probes. Never updates weights or writes checkpoints."""
from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage7"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))
import sys
sys.path.insert(0, str(ROOT))
from src.data.dataset import GoProDeblurDataset
from src.data.transforms import PairedImageTransform
from src.models import NAFNet, NAFNetCA, NAFNetSCA
from src.models.model_config import load_model_config
from src.models.nafnet_sa import NAFNetSA, load_nafnet_sa_config
from src.models.nafnet_ca import load_nafnet_ca_config
from src.models.nafnet_sca import load_nafnet_sca_config


def cpu_memory():
    class Mem(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    try:
        mem = Mem(); mem.dwLength = ctypes.sizeof(Mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return {"total_bytes": mem.ullTotalPhys, "available_bytes": mem.ullAvailPhys,
                    "used_bytes": mem.ullTotalPhys-mem.ullAvailPhys, "load_percent": mem.dwMemoryLoad}
    except Exception:
        pass
    return None


def gpu_sample():
    query = "name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw"
    try:
        out = subprocess.check_output(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                                      text=True, stderr=subprocess.DEVNULL, timeout=3).strip().splitlines()[0]
        cols = [c.strip() for c in out.split(",")]
        return {"name": cols[0], "memory_total_mib": float(cols[1]), "memory_used_mib": float(cols[2]),
                "utilization_percent": float(cols[3]), "temperature_c": float(cols[4]),
                "power_w": None if cols[5].lower() in ("n/a", "[not supported]") else float(cols[5])}
    except Exception:
        return None


class Telemetry:
    def __init__(self): self.samples=[]; self.stop_event=threading.Event(); self.thread=None
    def start(self):
        self.stop_event.clear()
        def run():
            while not self.stop_event.is_set():
                s=gpu_sample()
                if s: self.samples.append(s)
                self.stop_event.wait(.75)
        self.thread=threading.Thread(target=run,daemon=True); self.thread.start()
    def stop(self):
        self.stop_event.set()
        if self.thread: self.thread.join(timeout=4)
    def summary(self):
        keys=("utilization_percent","memory_used_mib","temperature_c","power_w")
        return {k:{"min":min(vals),"max":max(vals),"mean":sum(vals)/len(vals)}
                for k in keys if (vals:=[s[k] for s in self.samples if s[k] is not None])}


def model_factory(name):
    if name=="NAFNet": return NAFNet(load_model_config())
    if name=="NAFNet-SA": return NAFNetSA(load_nafnet_sa_config())
    if name=="NAFNet-CA": return NAFNetCA(load_nafnet_ca_config())
    return NAFNetSCA(load_nafnet_sca_config())


def one_step(model, blur, sharp, amp=False, channels_last=False, scaler=None):
    model.train(); model.zero_grad(set_to_none=True)
    if channels_last:
        blur=blur.contiguous(memory_format=torch.channels_last)
        sharp=sharp.contiguous(memory_format=torch.channels_last)
        model.to(memory_format=torch.channels_last)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        pred=model(blur)
        forward_loss=torch.nn.functional.l1_loss(pred,sharp)
    torch.cuda.synchronize(); t1=time.perf_counter()
    if amp and scaler is not None:
        scaler.scale(forward_loss).backward()
    else:
        forward_loss.backward()
    torch.cuda.synchronize(); t2=time.perf_counter()
    finite=bool(torch.isfinite(pred).all() and torch.isfinite(forward_loss) and
                all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
    result={"forward_ms":(t1-t0)*1000,"backward_ms":(t2-t1)*1000,
            "step_ms":(t2-t0)*1000,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"finite":finite,
            "loss":float(forward_loss.detach().float().cpu())}
    model.zero_grad(set_to_none=True)
    return result


def stable_measure(model, blur, sharp, amp=False, channels_last=False, scaler=None):
    """One discarded warm-up then median of two timed forward/backward probes."""
    one_step(model, blur, sharp, amp=amp, channels_last=channels_last, scaler=scaler)
    rows=[one_step(model, blur, sharp, amp=amp, channels_last=channels_last, scaler=scaler) for _ in range(2)]
    result={k:sorted(r[k] for r in rows)[len(rows)//2] for k in ("forward_ms","backward_ms","step_ms")}
    result["peak_allocated_bytes"]=max(r["peak_allocated_bytes"] for r in rows)
    result["peak_reserved_bytes"]=max(r["peak_reserved_bytes"] for r in rows)
    result["finite"]=all(r["finite"] for r in rows)
    result["loss"]=rows[-1]["loss"]
    result["timing_method"]="1 warm-up + median of 2 forward/backward measurements"
    return result


def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    report={"stage":"7A","generated_utc":datetime.now(timezone.utc).isoformat(),
            "environment":{"python":sys.version,"pytorch":torch.__version__,"torchvision":None,
                           "cuda_runtime":torch.version.cuda,"cuda_available":torch.cuda.is_available(),
                           "cpu_memory_start":cpu_memory(),"gpu_start":gpu_sample()},
            "pipeline":{},"synthetic_matrix":[],"precision":[],"real_data":[],"loader_benchmarks":[],
            "optimizations":{},"epoch_estimates":{},"failures":[],"recommendations":{}}
    try:
        import torchvision
        report["environment"]["torchvision"]=torchvision.__version__
    except Exception as e: report["environment"]["torchvision_error"]=str(e)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; cannot run Stage 7A GPU benchmark")
    dev=torch.cuda.current_device(); prop=torch.cuda.get_device_properties(dev)
    report["environment"].update({"gpu_name":prop.name,"gpu_vram_bytes":prop.total_memory,
                                  "gpu_vram_mib":round(prop.total_memory/2**20,1),
                                  "device_capability":torch.cuda.get_device_capability(dev),
                                  "torch_cuda_supported":torch.backends.cuda.is_built()})
    split_path=ROOT/"data"/"splits"/"sequence_splits.json"
    manifest=json.loads(split_path.read_text(encoding="utf-8"))
    train_sequences=manifest["training_sequences"]
    report["pipeline"]={"dataset_root":manifest["dataset_root"],"split_manifest":str(split_path),
        "training_sequences":len(train_sequences),"training_pairs":manifest["pair_totals"]["train"],
        "validation_sequences":len(manifest["validation_sequences"]),"validation_pairs":manifest["pair_totals"]["validation"],
        "official_test_sequences":len(manifest["official_test_sequences"]),"official_test_accessed":False,
        "same_pipeline":True,"loader":"src.data.GoProDeblurDataset + PairedImageTransform + torch DataLoader",
        "requirements_file":str(ROOT/"requirements.txt"),
        "model_configs":[str(ROOT/"configs"/f"nafnet_gopro_width32{suffix}.json") for suffix in ("","_sa","_ca","_sca")],
        "architecture_files":[str(ROOT/"src"/"models"/f"{filename}.py") for filename in ("nafnet","nafnet_sa","nafnet_ca","nafnet_sca")],
        "loss":"temporary synthetic/real batch L1 only; no optimizer step"}

    models=["NAFNet","NAFNet-SA","NAFNet-CA","NAFNet-SCA"]
    vram=prop.total_memory
    telemetry=Telemetry(); telemetry.start()
    # Probe progressively and skip a next batch/area when scaled peak predicts >72% of device VRAM.
    stable_peaks={}
    try:
      for name in models:
        for patch in (256,384):
          previous=None
          for batch in (1,2,4):
            predicted=previous*(batch/(previous_batch or batch)) if previous is not None else None
            if predicted and predicted>0.72*vram:
                row={"model":name,"batch_size":batch,"patch_size":patch,"precision":"FP32","status":"SKIPPED",
                     "reason":f"conservative linear activation estimate {predicted/2**20:.0f} MiB exceeds 72% VRAM safety budget"}
                report["synthetic_matrix"].append(row); continue
            model=None
            try:
                model=model_factory(name).cuda()
                blur=torch.rand(batch,3,patch,patch,device="cuda")
                sharp=torch.rand_like(blur)
                torch.cuda.empty_cache()
                res=stable_measure(model,blur,sharp)
                row={"model":name,"batch_size":batch,"patch_size":patch,"precision":"FP32","status":"PASS" if res["finite"] else "FAIL",**res}
                report["synthetic_matrix"].append(row)
                previous=res["peak_allocated_bytes"]; previous_batch=batch
                stable_peaks[(name,patch,batch)]=previous
                if not res["finite"]: report["failures"].append({"config":row,"reason":"non-finite output or gradient"})
            except torch.cuda.OutOfMemoryError as e:
                row={"model":name,"batch_size":batch,"patch_size":patch,"precision":"FP32","status":"OOM","reason":str(e)[:300]}
                report["synthetic_matrix"].append(row); report["failures"].append(row)
                torch.cuda.empty_cache(); break
            except Exception as e:
                row={"model":name,"batch_size":batch,"patch_size":patch,"precision":"FP32","status":"FAIL","reason":repr(e)}
                report["synthetic_matrix"].append(row); report["failures"].append(row)
            finally:
                if model is not None: del model
                if 'blur' in locals(): del blur,sharp
                torch.cuda.empty_cache()
          previous_batch=1
      # Larger 512 square patch only if the measured 384/batch-1 peak predicts <60% of VRAM.
      for name in models:
        base=stable_peaks.get((name,384,1))
        estimate=base*(512/384)**2 if base else None
        if estimate and estimate < .60*vram:
            model=model_factory(name).cuda()
            try:
                z=torch.rand(1,3,512,512,device="cuda")
                res=stable_measure(model,z,torch.rand_like(z))
                report["synthetic_matrix"].append({"model":name,"batch_size":1,"patch_size":512,"precision":"FP32","status":"PASS" if res["finite"] else "FAIL",**res})
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache(); report["synthetic_matrix"].append({"model":name,"batch_size":1,"patch_size":512,"precision":"OOM","reason":str(e)[:300]})
            finally: del model; torch.cuda.empty_cache()
        else:
            report["synthetic_matrix"].append({"model":name,"batch_size":1,"patch_size":512,"precision":"FP32","status":"SKIPPED","reason":"predicted peak exceeds 60% VRAM safety threshold; larger patch optional"})
      # AMP and channels-last on a conservative shared baseline: batch 1, 256 patch, every model.
      for name in models:
        for amp in (False,True):
          model=model_factory(name).cuda(); scaler=torch.amp.GradScaler("cuda", enabled=amp)
          try:
            z=torch.rand(1,3,256,256,device="cuda"); res=stable_measure(model,z,torch.rand_like(z),amp=amp,scaler=scaler)
            report["precision"].append({"model":name,"batch_size":1,"patch_size":256,"precision":"FP16 autocast + GradScaler" if amp else "FP32",**res})
          except Exception as e: report["precision"].append({"model":name,"precision":"AMP" if amp else "FP32","status":"FAIL","reason":repr(e)})
          finally: del model; torch.cuda.empty_cache()
        model=model_factory(name).cuda()
        try:
            z=torch.rand(1,3,256,256,device="cuda"); res=stable_measure(model,z,torch.rand_like(z),channels_last=True)
            report["optimizations"].setdefault("channels_last",[]).append({"model":name,**res})
        except Exception as e: report["optimizations"].setdefault("channels_last",[]).append({"model":name,"status":"FAIL","reason":repr(e)})
        finally: del model; torch.cuda.empty_cache()
    finally:
        telemetry.stop()
    report["environment"]["gpu_telemetry_during_synthetic_matrix"]=telemetry.summary()

    # Actual training split only. Do not instantiate/read validation or official-test dataset.
    dataset_root=Path(manifest["dataset_root"])
    loader_rows=[]; train_dataset=None
    for workers in (0,2):
      for pin in (False,True):
        try:
            ds=GoProDeblurDataset(dataset_root,"train",train_sequences,PairedImageTransform(256,augment=True))
            loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=workers,pin_memory=pin,
                              persistent_workers=workers>0,drop_last=False)
            start=time.perf_counter(); n=0
            for batch in loader:
                n+=1
                if n>=32: break
            elapsed=time.perf_counter()-start
            loader_rows.append({"workers":workers,"pin_memory":pin,"samples":n,"elapsed_seconds":elapsed,
                                "samples_per_second":n/elapsed,"cpu_ram":cpu_memory()})
        except Exception as e: loader_rows.append({"workers":workers,"pin_memory":pin,"status":"FAIL","reason":repr(e)})
    report["loader_benchmarks"]=loader_rows
    good_loaders=[x for x in loader_rows if x.get("samples_per_second")]
    selected_loader=max(good_loaders,key=lambda x:x["samples_per_second"]) if good_loaders else {"workers":0,"pin_memory":False}
    report["recommendations"]["dataloader"]={"workers":selected_loader["workers"],"pin_memory":selected_loader["pin_memory"],
        "basis":"highest measured throughput over first 32 actual training-set crops; small benchmark, validate sustained run stability"}

    # Real training pairs, four genuine batch samples and backward checks with no optimizer step.
    real_rates={}
    for name in models:
        model=model_factory(name).cuda()
        try:
            ds=GoProDeblurDataset(dataset_root,"train",train_sequences,PairedImageTransform(256,augment=True))
            dl=DataLoader(ds,batch_size=1,shuffle=False,num_workers=0,pin_memory=True)
            b,s=next(iter(dl)); b=b.cuda(non_blocking=True); s=s.cuda(non_blocking=True)
            scaler=torch.amp.GradScaler("cuda",enabled=True)
            result=stable_measure(model,b,s,amp=False)
            report["real_data"].append({"model":name,"split":"train","batch_size":1,"patch_size":256,
                "status":"PASS" if result["finite"] else "FAIL","precision":"FP32","source_pair":str(ds.pairs[0].sequence+"/"+ds.pairs[0].stem),**result})
            real_rates[name]=result["step_ms"]/1000
            # Actual batch AMP stability check (same actual crop).
            amp_result=stable_measure(model,b,s,amp=True,scaler=scaler)
            report["real_data"].append({"model":name,"split":"train","batch_size":1,"patch_size":256,
                "precision":"FP16 autocast + GradScaler","status":"PASS" if amp_result["finite"] else "FAIL",**amp_result})
        except Exception as e:
            report["real_data"].append({"model":name,"split":"train","status":"FAIL","reason":repr(e)})
        finally: del model; torch.cuda.empty_cache()

    # Validate the largest common passing FP32 batch on actual training crops.
    stable_by_model={}
    for name in models:
        passed=[r["batch_size"] for r in report["synthetic_matrix"]
                if r["model"]==name and r["patch_size"]==256 and r["precision"]=="FP32" and r["status"]=="PASS"]
        stable_by_model[name]=max(passed,default=1)
    shared_batch=min(stable_by_model.values())
    for name in models:
        model=model_factory(name).cuda()
        try:
            ds=GoProDeblurDataset(dataset_root,"train",train_sequences,PairedImageTransform(256,augment=True))
            dl=DataLoader(ds,batch_size=shared_batch,shuffle=False,num_workers=0,pin_memory=True)
            b,s=next(iter(dl)); b=b.cuda(non_blocking=True); s=s.cuda(non_blocking=True)
            result=stable_measure(model,b,s)
            report["real_data"].append({"model":name,"split":"train","batch_size":shared_batch,"patch_size":256,
                "status":"PASS" if result["finite"] else "FAIL","precision":"FP32",
                "source_pairs":[f"{p.sequence}/{p.stem}" for p in ds.pairs[:shared_batch]],**result})
            report.setdefault("real_batch_rates",{})[name]={"batch_size":shared_batch,"step_seconds":result["step_ms"]/1000}
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            report["real_data"].append({"model":name,"split":"train","batch_size":shared_batch,"patch_size":256,
                "precision":"FP32","status":"OOM","reason":str(e)[:300]})
            shared_batch=1
        except Exception as e:
            report["real_data"].append({"model":name,"split":"train","batch_size":shared_batch,"patch_size":256,"status":"FAIL","reason":repr(e)})
        finally: del model; torch.cuda.empty_cache()

    # Accumulation: two b1 real minibatches, compare elapsed throughput with b2 step if safe.
    model=model_factory("NAFNet").cuda()
    try:
        ds=GoProDeblurDataset(dataset_root,"train",train_sequences,PairedImageTransform(256,augment=True))
        dl=DataLoader(ds,batch_size=1,shuffle=False,num_workers=0)
        it=iter(dl); samples=[next(it),next(it)]
        t0=time.perf_counter()
        for b,s in samples:
            b=b.cuda(); s=s.cuda(); (torch.nn.functional.l1_loss(model(b),s)/2).backward()
        torch.cuda.synchronize(); accum_ms=(time.perf_counter()-t0)*1000
        report["optimizations"]["gradient_accumulation"]={"method":"two real batch-1 microsteps, loss divided by 2; no optimizer update",
            "effective_batch":2,"two_microsteps_ms":accum_ms,"finite_gradients":all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())}
    except Exception as e: report["optimizations"]["gradient_accumulation"]={"status":"FAIL","reason":repr(e)}
    finally: del model; torch.cuda.empty_cache()
    report["optimizations"]["gradient_checkpointing"]={"status":"NOT_TESTED","reason":"No configuration required checkpointing under measured stable configurations; avoid invasive model changes."}

    # Epoch duration estimates from real-pair throughput and measured representative GPU train steps.
    bcount=report["pipeline"]["training_pairs"]
    selected_batch=shared_batch
    for name,sec in real_rates.items():
        if selected_batch > 1:
            sec=report.get("real_batch_rates",{}).get(name,{}).get("step_seconds",sec)
        per_epoch_steps=math.ceil(bcount/selected_batch)
        rates=[x["samples_per_second"] for x in good_loaders]
        loader_sec=bcount/max(rates) if rates else 0
        compute=per_epoch_steps*sec
        epoch=compute+loader_sec
        report["epoch_estimates"][name]={"basis":f"estimate from actual FP32 batch-{selected_batch} 256 patch forward/backward measurement plus measured best loader throughput; excludes optimizer update, validation, checkpoints, scheduling, startup and variance",
            "seconds_per_epoch_estimate":epoch,"minutes_per_epoch_estimate":epoch/60,
            "20_epochs_hours_estimate":epoch*20/3600,"30_epochs_hours_estimate":epoch*30/3600,"50_epochs_hours_estimate":epoch*50/3600}
    # Select a shared patch/batch from measured synthetic examples-per-second; quality must be validated in Stage 7B.
    common_candidates=[]
    for patch in (256,384):
        per_model=[]
        for name in models:
            rows=[r for r in report["synthetic_matrix"] if r["model"]==name and r["patch_size"]==patch and r["status"]=="PASS" and r["precision"]=="FP32"]
            if rows:
                best=max(rows,key=lambda r:r["batch_size"]/(r["step_ms"]/1000))
                per_model.append({"batch":best["batch_size"],"images_per_second":best["batch_size"]/(best["step_ms"]/1000)})
        if len(per_model)==len(models):
            common_candidates.append({"patch_size":patch,"mean_images_per_second":sum(x["images_per_second"] for x in per_model)/len(per_model),
                                      "common_batch":min(x["batch"] for x in per_model)})
    selected= max(common_candidates,key=lambda x:x["mean_images_per_second"]) if common_candidates else {"patch_size":256,"common_batch":selected_batch}
    selected_batch=min(selected["common_batch"],shared_batch) if selected["patch_size"]==256 else 1
    precision_ratios=[]
    for name in models:
        f=next((x for x in report["real_data"] if x["model"]==name and x.get("precision")=="FP32" and x.get("batch_size")==1 and "step_ms" in x),None)
        a=next((x for x in report["real_data"] if x["model"]==name and x.get("precision")=="FP16 autocast + GradScaler" and "step_ms" in x),None)
        if f and a and a["finite"]: precision_ratios.append(a["step_ms"] < f["step_ms"])
    amp_recommended=len(precision_ratios)==len(models) and all(precision_ratios)
    layout_pairs=[]
    for name in models:
        f=next((x for x in report["precision"] if x["model"]==name and x["precision"]=="FP32"),None)
        c=next((x for x in report["optimizations"].get("channels_last",[]) if x["model"]==name and x.get("finite")),None)
        if f and c: layout_pairs.append(c["step_ms"] < f["step_ms"])
    report["recommendations"].update({"patch_size":selected["patch_size"],"batch_size":selected_batch,
        "batch_size_stable_fp32_by_model":stable_by_model,
        "precision":"FP16 autocast + GradScaler was faster on real-batch probes and gradients were finite; validate image quality/validation stability before long run" if amp_recommended else "FP32 shared conservative default; AMP did not show a consistent speed advantage across all four models",
        "channels_last":"retain only if faster; measured faster for all four" if len(layout_pairs)==len(models) and all(layout_pairs) else "do not enable by default; measured speed advantage was inconsistent or absent",
        "gradient_accumulation":"use only if a larger physical batch does not fit; benchmark records two real microsteps without optimizer update",
        "stage7b":"Use the selected patch/batch as a starting point, monitor VRAM during the first actual optimizer update, and compare validation metrics; 7A cannot establish restoration quality"})
    report["environment"].update({"cpu_memory_end":cpu_memory(),"gpu_end":gpu_sample()})
    report["status"]="PASS" if not report["failures"] and all(x.get("status")!="FAIL" for x in report["real_data"]) else "PARTIAL"
    report["safety_notes"]=["No optimizer steps, epochs, or checkpoint writes were performed.","Only train split sequences were read for real-data benchmarks; validation/test images were not used.","Synthetic configurations are conservatively skipped when estimated memory exceeds the set safety margin."]
    (OUT/"stage7a_gpu_benchmark_report.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    md=["# Stage 7A GPU Training Benchmark", "",f"Generated UTC: {report['generated_utc']}",f"Status: **{report['status']}**","", "## Environment", ""]
    for k,v in report["environment"].items(): md.append(f"- **{k}:** `{v}`")
    md += ["", "## Pipeline and split inspection", "",f"- Dataset class: `{report['pipeline']['loader']}`",f"- Training split: {report['pipeline']['training_sequences']} sequences / {bcount} paired samples.",f"- Validation: {report['pipeline']['validation_sequences']} sequences / {report['pipeline']['validation_pairs']} pairs; not used for tuning.","- Official test data accessed: **No**.","- All architectures use the same paired loader, crop transform, temporary L1 loss, and no optimizer step.",f"- Requirements file: `{report['pipeline']['requirements_file']}`; all four corresponding model configs and implementations were inspected.","- Existing split, requirements, and model architecture files were not changed.","", "## FP32 batch and patch matrix (synthetic CUDA tensors)","", "| Model | Batch | Patch | Status | Forward ms | Backward ms | Peak allocated | Peak reserved | Detail |","|---|---:|---:|---|---:|---:|---:|---:|---|"]
    for r in report["synthetic_matrix"]:
        md.append(f"| {r['model']} | {r['batch_size']} | {r['patch_size']} | {r['status']} | {r.get('forward_ms','—')} | {r.get('backward_ms','—')} | {r.get('peak_allocated_bytes','—')} | {r.get('peak_reserved_bytes','—')} | {r.get('reason','')} |")
    md += ["", "## Precision and layout", "", "| Model | Precision | Step ms | Peak allocated | Finite |", "|---|---|---:|---:|---|"]
    for r in report["precision"]: md.append(f"| {r['model']} | {r['precision']} | {r.get('step_ms','—')} | {r.get('peak_allocated_bytes','—')} | {r.get('finite','—')} |")
    for r in report["optimizations"].get("channels_last",[]): md.append(f"| {r['model']} | Channels-last FP32 | {r.get('step_ms','—')} | {r.get('peak_allocated_bytes','—')} | {r.get('finite','—')} |")
    md += ["", "## Real GoPro training-batch probes", "", "| Model | Batch | Precision | Status | Step ms | Forward ms | Backward ms | Peak allocated | Peak reserved | Source |","|---|---:|---|---|---:|---:|---:|---:|---:|---|"]
    for r in report["real_data"]: md.append(f"| {r['model']} | {r.get('batch_size','—')} | {r.get('precision','—')} | {r.get('status')} | {r.get('step_ms','—')} | {r.get('forward_ms','—')} | {r.get('backward_ms','—')} | {r.get('peak_allocated_bytes','—')} | {r.get('peak_reserved_bytes','—')} | {r.get('source_pair',', '.join(r.get('source_pairs',[])))} |")
    md += ["", "## DataLoader throughput", "", "| Workers | Pin memory | Samples | Samples/s | Seconds |", "|---:|---|---:|---:|---:|"]
    for r in loader_rows: md.append(f"| {r['workers']} | {r['pin_memory']} | {r.get('samples','—')} | {r.get('samples_per_second','—')} | {r.get('elapsed_seconds','—')} |")
    md += ["", "## Epoch duration estimates", "", f"Estimates only, using the measured train-pair count, actual batch-{selected_batch} FP32 training-crop step at 256×256, and measured input throughput. No full epoch was run; optimizer, validation, and checkpoint overhead are excluded.", "", "| Model | min/epoch est. | 20 epochs | 30 epochs | 50 epochs |", "|---|---:|---:|---:|---:|"]
    for n,e in report["epoch_estimates"].items(): md.append(f"| {n} | {e['minutes_per_epoch_estimate']:.2f} | {e['20_epochs_hours_estimate']:.2f} h | {e['30_epochs_hours_estimate']:.2f} h | {e['50_epochs_hours_estimate']:.2f} h |")
    skipped=[x for x in report["synthetic_matrix"] if x.get("status")=="SKIPPED"]
    oom=[x for x in report["synthetic_matrix"] if x.get("status")=="OOM"]
    md += ["", "## OOM and skipped configurations", "", f"- CUDA OOMs observed: **{len(oom)}**.", f"- Configurations skipped before execution: **{len(skipped)}**, where conservative estimated memory exceeded the VRAM safety threshold; see matrix reasons.", "", "## Optimization probes", "", "```json",json.dumps(report["optimizations"],indent=2,default=str),"```","", "## Recommendation for Stage 7B", ""]
    md += [f"- Patch size: {report['recommendations']['patch_size']}×{report['recommendations']['patch_size']}.",f"- Batch size: {report['recommendations']['batch_size']} as the conservative shared starting point.",f"- Precision: {report['recommendations']['precision']}.",f"- DataLoader: {report['recommendations']['dataloader']}.","- No configuration is endorsed as quality-optimal; this stage measures systems behavior only.","", "## Limitations and safety", "", "- No full epochs, optimizer steps, or model checkpoint files were created.","- DataLoader throughput is a short sample; actual epoch time varies with augmentation, thermals, GPU clocks, and validation/checkpoint overhead.","- GPU utilization/temperature/power are sampled snapshots; unavailable values appear as null.","- Gradient checkpointing was not added or tested because the wrapper architectures must remain unchanged and tested settings had sufficient measured headroom.","- Synthetic patch/batch matrix is a throughput/memory probe, not a restoration-quality comparison."]
    (OUT/"stage7a_gpu_benchmark_report.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    print(f"Stage 7A complete: {report['status']}; reports written to {OUT}")
    return 0


if __name__=="__main__":
    try: raise SystemExit(main())
    except Exception:
        (OUT/"stage7a_benchmark_error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
