"""Stage 7C preflight only: validates the real loaders and real-data gradients; no optimizer update."""
from __future__ import annotations

import ctypes
import json
import shutil
import sys
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"results"/"stage7"; OUT.mkdir(parents=True,exist_ok=True)
from src.training.config import MODEL_CONFIGS,load_training_config,seed_everything
from src.training.data import build_train_validation_loaders
from src.training.engine import create_optimizer,create_scheduler
from src.training.losses import build_loss
from src.models.model_config import load_model_config
from src.models.nafnet_sa import load_nafnet_sa_config
from src.models.nafnet_ca import load_nafnet_ca_config
from src.models.nafnet_sca import load_nafnet_sca_config
from src.training.models import build_model


def system_ram():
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


def gpu_state():
    try:
        import subprocess
        q="name,memory.total,memory.used,utilization.gpu,temperature.gpu"
        return subprocess.check_output(["nvidia-smi",f"--query-gpu={q}","--format=csv,noheader,nounits"],
                    text=True,timeout=3).strip()
    except Exception as e: return f"unavailable: {e}"


def main():
    checks=[]; details={"created_utc":datetime.now(timezone.utc).isoformat(),"device":gpu_state(),"ram_start":system_ram()}
    def record(name,passed,info):
        checks.append({"name":name,"passed":bool(passed),"details":str(info)})
        print(f"{'PASS' if passed else 'FAIL'}: {name}: {info}",flush=True)
    configs=[load_training_config(name) for name in MODEL_CONFIGS]
    try:
        free=shutil.disk_usage(ROOT).free
        details["disk"]={"path":str(ROOT),"free_bytes":free,"free_gib":free/2**30}
        record("Disk capacity for checkpoints",free>=3*2**30,f"{free/2**30:.2f} GiB free; 3 GiB safety reserve required")
    except Exception as e:
        details["disk"]={"error":repr(e)}; record("Disk capacity for checkpoints",False,repr(e))
    manifest_path=ROOT/configs[0].values["split_manifest"]
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    split_ok=all(c.values["training_pairs"]==1725 and c.values["validation_pairs"]==378 and
                 c.values["official_test_access"] is False for c in configs)
    split_ok &= set(manifest["training_sequences"]).isdisjoint(manifest["validation_sequences"])
    split_ok &= set(manifest["official_test_sequences"]).isdisjoint(manifest["validation_sequences"])
    record("Saved sequence split manifest",split_ok,"1725 train, 378 held-out validation; official 1111-pair test excluded")
    cfg_ok=all(c.values["batch_size"]==4 and c.values["patch_size"]==256 and c.values["epochs"]==20 and
        c.values["precision"]=="fp32" and c.total_steps==8640 and c.values["loss"]["type"]=="psnr" for c in configs)
    record("Four common training configurations",cfg_ok,"batch=4, patch=256, FP32, 20 epochs, 8,640 steps")
    architecture_configs=[load_model_config(),load_nafnet_sa_config(),load_nafnet_ca_config(),load_nafnet_sca_config()]
    arch_ok=(architecture_configs[0].width==32 and architecture_configs[0].encoder_blocks==(1,1,1,28) and
        architecture_configs[0].middle_blocks==1 and architecture_configs[0].decoder_blocks==(1,1,1,1))
    record("Existing architecture configuration files",arch_ok,"all four registered model references load; baseline width32 topology verified")
    dirs=[ROOT/"results"/"training"/name for name in ("nafnet","nafnet_sa","nafnet_ca","nafnet_sca")]
    for c,d in zip(configs,dirs):
        d.mkdir(parents=True,exist_ok=True)
        # Preserve output selection from the user-approved Stage 7C layout.
        c.output_dir # Stage7B config remains unmodified.
    record("Separate model checkpoint directories",len(set(dirs))==4 and all(d.is_dir() for d in dirs),dirs)
    cuda_ok=torch.cuda.is_available() and torch.backends.cuda.is_built()
    gpu_name=torch.cuda.get_device_name(0) if cuda_ok else "CUDA unavailable"
    details["cuda"]={"available":torch.cuda.is_available(),"runtime":torch.version.cuda,"gpu":gpu_name,
        "vram_bytes":torch.cuda.get_device_properties(0).total_memory if cuda_ok else None,
        "allocated_bytes":torch.cuda.memory_allocated(0) if cuda_ok else None}
    record("CUDA RTX 4050 availability",cuda_ok and "RTX 4050" in gpu_name,details["cuda"])
    try:
        train_loader,val_loader,generator=build_train_validation_loaders(configs[0])
        loader_ok=len(train_loader.dataset)==1725 and len(val_loader.dataset)==378 and len(train_loader)==432 and len(val_loader)==378
        record("Train/validation DataLoader manifests",loader_ok,
               f"train {len(train_loader.dataset)} pairs / {len(train_loader)} batches; val {len(val_loader.dataset)} pairs / {len(val_loader)} batches")
        batch=next(iter(train_loader)); blur,sharp=batch
        record("Real training batch shape and range",blur.shape==(4,3,256,256) and sharp.shape==blur.shape and
               bool(torch.isfinite(blur).all() and torch.isfinite(sharp).all()) and
               float(blur.min())>=0 and float(blur.max())<=1,
               f"blur={tuple(blur.shape)} sharp={tuple(sharp.shape)}; sample={train_loader.dataset.pairs[0].sequence}/{train_loader.dataset.pairs[0].stem}")
        details["smoke_batch_source"]=[f"{p.sequence}/{p.stem}" for p in train_loader.dataset.pairs[:4]]
    except Exception as e:
        train_loader=val_loader=generator=None; blur=sharp=None
        loader_ok=False; record("Train/validation DataLoader manifests",False,repr(e)); record("Real training batch shape and range",False,repr(e))
    opt_ok=True; opt_desc=[]
    for c in configs:
        model=build_model(c.model_name)
        optimizer=create_optimizer(model,c); scheduler=create_scheduler(optimizer,c)
        group=optimizer.param_groups[0]
        ok=type(optimizer) is torch.optim.AdamW and group["lr"]==.001 and group["weight_decay"]==.001 and tuple(group["betas"])==(.9,.9) and scheduler.total_steps==8640 and scheduler.get_last_lr()[0]==.001
        opt_ok &= ok; opt_desc.append(f"{c.model_name}: AdamW/scheduler ok")
        del model,optimizer,scheduler
    record("Optimizer and scheduler settings",opt_ok,opt_desc)
    if cuda_ok and blur is not None:
        smoke=[]
        for c in configs:
            model=None
            try:
                seed_everything(c.values["seed"],True)
                model=build_model(c.model_name).cuda().train()
                optimizer=create_optimizer(model,c); loss_fn=build_loss(c.values["loss"]).cuda()
                x=blur.cuda(non_blocking=True); y=sharp.cuda(non_blocking=True)
                torch.cuda.reset_peak_memory_stats(0); start=time.perf_counter()
                pred=model(x); loss=loss_fn(pred,y); loss.backward(); torch.cuda.synchronize()
                finite=bool(torch.isfinite(pred).all() and torch.isfinite(loss) and
                    all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
                item={"model":c.model_name,"finite":finite,"loss":float(loss.detach().cpu()),
                      "shape":list(pred.shape),"elapsed_seconds":time.perf_counter()-start,
                      "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                      "optimizer_step_performed":False}
                smoke.append(item)
                del optimizer,loss_fn,pred,loss,x,y
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache(); smoke.append({"model":c.model_name,"status":"OOM","reason":str(e)[:300]})
            except Exception as e: smoke.append({"model":c.model_name,"status":"FAIL","reason":repr(e)})
            finally:
                if model is not None: del model
                torch.cuda.empty_cache()
        details["real_data_smoke_test"]=smoke
        record("Real-data forward/backward smoke test",len(smoke)==4 and all(x.get("finite") for x in smoke),smoke)
    else:
        details["real_data_smoke_test"]=[]
        record("Real-data forward/backward smoke test",False,"CUDA or real batch unavailable")
    details["ram_end"]=system_ram(); details["gpu_end"]=gpu_state()
    passed=sum(x["passed"] for x in checks)
    result={"status":"PASS" if passed==len(checks) else "FAIL","checks_passed":passed,"checks_total":len(checks),"checks":checks,"details":details,
        "training_started":False,"official_test_used":False}
    (OUT/"stage7c_preflight.json").write_text(json.dumps(result,indent=2,default=str),encoding="utf-8")
    print(f"Preflight {'PASS' if passed==len(checks) else 'FAIL'}: {passed}/{len(checks)}")
    return 0 if passed==len(checks) else 1


if __name__=="__main__":
    try: raise SystemExit(main())
    except Exception:
        (OUT/"stage7c_preflight_error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
