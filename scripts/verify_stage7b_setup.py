"""Stage 7B setup verification only; performs no NAFNet optimization/training."""
from __future__ import annotations

import json
import math
import random
import shutil
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"results"/"stage7"
OUT.mkdir(parents=True,exist_ok=True)
from src.models.nafnet import NAFNet
from src.models.nafnet_sa import NAFNetSA
from src.models.nafnet_ca import NAFNetCA
from src.models.nafnet_sca import NAFNetSCA
from src.training.config import MODEL_CONFIGS, load_training_config, seed_everything
from src.training.models import build_model
from src.training.losses import PSNRLoss, build_loss
from src.training.lr_scheduler import ExtendableCosineScheduler
from src.training.metrics import batch_psnr,batch_ssim,validate_epoch
from src.training.checkpoint import save_checkpoint,load_checkpoint
from src.training.engine import create_optimizer,create_scheduler


def main():
    checks=[]
    def record(name,ok,detail):
        checks.append({"name":name,"passed":bool(ok),"details":str(detail)})
        print(f"{'PASS' if ok else 'FAIL'}: {name}: {detail}",flush=True)

    names=list(MODEL_CONFIGS)
    try:
        configs=[load_training_config(name) for name in names]
        common_keys=("seed","batch_size","patch_size","epochs","optimizer","loss","scheduler","precision","validation")
        identical=all(all(c.values[k]==configs[0].values[k] for k in common_keys) for c in configs)
        expected_steps=20*math.ceil(1725/4)
        record("Shared configuration loading and fairness",identical and all(c.total_steps==expected_steps for c in configs),
               f"4 model refs share training settings; steps/epoch=432, total={expected_steps}")
        dirs=[c.output_dir for c in configs]
        for d in dirs: d.mkdir(parents=True,exist_ok=True)
        record("Separate per-model output directories",len(set(dirs))==4 and all(d.is_dir() for d in dirs),dirs)
        record("Training and validation use stored non-test split",all(c.values["official_test_access"] is False for c in configs) and all(c.values["training_pairs"]==1725 and c.values["validation_pairs"]==378 for c in configs),"Train 1,725 pairs; held-out train validation 378 pairs; official test excluded")
    except Exception as exc:
        configs=[]; record("Shared configuration loading and fairness",False,repr(exc))
        record("Separate per-model output directories",False,"configuration load failed")
        record("Training and validation use stored non-test split",False,"configuration load failed")

    expected_classes={"NAFNet":NAFNet,"NAFNet-SA":NAFNetSA,"NAFNet-CA":NAFNetCA,"NAFNet-SCA":NAFNetSCA}
    model_ok=True; cuda_details=[]
    for name,cls in expected_classes.items():
        try:
            model=build_model(name)
            model_ok &= isinstance(model,cls) and next(model.parameters()).device.type=="cpu"
            if torch.cuda.is_available():
                model=model.cuda().eval()
                with torch.inference_mode():
                    x=torch.rand(1,3,32,32,device="cuda"); y=model(x)
                cuda_details.append(f"{name}:{tuple(y.shape)} finite={bool(torch.isfinite(y).all())}")
                model_ok &= y.shape==x.shape and bool(torch.isfinite(y).all())
            del model
        except Exception as exc:
            model_ok=False; cuda_details.append(f"{name}: {exc!r}")
    record("Model selection and CPU/CUDA compatibility",model_ok and torch.cuda.is_available(),cuda_details)

    try:
        optimizer_ok=True; opt_details=[]
        for c in configs:
            model=build_model(c.model_name)
            optimizer=create_optimizer(model,c)
            group=optimizer.param_groups[0]
            ok=isinstance(optimizer,torch.optim.AdamW) and group["lr"]==1e-3 and group["weight_decay"]==1e-3 and tuple(group["betas"])==(.9,.9)
            optimizer_ok &= ok
            opt_details.append(f"{c.model_name}:AdamW lr={group['lr']} wd={group['weight_decay']} betas={group['betas']}")
            del optimizer,model
        record("Configured AdamW optimizer creation",optimizer_ok,opt_details)
    except Exception as exc: record("Configured AdamW optimizer creation",False,repr(exc))

    try:
        loss_fn=build_loss(configs[0].values["loss"])
        pred=torch.tensor([[[[0.0,0.5],[1.0,0.25]]]],requires_grad=True)
        target=torch.zeros_like(pred)
        loss=loss_fn(pred,target)
        mse=(pred.detach()-target).square().mean()
        expected=(10/math.log(10))*torch.log(mse+1e-8)
        loss.backward()
        formula=bool(torch.allclose(loss.detach(),expected,atol=1e-6)) and bool(torch.isfinite(pred.grad).all())
        # The alternate remains selectable but is not part of the primary loss.
        alt=build_loss({"type":"charbonnier","weight":1.0,"epsilon":1e-3})(pred.detach(),target)
        formula &= bool(torch.isfinite(alt))
        record("Official-reference PSNRLoss and configurable alternative",formula,f"PSNRLoss={float(loss.detach()):.6f}; Charbonnier factory available but not selected")
    except Exception as exc: record("Official-reference PSNRLoss and configurable alternative",False,repr(exc))

    try:
        dummy=torch.nn.Linear(2,1)
        opt=torch.optim.AdamW(dummy.parameters(),lr=1e-3,weight_decay=1e-3,betas=(.9,.9))
        sch=ExtendableCosineScheduler(opt,total_steps=10,min_lr=1e-7)
        initial=sch.get_last_lr()[0]; values=[initial]
        for _ in range(10): sch.step(); values.append(sch.get_last_lr()[0])
        sched_ok=initial==1e-3 and all(values[i+1]<=values[i]+1e-15 for i in range(len(values)-1)) and abs(values[-1]-1e-7)<1e-12 and min(values)>=0
        opt2=torch.optim.AdamW(dummy.parameters(),lr=1e-3,weight_decay=1e-3,betas=(.9,.9))
        s2=ExtendableCosineScheduler(opt2,10,1e-7)
        # Test resume and explicit budget extension from an interior schedule point.
        for _ in range(4): s2.step()
        before=s2.get_last_lr()[0]; s2.extend(20)
        sched_ok &= abs(s2.get_last_lr()[0]-before)<1e-15
        for _ in range(16): s2.step()
        sched_ok &= abs(s2.get_last_lr()[0]-1e-7)<1e-12 and s2.get_last_lr()[0]>=0
        record("Step-based cosine schedule and continuous extension",sched_ok,f"starts={initial}, ends={values[-1]}, extended ending={s2.get_last_lr()[0]}, monotone")
        if configs:
            configured_model=build_model(configs[0].model_name)
            configured_optimizer=create_optimizer(configured_model,configs[0])
            configured_scheduler=create_scheduler(configured_optimizer,configs[0])
            factory_ok=configured_scheduler.total_steps==configs[0].total_steps==8640 and configured_scheduler.min_lr==1e-7
            record("Scheduler factory uses actual full-budget optimizer step count",factory_ok,
                   f"{configured_scheduler.total_steps} steps; min_lr={configured_scheduler.min_lr}")
            del configured_scheduler,configured_optimizer,configured_model
        else: record("Scheduler factory uses actual full-budget optimizer step count",False,"configuration load failed")
    except Exception as exc:
        record("Step-based cosine schedule and continuous extension",False,repr(exc))
        record("Scheduler factory uses actual full-budget optimizer step count",False,repr(exc))

    try:
        x=torch.rand(2,3,32,32); same=x.clone(); changed=(x*.8).clamp(0,1)
        psnr_same=batch_psnr(same,x); ssim_same=batch_ssim(same,x)
        p2=batch_psnr(changed,x); s2=batch_ssim(changed,x)
        metric_ok=all(abs(v-1.0)<1e-7 for v in ssim_same) and all(v>0 for v in p2) and all(v<1.0 for v in s2) and all(math.isfinite(v) for v in (*p2,*s2))
        class Identity(torch.nn.Module):
            def forward(self,z): return z
        val=validate_epoch(Identity(),[(x,x)],PSNRLoss(),torch.device("cpu"))
        metric_ok &= val["images"]==2 and abs(val["ssim"]-1)<1e-7 and math.isfinite(val["validation_loss"])
        record("Validation loss, PSNR and SSIM calculations",metric_ok,f"identity PSNR={psnr_same}; SSIM={ssim_same}; perturbed SSIM={s2}; validation={val}")
    except Exception as exc: record("Validation loss, PSNR and SSIM calculations",False,repr(exc))

    try:
        with tempfile.TemporaryDirectory(prefix="stage7b_synthetic_",dir=OUT) as td:
            path=Path(td)/"tiny_resume_test.pt"
            m1=torch.nn.Linear(2,1); o1=torch.optim.AdamW(m1.parameters(),lr=1e-3)
            # Seed representative AdamW state manually; no optimizer/model update is run.
            for p in m1.parameters(): o1.state[p]={"step":torch.tensor(2.),"exp_avg":torch.zeros_like(p),"exp_avg_sq":torch.zeros_like(p)}
            s1=ExtendableCosineScheduler(o1,10,1e-7)
            for _ in range(3): s1.step()
            gen1=torch.Generator().manual_seed(901)
            random.seed(71); np.random.seed(71); torch.manual_seed(71)
            save_checkpoint(path,m1,o1,s1,epoch=3,global_step=3,best_validation_psnr=22.5,
                            config={"test":"synthetic"},lr_history=[{"global_step":i} for i in range(3)],loader_generator=gen1)
            expected_random=torch.rand(4); expected_loader=torch.rand(4,generator=gen1)
            m2=torch.nn.Linear(2,1); o2=torch.optim.AdamW(m2.parameters(),lr=1e-3); s2=ExtendableCosineScheduler(o2,10,1e-7)
            gen2=torch.Generator().manual_seed(0)
            state=load_checkpoint(path,m2,o2,s2,loader_generator=gen2,expected_total_steps=10)
            same_weights=all(torch.equal(a,b) for a,b in zip(m1.parameters(),m2.parameters()))
            restored_optimizer=all(len(o2.state[p])>0 for p in m2.parameters())
            rng_ok=torch.equal(torch.rand(4),expected_random) and torch.equal(torch.rand(4,generator=gen2),expected_loader)
            resume_ok=same_weights and restored_optimizer and rng_ok and state["epoch"]==3 and state["global_step"]==3 and abs(s2.get_last_lr()[0]-s1.get_last_lr()[0])<1e-15
            record("Synthetic atomic checkpoint and resume restoration",resume_ok,f"weights/AdamW/scheduler/RNG restored; epoch={state['epoch']}, step={state['global_step']}; temp file cleaned")
            # Explicitly extending a resumed budget preserves the LR at the resume boundary.
            m3=torch.nn.Linear(2,1); o3=torch.optim.AdamW(m3.parameters(),lr=1e-3); s3=ExtendableCosineScheduler(o3,20,1e-7)
            load_checkpoint(path,m3,o3,s3,expected_total_steps=20,allow_schedule_extension=True)
            record("Resume with explicit longer epoch budget",abs(s3.get_last_lr()[0]-s1.get_last_lr()[0])<1e-15 and s3.total_steps==20,
                   f"continued schedule total={s3.total_steps}; current LR unchanged")
    except Exception as exc:
        record("Synthetic atomic checkpoint and resume restoration",False,repr(exc))
        record("Resume with explicit longer epoch budget",False,repr(exc))

    try:
        seed_everything(42,True); a=torch.rand(5); seed_everything(42,True); b=torch.rand(5)
        record("Deterministic seed setup",torch.equal(a,b),"Python/NumPy/PyTorch/CUDA seeds configured; deterministic cuDNN; warn-only deterministic algorithms")
    except Exception as exc: record("Deterministic seed setup",False,repr(exc))

    report={"stage":"7B","generated_utc":datetime.now(timezone.utc).isoformat(),
        "status":"PASS" if all(c["passed"] for c in checks) else "FAIL","checks_passed":sum(c["passed"] for c in checks),
        "checks_total":len(checks),"checks":checks,"models":names,"training_config":configs[0].values if configs else {},
        "official_reference":{"url":"https://github.com/megvii-research/NAFNet/blob/main/options/train/GoPro/NAFNet-width32.yml",
            "loss_source":"https://raw.githubusercontent.com/megvii-research/NAFNet/main/basicsr/models/losses/losses.py",
            "retained":["width-32 baseline architecture","AdamW lr=1e-3, weight_decay=1e-3, betas=(0.9,0.9)","PSNRLoss reduction mean, RGB","256x256 crop","batch size 4 per GPU/global on this single GPU","seed 42","cosine annealing concept"],
            "adapted":["8 GPUs to one RTX 4050 GPU","200,000 iterations to 20 epochs / 8,640 optimizer steps from the saved 1,725-pair train split","official 4-worker loader to workers=0 with pinned memory, based on Stage 7A throughput/RAM","test-set validation to the persisted 378-pair held-out sequence validation split","iteration-based T_max=200,000 to exact total optimizer steps","periodic iteration validation to each epoch"],
            "exact_reproduction_claim":False},
        "expected_training_time":{"basis":"Stage 7A benchmark estimate, before validation/optimizer/checkpoint overhead","per_epoch_minutes":[2.69,2.98],"twenty_epochs_hours":[0.90,0.99]},
        "limitations":["No NAFNet training, optimizer update, epoch, or validation pass was executed.","Checkpoint test used a tiny synthetic Linear module and a temporary checkpoint which was removed.","No official GoPro test images were opened or used for tuning.","Exact bitwise determinism is not guaranteed across all CUDA/PyTorch kernels/devices.","Stage 7A duration estimates are approximate and omit validation, optimizer and checkpoint overhead."]}
    (OUT/"stage7b_training_configuration_report.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    rows=["# Stage 7B Training Configuration and Preparation","",f"Generated: {report['generated_utc']}",f"Overall verification: **{report['status']} ({report['checks_passed']}/{report['checks_total']})**","","## Environment","","- Python 3.13.17; PyTorch 2.14.1+cu126; torchvision 0.29.1+cu126.","- NVIDIA GeForce RTX 4050 Laptop GPU; CUDA runtime 12.6; approximately 6 GiB VRAM.","- Stage 7A measured FP32 batch 4 / 256×256; workers 0 and pinned memory. FP32 was faster than FP16 on the sampled real batches.","","## Final shared configuration","", "| Setting | Value |", "|---|---|"]
    for k,v in report["training_config"].items():
        if k not in ("training_sequences","validation_sequences"): rows.append(f"| {k} | `{json.dumps(v,default=str)}` |")
    rows += ["","All four model-specific references point to the same shared training settings. Each model gets its own checkpoint/output folder.","","## Official NAFNet reference comparison","",
        "The official GoPro width-32 YAML uses AdamW (lr 1e-3, weight decay 1e-3, betas 0.9/0.9), PSNRLoss, cosine annealing (`T_max=200000`), 256 crops, batch 4 per GPU, width 32, and seed 42. [Official configuration](https://github.com/megvii-research/NAFNet/blob/main/options/train/GoPro/NAFNet-width32.yml). The PSNRLoss expression follows the official implementation: `10/ln(10) * mean(log(MSE + 1e-8))`. [Official loss source](https://raw.githubusercontent.com/megvii-research/NAFNet/main/basicsr/models/losses/losses.py).","",
        "Retained: optimizer hyperparameters, loss formula, crop and batch, baseline width/config, seed and cosine policy. Adapted: one GPU, 20 epochs (8,640 steps), epoch-level cosine progression, the existing paired PNG loader, zero workers (Stage 7A found workers=2 slower and RAM constrained), pinned memory, and the held-out 378-pair validation split instead of official test data. This is not an exact reproduction of the official 200,000-iteration experiment.","","## Loss and schedule","",
        "PSNRLoss is the single primary objective; Charbonnier is exposed by the loss factory for a separate experiment and is not combined. Schedule steps per epoch are `ceil(1725 / 4) = 432`; total steps are `20 × 432 = 8,640`. LR starts at 1e-3, cosine decays after each optimizer update, and reaches 1e-7 on the final update. `ExtendableCosineScheduler.extend()` continues from the current LR to the minimum across a longer remaining budget; resume rejects changed budgets unless explicit extension is requested.","","## Validation and checkpoints","",
        "After every epoch, validate only on the persisted 378-pair held-out sequence subset from the training partition, with full-resolution paired images and batch size 1. Record PSNRLoss, RGB PSNR, and RGB SSIM (data range 1; predictions clipped for metrics). Do not read official test images for selection. Save `latest.pt` each epoch and `best_psnr.pt` when validation PSNR improves, plus metrics JSONL and per-step LR history. Checkpoints store model, AdamW, scheduler, epoch/global step, best PSNR, config, RNG state, and DataLoader generator state; resume is epoch-boundary.","","## Per-model outputs","","The setup verification created four separate empty output directories:"]
    for c in configs: rows.append(f"- `{c.output_dir}`")
    rows += ["","## Estimated duration","", "Based on Stage 7A only: about 2.69–2.98 minutes per epoch before validation/optimizer/checkpoint overhead; 20 epochs about 0.90–0.99 hours before overhead. This is an estimate, not a guarantee.","","## Verification results","","| Check | Result | Details |","|---|---|---|"]
    rows += [f"| {c['name']} | {'PASS' if c['passed'] else 'FAIL'} | {c['details']} |" for c in checks]
    rows += ["","## Reproducibility limitations","", "Seeds are set for Python, NumPy, CPU/CUDA PyTorch; cuDNN benchmark is disabled and deterministic algorithms are requested with warnings for unsupported operations. PIL decoding, worker/process scheduling, unsupported CUDA kernels, software/hardware changes can still introduce nondeterminism. Workers are configured to zero; exact resume is at epoch boundaries.","","## Stage boundary","","No NAFNet model was trained. Verification used synthetic tensors and a temporary tiny synthetic checkpoint only. No model checkpoints remain from verification, no dataset files/splits were altered, Stage 7A reports were preserved, and Stage 7C was not started.",""]
    (OUT/"stage7b_training_configuration_report.md").write_text("\n".join(rows),encoding="utf-8")
    print(f"Stage 7B verification: {report['status']} ({report['checks_passed']}/{report['checks_total']})")
    return 0 if report["status"]=="PASS" else 1


if __name__=="__main__":
    try: raise SystemExit(main())
    except Exception:
        (OUT/"stage7b_verification_error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
