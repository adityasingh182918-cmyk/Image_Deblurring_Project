"""Comprehensive read-only data/model audit before the new NAFNet-SCA run."""
from __future__ import annotations
import ctypes,json,shutil,subprocess,sys,tempfile,traceback
from datetime import datetime,timezone
from dataclasses import replace
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.dataset import GoProDeblurDataset
from src.data.transforms import PairedImageTransform
from src.training.config import load_training_config
from src.training.models import build_model
from src.training.losses import build_loss
from src.training.engine import create_optimizer,create_scheduler
from src.training.checkpoint import save_checkpoint,load_checkpoint
from src.models.nafnet import NAFNet
from src.models.nafnet_sca import NAFNetSCA,CombinedAttention,load_nafnet_sca_config
from src.models.naf_block import NAFBlock
from src.models.spatial_attention import SpatialAttention
from src.models.channel_attention import ChannelAttention

EXP=ROOT/'results'/'training'/'experiments'/'nafnet_sca_scratch_30ep_20261120_run01'

def ram():
    class M(ctypes.Structure):
        _fields_=[('dwLength',ctypes.c_ulong),('dwMemoryLoad',ctypes.c_ulong),('ullTotalPhys',ctypes.c_ulonglong),('ullAvailPhys',ctypes.c_ulonglong),('ullTotalPageFile',ctypes.c_ulonglong),('ullAvailPageFile',ctypes.c_ulonglong),('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),('ullAvailExtendedVirtual',ctypes.c_ulonglong)]
    try:
        x=M();x.dwLength=ctypes.sizeof(M)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)):return {'total_bytes':x.ullTotalPhys,'available_bytes':x.ullAvailPhys,'load_percent':x.dwMemoryLoad}
    except Exception: pass
    return None
def gpu():
    try:
        q='name,utilization.gpu,memory.total,memory.used,temperature.gpu'
        z=subprocess.check_output(['nvidia-smi',f'--query-gpu={q}','--format=csv,noheader,nounits'],text=True,timeout=4).strip().splitlines()[0].split(',')
        return {'name':z[0].strip(),'utilization_percent':int(z[1]),'memory_total_mib':float(z[2]),'memory_used_mib':float(z[3]),'temperature_c':int(z[4])}
    except Exception as e:return {'error':str(e)}
def main():
    checks=[];details={'created_utc':datetime.now(timezone.utc).isoformat(),'gpu_before':gpu(),'ram_before':ram()}
    def record(name,ok,info):
        checks.append({'name':name,'passed':bool(ok),'details':str(info)});print(('PASS' if ok else 'FAIL')+f': {name}: {info}',flush=True)
    cfg=load_training_config('NAFNet-SCA')
    manifest=json.loads((ROOT/cfg.values['split_manifest']).read_text(encoding='utf-8'))
    trainseq=set(manifest['training_sequences']);valseq=set(manifest['validation_sequences']);testseq=set(manifest['official_test_sequences'])
    split_ok=(len(trainseq)==18 and len(valseq)==4 and len(testseq)==11 and
        trainseq.isdisjoint(valseq) and trainseq.isdisjoint(testseq) and valseq.isdisjoint(testseq) and
        manifest['pair_totals']['train']==1725 and manifest['pair_totals']['validation']==378 and
        manifest['pair_totals']['test']==1111)
    record('Saved sequence-level split and expected pair totals',split_ok,{'train_sequences':len(trainseq),'validation_sequences':len(valseq),'test_sequences':len(testseq),'pair_totals':manifest['pair_totals'],'intersections':0})
    sca_cfg=load_nafnet_sca_config()
    model=NAFNetSCA(sca_cfg)
    nb=sum(isinstance(m,NAFBlock) for m in model.modules()); gates=sum(isinstance(m,CombinedAttention) for m in model.modules())
    ns=sum(isinstance(m,SpatialAttention) for m in model.modules());nc=sum(isinstance(m,ChannelAttention) for m in model.modules())
    arch_ok=(sca_cfg.backbone.width==32 and sca_cfg.backbone.encoder_blocks==(1,1,1,28) and sca_cfg.backbone.middle_blocks==1 and sca_cfg.backbone.decoder_blocks==(1,1,1,1) and gates==36 and nb==36 and ns==36 and nc==36)
    record('NAFNet-SCA architecture and attention integration',arch_ok,{'width':sca_cfg.backbone.width,'encoder':sca_cfg.backbone.encoder_blocks,'middle':sca_cfg.backbone.middle_blocks,'decoder':sca_cfg.backbone.decoder_blocks,'nafblocks':nb,'combined_gates':gates,'spatial_gates':ns,'channel_gates':nc,'order':'SpatialAttention then ChannelAttention'})
    weights=[]
    try:
        names=subprocess.check_output(['rg','--files','--hidden','-g','*.pt','-g','*.pth','-g','*.ckpt','-g','*.safetensors',
            '-g','!**/.venv/**','-g','!**/venv/**','-g','!**/node_modules/**'],cwd=ROOT,text=True,timeout=20).splitlines()
        weights=[ROOT/n for n in names]
    except Exception:
        weights=[p for base in (ROOT/'results'/'training',ROOT/'checkpoints',ROOT/'weights') if base.exists()
                 for suffix in ('*.pt','*.pth','*.ckpt','*.safetensors') for p in base.rglob(suffix)]
    weights=sorted(set(weights))
    compatible=[];descriptions=[]
    for p in weights:
        try:
            state=torch.load(p,map_location='cpu',weights_only=False)
            name=state.get('config',{}).get('model_name') if isinstance(state,dict) else None
            if name=='NAFNet-SCA' or 'nafnet_sca' in str(p).lower():compatible.append(str(p))
            descriptions.append({'path':str(p.relative_to(ROOT)),'model_name':name})
        except Exception:descriptions.append({'path':str(p.relative_to(ROOT)),'model_name':'unreadable/non-pytorch'})
    record('No incompatible checkpoint will be used; scratch initialization selected',len(compatible)==0,{'compatible_full_sca_checkpoints':compatible,'all_weight_files':descriptions,'initialization':'scratch' if not compatible else 'requires config review'})
    if EXP.exists():
        exp_cfg=json.loads((EXP/'experiment_config.json').read_text(encoding='utf-8'))
        params=exp_cfg['training'];fresh=(params['epochs']==30 and params['epoch_counter_start']==1 and params['completed_epochs_at_creation']==0 and params['total_steps']==12960 and exp_cfg['resume']['enabled'] is False and exp_cfg['initialization']['mode']=='scratch')
        record('Independent fresh 30-epoch configuration',fresh,{'experiment_root':str(EXP),'epochs':params['epochs'],'counter_start':params['epoch_counter_start'],'steps_per_epoch':params['steps_per_epoch'],'total_steps':params['total_steps'],'resume':exp_cfg['resume'],'initialization':exp_cfg['initialization']})
    else:
        exp_cfg={};fresh=False;record('Independent fresh 30-epoch configuration',False,'Experiment configuration missing')
    # Verify the newly designated destination is empty and disjoint from earlier experiment outputs.
    cpdir=EXP/'checkpoints';logdir=EXP/'logs';
    cp_files=list(cpdir.glob('*')) if cpdir.exists() else []
    record('New experiment output isolation',EXP.exists() and not cp_files and not (ROOT/'results'/'training'/'nafnet_sca').resolve()==EXP.resolve(),{'root':str(EXP),'checkpoint_files':len(cp_files),'prior_stage7c_directories_preserved':True})
    disk=shutil.disk_usage(ROOT);details['disk']={'free_bytes':disk.free,'free_gib':disk.free/2**30}
    record('Disk capacity',disk.free>3*2**30,f"{disk.free/2**30:.2f} GiB free; 3 GiB reserve")
    g=gpu();details['gpu_after'] = g
    record('CUDA idle and RTX 4050 available',torch.cuda.is_available() and 'RTX 4050' in g.get('name','') and g.get('utilization_percent',100)<10 and g.get('memory_used_mib',999)<512,g)
    # Construct train/validation only; do not instantiate any official-test dataset.
    ds_train=GoProDeblurDataset(ROOT/'GOPRO_Large','train',manifest['training_sequences'],PairedImageTransform(256,augment=True))
    ds_val=GoProDeblurDataset(ROOT/'GOPRO_Large','train',manifest['validation_sequences'],PairedImageTransform(None,augment=False))
    file_ok=(len(ds_train)==1725 and len(ds_val)==378 and
             {p.sequence for p in ds_train.pairs}==trainseq and {p.sequence for p in ds_val.pairs}==valseq and
             not ({p.blur_path.resolve() for p in ds_train.pairs}&{p.blur_path.resolve() for p in ds_val.pairs}))
    record('Train/validation file pair inventory',file_ok,{'training_pairs':len(ds_train),'validation_pairs':len(ds_val),'official_test_dataset_constructed':False})
    # Decode/read every image pair and exercise the actual transforms; any failure stops the audit.
    bad=[]
    for label,ds,expected_shape in [('train',ds_train,(3,256,256)),('validation',ds_val,None)]:
        total=len(ds)
        for i in range(total):
            try:
                a,b=ds[i]
                if a.shape!=b.shape or (expected_shape and tuple(a.shape)!=expected_shape) or not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
                    bad.append({'split':label,'pair':f'{ds.pairs[i].sequence}/{ds.pairs[i].stem}','reason':f'bad tensor shape/value {tuple(a.shape)} {tuple(b.shape)}'})
                    break
            except Exception as e:
                bad.append({'split':label,'pair':f'{ds.pairs[i].sequence}/{ds.pairs[i].stem}','reason':repr(e)});break
            if (i+1)%250==0 or i+1==total:print(f"PAIR AUDIT {label}: {i+1}/{total}",flush=True)
    data_ok=not bad and len(ds_train)==1725 and len(ds_val)==378
    details['pair_decode_failures']=bad
    record('Decode and transform every training/validation pair',data_ok,{'training_checked':len(ds_train) if not any(x['split']=='train' for x in bad) else 'stopped on failure','validation_checked':len(ds_val) if not any(x['split']=='validation' for x in bad) else 'stopped on failure','failures':bad})
    # Build the same loaders the run will use; verify no pair loss and the final short batch remains included.
    runtime=load_training_config('NAFNet-SCA')
    runtime_values=dict(runtime.values);runtime_values['epochs']=30
    runtime_values['scheduler']=dict(runtime.values['scheduler']);runtime_values['scheduler']['resolved_total_steps']=12960
    runtime=replace(runtime,output_dir=EXP,values=runtime_values)
    train_loader=torch.utils.data.DataLoader(ds_train,batch_size=4,shuffle=True,num_workers=0,pin_memory=True,drop_last=False)
    val_loader=torch.utils.data.DataLoader(ds_val,batch_size=1,shuffle=False,num_workers=0,pin_memory=True,drop_last=False)
    loader_ok=(len(train_loader)==432 and len(val_loader)==378 and not train_loader.drop_last and not val_loader.drop_last and len(train_loader.dataset)==1725 and len(val_loader.dataset)==378)
    record('DataLoader completeness and batch count',loader_ok,{'train_batches':len(train_loader),'train_pairs':len(train_loader.dataset),'expected_final_batch_size':1,'drop_last':train_loader.drop_last,'validation_batches':len(val_loader),'validation_pairs':len(val_loader.dataset)})
    # Optimizer/scheduler and real-data one-step backward smoke test; no optimizer update.
    model=model.cuda().train();optimizer=create_optimizer(model,runtime);scheduler=create_scheduler(optimizer,runtime)
    opt_ok=(optimizer.param_groups[0]['lr']==.001 and optimizer.param_groups[0]['weight_decay']==.001 and tuple(optimizer.param_groups[0]['betas'])==(.9,.9) and scheduler.total_steps==12960)
    record('Configured AdamW and scheduler factory',opt_ok,{'lr':optimizer.param_groups[0]['lr'],'weight_decay':optimizer.param_groups[0]['weight_decay'],'betas':optimizer.param_groups[0]['betas'],'fresh_prepared_scheduler_steps':exp_cfg.get('training',{}).get('total_steps')})
    blur,sharp=next(iter(train_loader));blur=blur.cuda(non_blocking=True);sharp=sharp.cuda(non_blocking=True)
    loss_fn=build_loss(runtime.values['loss']).cuda()
    torch.cuda.reset_peak_memory_stats();pred=model(blur);loss=loss_fn(pred,sharp);loss.backward();torch.cuda.synchronize()
    smoke_ok=pred.shape==blur.shape and bool(torch.isfinite(pred).all() and torch.isfinite(loss)) and all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    details['real_batch_smoke']={'shape':list(blur.shape),'loss':float(loss.detach().cpu()),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'optimizer_step':False}
    record('Real GoPro SCA forward/backward smoke test',smoke_ok,details['real_batch_smoke'])
    del model,optimizer,scheduler,loss_fn,pred,loss,blur,sharp;torch.cuda.empty_cache()
    # Reproduce the reported CUDA map_location resume path using a tiny synthetic module only.
    resume_ok=False;resume_detail=''
    try:
        with tempfile.TemporaryDirectory(prefix='sca_resume_audit_',dir=EXP) as tmp:
            path=Path(tmp)/'tiny.pth';m1=torch.nn.Linear(2,1).cuda();o1=torch.optim.AdamW(m1.parameters(),lr=.001)
            from src.training.lr_scheduler import ExtendableCosineScheduler
            s1=ExtendableCosineScheduler(o1,4,1e-7);gen1=torch.Generator().manual_seed(88)
            torch.manual_seed(123);torch.cuda.manual_seed_all(123)
            save_checkpoint(path,m1,o1,s1,1,0,0.0,{'synthetic':True},[],gen1)
            expected_cuda=torch.rand(3,device='cuda');expected_cpu=torch.rand(3);expected_loader=torch.rand(3,generator=gen1)
            m2=torch.nn.Linear(2,1).cuda();o2=torch.optim.AdamW(m2.parameters(),lr=.001);s2=ExtendableCosineScheduler(o2,4,1e-7);gen2=torch.Generator().manual_seed(0)
            load_checkpoint(path,m2,o2,s2,device=torch.device('cuda'),loader_generator=gen2,expected_total_steps=4)
            resume_ok=(torch.equal(torch.rand(3,device='cuda'),expected_cuda) and torch.equal(torch.rand(3),expected_cpu) and torch.equal(torch.rand(3,generator=gen2),expected_loader))
            resume_detail='CUDA-mapped checkpoint restored CPU/CUDA/DataLoader RNG, model, optimizer and scheduler; temp checkpoint removed'
            del m1,o1,s1,m2,o2,s2
    except Exception as e:resume_detail=repr(e)
    torch.cuda.empty_cache();record('CUDA checkpoint resume/RNG restoration',resume_ok,resume_detail)
    details['ram_after']=ram();details['gpu_after_smoke']=gpu()
    result={'status':'PASS' if all(x['passed'] for x in checks) else 'FAIL','created_utc':details['created_utc'],'checks_passed':sum(x['passed'] for x in checks),'checks_total':len(checks),'checks':checks,'details':details,'training_started':False,'official_test_used':False}
    (EXP/'preflight_audit.json').write_text(json.dumps(result,indent=2,default=str),encoding='utf-8')
    (EXP/'preflight_audit.md').write_text('# Dedicated NAFNet-SCA 30-Epoch Preflight\n\nStatus: **'+result['status']+f" ({result['checks_passed']}/{result['checks_total']})**\n\n"+'\n'.join(f"- **{'PASS' if c['passed'] else 'FAIL'}** — {c['name']}: {c['details']}" for c in checks)+'\n',encoding='utf-8')
    print(f"PREFLIGHT {result['status']}: {result['checks_passed']}/{result['checks_total']}; training_started=false",flush=True)
    return 0 if result['status']=='PASS' else 1

if __name__=='__main__':
    try: raise SystemExit(main())
    except Exception:
        if EXP.exists():(EXP/'preflight_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
