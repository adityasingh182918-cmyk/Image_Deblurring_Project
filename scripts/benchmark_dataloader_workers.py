"""Small CPU-only benchmark of GoPro loader worker/pinning choices."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.dataset import GoProDeblurDataset
from src.data.transforms import PairedImageTransform

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pairs',type=int,default=96);args=ap.parse_args()
    manifest=json.loads((ROOT/'data/splits/sequence_splits.json').read_text(encoding='utf-8'))
    ds=GoProDeblurDataset(ROOT/'GOPRO_Large','train',manifest['training_sequences'],PairedImageTransform(256,True))
    subset=Subset(ds,list(range(min(args.pairs,len(ds)))))
    configs=[(0,True),(0,False),(1,True),(2,True),(4,True)]
    results=[]
    for workers,pinned in configs:
        loader=DataLoader(subset,batch_size=4,shuffle=False,num_workers=workers,pin_memory=pinned,
                          persistent_workers=False,drop_last=False,
                          prefetch_factor=2 if workers else None)
        start=time.perf_counter(); n=0; batches=0
        for blur,sharp in loader:
            if blur.shape!=sharp.shape or not torch.isfinite(blur).all() or not torch.isfinite(sharp).all():
                raise RuntimeError('Invalid paired batch during loader benchmark')
            n+=int(blur.shape[0]);batches+=1
        elapsed=time.perf_counter()-start
        row={'workers':workers,'pin_memory':pinned,'pairs':n,'batches':batches,
             'seconds':elapsed,'pairs_per_second':n/elapsed,'batch_milliseconds':1000*elapsed/max(1,batches)}
        results.append(row);print(json.dumps(row),flush=True)
    out=ROOT/'results/stage7/stage7c_dataloader_benchmark.json'
    out.write_text(json.dumps({'pairs_per_setting':min(args.pairs,len(ds)),'results':results,
                               'scope':'CPU/data-loader only; no model training or official test'},indent=2),encoding='utf-8')
    print('FASTEST',json.dumps(min(results,key=lambda x:x['seconds'])),flush=True)
if __name__=='__main__':main()
