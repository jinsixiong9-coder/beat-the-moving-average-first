"""Post hoc loss and scale-encoding checks, always across the same four groups.
The validation metric is the three-horizon ensemble MAE. Never select among
these sensitivity arms using the test panel.
"""
from extra_train import (ROOT, SEEDS, torch, np, initials, tensor, save_model, stack,
    forward, apply, BATCH, long_data, flat, H, record, write)
from util import partitions, WIDTHS, combine
from pathlib import Path
import time

def path(x,y,kind,seed,lr,val,arm):
    m=initials(kind,seed)
    if arm=='log':
        assert kind=='P'
        # Same dummy-slot indices, same 8 frequencies. Only change the scale coordinates.
        pos=torch.tensor([11,10,9]+[np.log2(w) for w in WIDTHS[:0:-1]],dtype=torch.float64)
        phase=pos[:,None]*10000.**(-torch.arange(8,dtype=torch.float64)/8)
        pe=torch.stack([phase.sin(),phase.cos()],dim=-1).flatten(1)
        m.pe.copy_(((pe-pe.mean(0))*.5).float())
    optimizer=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
    cos=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,12,eta_min=lr*.05)
    rng=torch.Generator().manual_seed(seed); checkpoints={}
    for epoch in range(1,13):
        for ii in torch.randperm(len(x),generator=rng).split(BATCH):
            optimizer.zero_grad(set_to_none=True); diff=m(x[ii])-y[ii]
            loss=(diff.abs() if arm=='L1' else diff.square()).mean()
            loss.backward();optimizer.step()
        cos.step()
        if epoch in [3,6,12]:checkpoints[epoch]=(save_model(m),apply(m,val))
    return checkpoints

def train(q,arm,kind):
    tr,va,te=partitions(q)
    def collect(group):return combine([tuple(flat(z) for z in long_data(code,10)[1:]) for code in group])
    y,s=collect(tr); v,b=collect(va); assert (len(s),len(b))==(43200,21600)
    feats=lambda z:z[:,:,1:][:,:,::-1].transpose(0,2,1)
    mu=feats(s).mean((0,1));sg=feats(s).std((0,1))
    def encode(z):
        a=np.zeros((len(z),12,3));a[:,3:11]=(feats(z)-mu)/sg;return tensor(a)
    x,valid=encode(s),encode(b); target=tensor((y-s[:,None,:,3]).reshape(len(s),9))
    grid=[];best=np.inf
    for lr in (.001,.003):
        runs=[path(x,target,kind,seed,lr,valid,arm) for seed in SEEDS]
        for ep in (3,6,12):
            prediction=np.mean([r[ep][1] for r in runs],0)+b[:,None,:,3]
            err=np.abs(v-prediction).mean((0,2));assert np.isfinite(err).all()
            grid.append(dict(fold=q,arm=arm,kind=kind,lr=lr,epoch=ep,mean=err.mean(),v100=err[0],v1000=err[1],v5000=err[2]))
            if err.mean()<best:
                best=err.mean(); w=stack([r[ep][0] for r in runs]); selected=len(grid)-1
    for j,row in enumerate(grid):row['selected']=int(j==selected)
    out=ROOT/'runs'/'scale';out.mkdir(exist_ok=True);label=f'{arm}_{kind}_{q}'
    np.savez_compressed(out/f'{label}.npz',**w,mu=mu,sg=sg)
    write(out/f'{label}_grid.csv',grid);rows=[]
    for code in te:
        _,y,s=long_data(code);u=flat(s)
        pred=(forward(kind,w,encode(u))+u[:,None,:,3]).reshape(3,9000,3,3)
        for t in range(3):record(rows,code,t+1,kind,y[t],pred[t],H)
    write(out/f'{label}_test.csv',rows)

if __name__=='__main__':
    start=time.monotonic()
    for arm,kind in [('L1','M'),('L1','P'),('log','P')]:
        for q in range(4):
            if (ROOT/'runs'/f'scale/{arm}_{kind}_{q}_test.csv').exists():continue
            train(q,arm,kind);print(arm,kind,q,round(time.monotonic()-start,1),flush=True)
