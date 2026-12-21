"""Post-review ablations, CPU. Run in analysis/. Original inputs are read only.
Each command addresses a disjoint set of entries: python extra_train.py TASK START STOP.
Indexes are zero-based in panel.csv, stop exclusive. See README for full run list.
"""
from pathlib import Path
import os, sys, time, argparse
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT/'legacy'); sys.path.insert(0,str(ROOT/'legacy'))
from train_revision import (initials, torch, np, SEEDS, get, data, scalepar, tensor,
    stack, save_model, apply, long_data, flat, BATCH, forward, PANEL, NEW, write, H)
from models import N_EPOCHS
from audit import scale


def optimize(x,y,kind,seed,n,lr,loss,validation=None):
    # Reproduce the same shuffled order and cosine schedule in each arm.
    net=initials(kind,seed)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n,eta_min=.05*lr)
    rng=torch.Generator().manual_seed(seed)
    scores=[]; chosen={}; best=np.full(2,np.inf)
    for ep in range(1,n+1):
        for ii in torch.randperm(len(x),generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            z=net(x[ii])-y[ii]
            L=(z.abs() if loss=='L1' else z.square()).mean()
            L.backward(); opt.step()
        sch.step()
        if validation is not None:
            # The two candidate validation replicas are scored separately. No model
            # parameter, normalization, loss or duration depends on these scores.
            vx,vy=validation
            with torch.no_grad():
                val=torch.cat([(net(xx)-yy).abs().mean(1) for xx,yy in zip(vx.split(2048),vy.split(2048))]).view(2,-1).mean(1).numpy()
            assert np.isfinite(val).all()
            scores.append(val.copy())
            for j in range(2):
                if val[j]<best[j]:
                    best[j]=val[j]; chosen[j]=save_model(net)
    if validation is None:return save_model(net)
    return chosen,np.array(scores)


def record(rows,code,role,kind,ref,hat,horizons):
    err=hat-ref; assert err.shape==ref.shape and np.isfinite(err).all()
    for h,mae,mse in zip(horizons,np.abs(err).mean((0,2)),np.square(err).mean((0,2))):
        rows.append(dict(id=code,role=role,model=kind,ps=h,mae=mae,mse=mse))


def primary(code,out):
    # Repeat the one-trajectory analysis: 60 epochs, three starts, validation
    # at every epoch, displacement targets. Zero AFTER training-only scaling.
    assert code in NEW
    x,y,_=data(get(code)); assert x.shape==(3,9979,12,3)
    rows=[]
    for a in range(3):
        others=[t for t in range(3) if t!=a]
        xx=tensor(scale(x,a)); xx[:,:,11]=0
        yy=tensor(y.reshape(3,9979,9)); valid=(xx[others].flatten(0,1),yy[others].flatten(0,1))
        for kind in ('M','P'):
            runs=[optimize(xx[a],yy[a],kind,s,N_EPOCHS,.003,'MSE',valid) for s in SEEDS]
            for j,v in enumerate(others):
                t=others[1-j]; role=f'{a+1}{v+1}{t+1}'; assert sorted(role)==list('123')
                w=stack([run[0][j] for run in runs]); vals=np.stack([run[1][:,j] for run in runs],axis=1)
                np.savez_compressed(out/f'{code}_{role}_{kind}.npz',**w,validation=vals,epochs=vals.argmin(0)+1)
                record(rows,code,role,kind,y[t],forward(kind,w,xx[t]),(10,50,100))
            print(code,a,kind,round(time.monotonic()-start,1),flush=True)
    return rows


def local(code,out,task):
    # Two full training trajectories, no validation or checkpoint selection.
    x,y,s=long_data(code); base=s[:,:,:,3][:,:,None,:]; rows=[]
    for t in range(3):
        tr=[j for j in range(3) if j!=t]
        target=tensor(flat(y[tr]-base[tr]).reshape(18000,9))
        if task=='nine':
            z=s[:,:,:,1:][:,:,:,::-1].transpose(0,1,3,2)
            mu=z[tr].mean((0,1,2)); sg=z[tr].std((0,1,2))
            xx=torch.zeros((3,9000,12,3)); xx[:,:,3:11]=tensor((z-mu)/sg)
        else:
            mu,sg=scalepar(flat(x[tr])); xx=tensor((x-mu)/sg)
            if task.startswith('delta'): xx[:,:,11]=0
        u=xx[tr].flatten(0,1)
        for kind in ('M','P'):
            w=stack([optimize(u,target,kind,i,6,.001,'L1' if task.endswith('L1') else 'MSE') for i in SEEDS])
            np.savez_compressed(out/f'{code}_{t+1}_{kind}.npz',**w,mu=mu,sg=sg)
            record(rows,code,t+1,kind,y[t],forward(kind,w,xx[t])+base[t],H)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['primary','delta','fullL1','deltaL1','nine']);p.add_argument('lo',type=int);p.add_argument('hi',type=int)
    args=p.parse_args(); start=time.monotonic(); out=ROOT/'runs'/args.task;out.mkdir(parents=True,exist_ok=True)
    codes=NEW if args.task=='primary' else PANEL
    assert 0<=args.lo<args.hi<=len(codes)
    for code in codes[args.lo:args.hi]:
        if (out/f'{code}.csv').exists():continue
        r=primary(code,out) if args.task=='primary' else local(code,out,args.task)
        write(out/f'{code}.csv',r)
        print(args.task,code,'completed',round(time.monotonic()-start,1),flush=True)
