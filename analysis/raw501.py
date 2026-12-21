"""Exploratory cross-protein control: no temporal pooling before the first learned layer.
Same grid and train/validation/test origins as the cross-protein summary networks.
"""
from extra_train import ROOT, np, torch, SEEDS, get, BATCH, save_model, stack, tensor, record, write, H
from util import partitions
import time
N=torch.nn

def make(seed):
    torch.manual_seed(seed)
    model=N.Sequential(N.Linear(1500,46),N.SiLU(),N.Linear(46,65),N.SiLU(),N.Linear(65,9))
    assert sum(p.numel() for p in model.parameters())==72695
    return model


def design(keys,step,stats=None):
    t=np.arange(500,9500,step); size=len(t)*3; n=size*len(keys)
    feat=np.empty((n,500,3),dtype=np.float32); y=np.empty((n,3,3))
    for i,k in enumerate(keys):
        d=get(k); sl=slice(i*size,(i+1)*size)
        for rep in range(3):
            seg=slice(sl.start+rep*len(t),sl.start+(rep+1)*len(t))
            x=d[rep,t[:,None]+np.arange(-500,0)];curr=d[rep,t,None,:]
            feat[seg]=x-curr
            mean12=(x[:,-11:].sum(1,keepdims=True)+curr)/12
            y[seg]=d[rep,t[:,None]+np.array([10,100,500])]-mean12
    if stats is None:
        mu=feat.mean((0,1),dtype=np.float64);sd=feat.std((0,1),dtype=np.float64)
    else:mu,sd=stats
    feat-=mu;feat/=sd
    return torch.from_numpy(feat.reshape(n,-1)),y,(mu,sd)

@torch.inference_mode()
def apply(m,x):
    return torch.cat([m(b) for b in x.split(2048)]).numpy().astype(float).reshape(-1,3,3)

def optimize(x,y,valid,lr,seed):
    m=make(seed); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=lr*.05)
    rng=torch.Generator().manual_seed(seed);saved={}
    for ep in range(1,13):
        for ii in torch.randperm(len(x),generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True);loss=(m(x[ii])-y[ii]).square().mean();loss.backward();opt.step()
        sch.step()
        if ep in (3,6,12): saved[ep]=(save_model(m),apply(m,valid))
    return saved


def run(q):
    tr,va,te=partitions(q); x,y,stats=design(tr,10); v,truth,_=design(va,10,stats)
    assert (len(x),len(v))==(43200,21600)
    target=tensor(y.reshape(-1,9));grid=[];best=np.inf
    for lr in [.001,.003]:
        jobs=[optimize(x,target,v,lr,s) for s in SEEDS]
        for ep in (3,6,12):
            errors=np.abs(np.mean([j[ep][1] for j in jobs],0)-truth).mean((0,2))
            assert np.all(np.isfinite(errors))
            grid.append(dict(fold=q,arm='raw501',kind='M',lr=lr,epoch=ep,mean=errors.mean(),v100=errors[0],v1000=errors[1],v5000=errors[2]))
            if errors.mean()<best:
                best=errors.mean(); k=len(grid)-1;weights=stack([j[ep][0] for j in jobs])
    for j,r in enumerate(grid):r['selected']=int(j==k)
    del x,v
    out=ROOT/'runs'/'scale';out.mkdir(exist_ok=True);label=f'raw501_M_{q}'
    write(out/f'{label}_grid.csv',grid);np.savez_compressed(out/f'{label}.npz',**weights,mu=stats[0],sg=stats[1]);rows=[]
    for code in te:
        z,ref,_=design([code],1,stats);preds=[]
        for j,s in enumerate(SEEDS):
            m=make(s); m.load_state_dict({n:tensor(v[j]) for n,v in weights.items()});preds.append(apply(m,z))
        hat=np.mean(preds,0).reshape(3,9000,3,3)
        for t in range(3):record(rows,code,t+1,'M',ref.reshape(hat.shape)[t],hat[t],H)
    write(out/f'{label}_test.csv',rows)

if __name__=='__main__':
    start=time.monotonic()
    for q in range(4):
        if not (ROOT/'runs'/f'scale/raw501_M_{q}_test.csv').exists():
            run(q);print('raw MLP',q,round(time.monotonic()-start,1),flush=True)
